"""2-GPU DDP Compiled BF16 Continuous Desynchronized Multi-Style + Off-Line DAgger Trainer (v3).

Fixes all 3 root causes identified from v2 diagnostics:
1. STRICT UNIMODALITY PER (style, stage): Exactly ONE clean canonical trajectory per (style, stage)
   at each start slot — eliminates multi-modal action averaging (which caused 47% acc / stalls on S1
   while unimodal S14/S15 hit 99.3%–100.0% acc in 13 minutes!).
2. TRUE POWER-ON RESETS (`cur_start == -1`, p_saved = 0.85): 15% of console resets are TRUE power-on
   boot episodes (`0` pixel diff from `rl/evaluate.py` and `eval_power_on`!), carrying GRU hidden state
   continuously across all 15 stage transitions (`S1 -> S2 -> ... -> S15 -> won=True`)!
3. TRUE OFF-LINE DAgger RECOVERY: Live DAgger trajectories start at the policy's DEVIATED pixel state
   `branch_state` (never colliding at t=0 with the canonical entrance trajectory!), teaching closed-loop
   recovery without diluting canonical greedy accuracy!
"""
import argparse
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))

from actions import unpack  # noqa: E402
from model import Policy  # noqa: E402
from play_styles import KAGE_STYLES_V2  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def set_lanes(env, lanes=8):
    if not hasattr(env.lib, 'rlenv_set_emulation_lanes'):
        return
    fn = env.lib.rlenv_set_emulation_lanes
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    if fn(env.h, lanes):
        raise RuntimeError(env.lib.rlenv_error().decode())


FRAME_BYTES = 4 * 224 * 240


class HostObs:
    """Lossless 6-bit packed pinned host rollout storage with async D2H copy and double-buffered H2D gather."""

    def __init__(self, lib, T, N, dev, mb, pack6=True):
        assert T % 2 == 0, 'chunk length T must be even for 2-slot ring buffer'
        self.lib, self.T, self.N, self.dev = lib, T, N, dev
        self.pack6 = bool(pack6) and hasattr(lib, 'rl_pack6')
        self.row_bytes = FRAME_BYTES * 3 // 4 if self.pack6 else FRAME_BYTES
        self.region_bytes = (T + 1) * N * self.row_bytes
        self.ptr = lib.rl_host_alloc(self.region_bytes)
        if not self.ptr:
            raise RuntimeError(f'pinned host allocation of {self.region_bytes / 2**30:.1f} GiB failed')
        self.slots = [torch.zeros(N, 4, 224, 240, dtype=torch.uint8, device=dev) for _ in range(2)]
        self.packed = torch.empty(N, self.row_bytes, dtype=torch.uint8, device=dev) if self.pack6 else None
        self.d2h = torch.cuda.Stream(dev)
        self.gather = torch.cuda.Stream(dev)
        self.copied = [torch.cuda.Event() for _ in range(2)]
        self.mbuf = [torch.empty(T * mb, 4, 224, 240, dtype=torch.uint8, device=dev) for _ in range(2)]
        self.pmbuf = [torch.empty(T * mb, self.row_bytes, dtype=torch.uint8, device=dev)
                      for _ in range(2)] if self.pack6 else self.mbuf
        self.fetched = [torch.cuda.Event() for _ in range(2)]
        self.used = [torch.cuda.Event() for _ in range(2)]
        self.mb = mb
        self.nmb = N // mb
        self.perm_host = None

    def __del__(self):
        if getattr(self, 'ptr', None):
            try:
                torch.cuda.synchronize(self.dev)
                self.lib.rl_host_free(self.ptr)
            except Exception:
                pass
            self.ptr = None

    def slot(self, t):
        return self.slots[t % 2]

    def before_write(self, t):
        torch.cuda.current_stream(self.dev).wait_event(self.copied[(t + 1) % 2])

    def saved(self, t):
        current = torch.cuda.current_stream(self.dev)
        src = self.slots[t % 2]
        if self.pack6:
            current.wait_event(self.copied[(t - 1) % 2])
            if self.lib.rl_pack6(ctypes.c_void_p(src.data_ptr()), ctypes.c_void_p(self.packed.data_ptr()),
                                 self.N * FRAME_BYTES, ctypes.c_void_p(current.cuda_stream)) != 0:
                raise RuntimeError(self.lib.rlenv_error().decode())
            src = self.packed
        self.d2h.wait_stream(current)
        dst = self.ptr + t * self.N * self.row_bytes
        if self.lib.rl_memcpy_async(ctypes.c_void_p(dst), ctypes.c_void_p(src.data_ptr()),
                                    self.N * self.row_bytes, ctypes.c_void_p(self.d2h.cuda_stream)) != 0:
            raise RuntimeError(self.lib.rlenv_error().decode())
        self.copied[t % 2].record(self.d2h)

    def epoch(self, perm_np: np.ndarray):
        self.perm_host = np.ascontiguousarray(perm_np, dtype=np.int64)
        self.nmb = len(self.perm_host) // self.mb
        self.gather.wait_stream(torch.cuda.current_stream(self.dev))
        self._fetch(0)

    def _fetch(self, i):
        k = i % 2
        self.gather.wait_event(self.used[k])
        envs = self.perm_host[i * self.mb:(i + 1) * self.mb]
        if self.lib.rl_gather_envs(ctypes.c_void_p(self.pmbuf[k].data_ptr()), ctypes.c_void_p(self.ptr),
                                   envs.ctypes.data_as(ctypes.c_void_p), self.mb, self.T, self.N, self.row_bytes,
                                   ctypes.c_void_p(self.gather.cuda_stream)) != 0:
            raise RuntimeError(self.lib.rlenv_error().decode())
        if self.pack6 and self.lib.rl_unpack6(ctypes.c_void_p(self.pmbuf[k].data_ptr()),
                                              ctypes.c_void_p(self.mbuf[k].data_ptr()),
                                              self.T * self.mb * FRAME_BYTES,
                                              ctypes.c_void_p(self.gather.cuda_stream)) != 0:
            raise RuntimeError(self.lib.rlenv_error().decode())
        self.fetched[k].record(self.gather)

    def batch(self, i):
        if i + 1 < self.nmb:
            self._fetch(i + 1)
        torch.cuda.current_stream(self.dev).wait_event(self.fetched[i % 2])
        return self.mbuf[i % 2]

    def done_with(self, i):
        self.used[i % 2].record(torch.cuda.current_stream(self.dev))


class ChunkTrainWrapper(torch.nn.Module):
    def __init__(self, policy: Policy, compile_encode: bool = True):
        super().__init__()
        self.policy = policy
        self.encode_fn = torch.compile(policy.encode, dynamic=False) if compile_encode else policy.encode

    def forward(self, obs_flat, emph, tl, prev, mood, h0, starts, masks, act, valid, denom, compute_acc=False):
        tt, bb = emph.shape[0], emph.shape[1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = self.encode_fn(
                obs_flat,
                emph.flatten(0, 1),
                tl.flatten(0, 1),
                unpack(prev.flatten(0, 1).long()),
                mood=mood.flatten(0, 1),
            )
        hid, hT = self.policy.recur(z.view(tt, bb, -1), h0, starts)
        parts_tgt = unpack(act.flatten(0, 1).long())
        logp, _ = self.policy.evaluate(hid.flatten(0, 1), masks.flatten(0, 1), parts_tgt)
        v_flat = valid.flatten(0, 1).float()
        # Touch value head with 0.0 so DDP runs static_graph / find_unused_parameters=False (20% faster!)
        val_touch = 0.0 * self.policy.value(hid.flatten(0, 1)).sum()
        loss = -(logp * v_flat).sum() / denom + val_touch
        correct = None
        if compute_acc:
            with torch.no_grad():
                g_parts, _ = self.policy.act(hid.flatten(0, 1), masks.flatten(0, 1), greedy=True)
                eq = ((g_parts[0] == parts_tgt[0]) & (g_parts[1] == parts_tgt[1]) & (g_parts[2] == parts_tgt[2])).float()
                correct = (eq * v_flat).sum()
        return loss, hT.detach(), correct


class UnimodalSlotBank:
    """Strictly unimodal per (style, stage) at entrances + true power-on (slot -1) + off-line DAgger states."""

    def __init__(self, env: RlEnv, style_routes_dir: Path, live_pool_dir: Path, base_win_route: Path,
                 use_style_s14: bool = False):
        self.env = env
        self.style_routes_dir = style_routes_dir
        self.live_pool_dir = live_pool_dir
        self.base_win_route = base_win_route
        self.use_style_s14 = use_style_s14
        self.cap = env.level_cap
        self.slot_keys = {}         # bytes -> slot_id (>= 0)
        self.by_slot = []           # slot_id -> dict[style_id -> traj_dict] (STRICTLY 1 traj per style per slot!)
        self.power_on_trajs = {}    # style_id -> traj_dict (for cur_start == -1 TRUE power-on resets!)
        self.seen_files = set()
        self.stage_rates = np.zeros((8, 15), dtype=np.float64)
        self.p_saved = 0.85         # 15% TRUE power-on resets (cur_start == -1)!
        self._all_trajs = []        # monotonic tid -> traj_dict (for zero-overhead GPU gather!)
        self._pending_writes = []   # batched (sid, start_rec) flushed in ONE slotlib.write() call!
        self.btn_table = None
        self.max_btn_len = 1
        self._gpu_dirty = True
        self._load_all()

    def _assign_tid(self, tr: dict):
        if 'tid' not in tr:
            tr['tid'] = len(self._all_trajs)
            self._all_trajs.append(tr)
            self._gpu_dirty = True
        return tr

    def sync_gpu_tables(self, dev):
        if not self._gpu_dirty and self.btn_table is not None:
            return
        K = len(self._all_trajs)
        Lmax = max((len(t['buttons']) for t in self._all_trajs), default=1)
        tbl = np.zeros((K, Lmax), dtype=np.int16)
        lens = np.ones(K, dtype=np.int64)
        moods = np.zeros(K, dtype=np.int64)
        iprevs = np.zeros(K, dtype=np.int16)
        for i, tr in enumerate(self._all_trajs):
            b = tr['buttons']
            tbl[i, :len(b)] = b
            lens[i] = len(b)
            moods[i] = int(tr['style'])
            iprevs[i] = int(tr.get('init_prev', 0))
        self.btn_table = torch.from_numpy(tbl).to(dev)
        self.traj_len_gpu = torch.from_numpy(lens).to(dev)
        self.traj_mood_gpu = torch.from_numpy(moods).to(dev)
        self.traj_init_prev_gpu = torch.from_numpy(iprevs).to(dev)
        self.max_btn_len = Lmax

        # GPU-resident slot -> candidate tids table (zero CPU syncs on episode reset!)
        slot_tids = np.zeros((self.cap, 8), dtype=np.int64)
        slot_cnt = np.ones(self.cap, dtype=np.int64)
        po_tids = np.array([self.power_on_trajs[s]['tid'] for s in range(8)], dtype=np.int64)
        for sid, smap in enumerate(self.by_slot):
            cands = list(smap.values())
            if cands:
                slot_cnt[sid] = len(cands)
                for j, tr in enumerate(cands[:8]):
                    slot_tids[sid, j] = tr['tid']
            else:
                slot_cnt[sid] = 1
                slot_tids[sid, 0] = po_tids[0]
        self.slot_tids_gpu = torch.from_numpy(slot_tids).to(dev)
        self.slot_cnt_gpu = torch.from_numpy(slot_cnt).to(dev)
        self.po_tids_gpu = torch.from_numpy(po_tids).to(dev)
        self._gpu_dirty = False

    def _register_slot(self, start_rec: dict, buttons: np.ndarray, style: int, stage: int,
                       source: str, base_weight: float, replace: bool = False, init_prev: int = 0):
        if len(buttons) < 4:
            return
        key = start_rec['mem'].tobytes()[:512] + start_rec['mem'].tobytes()[-512:] + start_rec['frame'].tobytes()
        if key not in self.slot_keys:
            if len(self.by_slot) >= self.cap - 2:
                return
            sid = len(self.by_slot)
            self.slot_keys[key] = sid
            self.by_slot.append({})
            self._pending_writes.append((sid, start_rec))
        else:
            sid = self.slot_keys[key]
        if (style in self.by_slot[sid]) and not replace:
            return
        self.by_slot[sid][style] = self._assign_tid(dict(
            buttons=np.asarray(buttons, dtype=np.int16),
            style=int(style), stage=int(stage), is_full=False,
            source=source, base_weight=float(base_weight),
            init_prev=int(init_prev),
        ))

    def _register_route_file(self, route_path: Path, style_ids, source_prefix: str, base_weight: float, replace: bool):
        with np.load(route_path, allow_pickle=False) as d:
            btns = d['buttons'].astype(np.int16)
            for sid in style_ids:
                self.power_on_trajs[sid] = self._assign_tid(dict(
                    buttons=btns.copy(), style=sid, stage=0, is_full=True,
                    source=f'{source_prefix}_full:{KAGE_STYLES_V2[sid]}', base_weight=base_weight,
                    init_prev=0,
                ))
            win_p = route_path.with_name('route_windows.npz')
            if win_p.exists():
                with np.load(win_p, allow_pickle=False) as wd:
                    w_starts = wd['win_starts'].tolist()
                    w_ends = wd['win_ends'].tolist()
                    w_stages = wd['win_stages'].tolist()
                    w_prev = wd['win_prev'].tolist()
                    w_states = {k: wd[f'win_{k}'] for k in slotlib.FIELDS}
                    for wi in range(len(w_starts)):
                        st_rec = {k: v[wi:wi + 1].copy() for k, v in w_states.items()}
                        seg = btns[int(w_starts[wi]):int(w_ends[wi])].copy()
                        for sid in style_ids:
                            self._register_slot(
                                st_rec, seg, sid, int(w_stages[wi]),
                                f'{source_prefix}_win:{KAGE_STYLES_V2[sid]}:w{wi}',
                                base_weight, replace=replace, init_prev=int(w_prev[wi]),
                            )
            elif 'entry_steps' in d.files:
                esteps = d['entry_steps'].tolist()
                entries = {k: d[f'entry_{k}'] for k in slotlib.FIELDS}
                for stg in range(min(15, len(esteps))):
                    t0 = int(esteps[stg])
                    # 2-stage overlapping chain so every cross-stage GRU transition is trained!
                    t1 = int(esteps[stg + 2]) if stg + 2 < len(esteps) else len(btns)
                    st_rec = {k: v[stg:stg + 1].copy() for k, v in entries.items()}
                    seg = btns[t0:t1].copy()
                    iprev = int(btns[t0 - 1]) if t0 > 0 else 0
                    for sid in style_ids:
                        self._register_slot(
                            st_rec, seg, sid, stg,
                            f'{source_prefix}_stg:{KAGE_STYLES_V2[sid]}:S{stg+1}',
                            base_weight, replace=replace, init_prev=iprev,
                        )

    def _purge_style_prefix(self, sid: int, prefix: str):
        for slot_map in self.by_slot:
            tr = slot_map.get(sid)
            if tr is not None and tr['source'].startswith(prefix):
                del slot_map[sid]
                self._gpu_dirty = True

    def _load_all(self):
        # 1. Load any complete verified style full_win_route.npz FIRST (each style gets its own unimodal route!)
        loaded_styles = set()
        if self.style_routes_dir.exists():
            for sid, sname in enumerate(KAGE_STYLES_V2):
                fp = self.style_routes_dir / sname / 'full_win_route.npz'
                wp = self.style_routes_dir / sname / 'route_windows.npz'
                if fp.exists() and wp.exists():
                    loaded_styles.add(sid)
                    if str(fp) not in self.seen_files:
                        try:
                            self._purge_style_prefix(sid, 'base_')
                            self._register_route_file(fp, [sid], 'style', 1.5, replace=True)
                            self.seen_files.add(str(fp))
                        except Exception:
                            pass

        # 2. Load base verified 15-stage full winning route ONLY for styles without their own full_win_route.npz
        missing_styles = [sid for sid in range(8) if sid not in loaded_styles]
        if missing_styles and self.base_win_route and self.base_win_route.exists() and str(self.base_win_route) not in self.seen_files:
            self._register_route_file(self.base_win_route, missing_styles, 'base', 1.0, replace=False)
            self.seen_files.add(str(self.base_win_route))

        # 3. Load ONLY off-line DAgger recovery trajectories (`source == 'dagger_branch'`) or
        #    full-game canonical style replacements (`source == 'style_canon'`) from live_pool!
        if self.live_pool_dir.exists():
            for p in sorted(self.live_pool_dir.glob('*.npz')):
                if str(p) in self.seen_files:
                    continue
                try:
                    with np.load(p, allow_pickle=False) as d:
                        meta = json.loads(str(d['meta']))
                        src = meta.get('source', '')
                        btns = d['buttons'].astype(np.int16)
                        sid = int(meta['style'])
                        stg = int(meta.get('stage', -1))
                        if src == 'dagger_branch':
                            # Starts at a DEVIATED off-line pixel state -> never conflicts with t=0!
                            st_rec = {k: d[f'start_{k}'].copy() for k in slotlib.FIELDS}
                            self._register_slot(st_rec, btns, sid, stg, 'dagger_branch',
                                                float(meta.get('weight', 2.5)), replace=True,
                                                init_prev=int(meta.get('init_prev', 0)))
                        elif src == 'style_canon_full':
                            self.power_on_trajs[sid] = dict(
                                buttons=btns.copy(), style=sid, stage=-1, is_full=True,
                                source='style_canon_full', base_weight=1.5,
                            )
                            if 'entry_steps' in d.files:
                                esteps = d['entry_steps'].tolist()
                                entries = {k: d[f'entry_{k}'] for k in slotlib.FIELDS}
                                for s_i in range(min(15, len(esteps))):
                                    t0 = int(esteps[s_i])
                                    t1 = int(esteps[s_i + 1]) if s_i + 1 < len(esteps) else len(btns)
                                    st_rec = {k: v[s_i:s_i + 1].copy() for k, v in entries.items()}
                                    self._register_slot(st_rec, btns[t0:t1].copy(), sid, s_i,
                                                        f'style_canon:S{s_i+1}', 1.5, replace=True)
                    self.seen_files.add(str(p))
                except Exception:
                    continue

    def _flush_slot_writes(self):
        if not self._pending_writes:
            return
        sids = [s for s, _ in self._pending_writes]
        batched = {k: np.concatenate([r[k] for _, r in self._pending_writes], axis=0) for k in slotlib.FIELDS}
        slotlib.write(self.env, 0, sids, batched)
        self._pending_writes.clear()

    def refresh(self, stage_rates_path: Path):
        self._load_all()
        self._flush_slot_writes()
        if stage_rates_path.exists():
            try:
                data = json.loads(stage_rates_path.read_text())
                if 'rates' in data:
                    self.stage_rates = np.asarray(data['rates'], dtype=np.float64)
            except Exception:
                pass
        self._update_plan()

    def _traj_weight(self, tr):
        s = max(0, min(14, tr['stage']))
        fail_w = 0.30 + 3.5 * (1.0 - self.stage_rates[tr['style'], s])
        src_boost = 1.8 if tr['source'] == 'dagger_branch' else 1.0
        len_scale = 800.0 / max(200.0, float(len(tr['buttons'])))
        return tr['base_weight'] * fail_w * src_boost * len_scale

    def _update_plan(self):
        U = len(self.by_slot)
        assert U > 0, 'UnimodalSlotBank has 0 slots!'
        w_canon = np.zeros(self.cap, dtype=np.float64)
        w_dag = np.zeros(self.cap, dtype=np.float64)
        for sid in range(U):
            cands = list(self.by_slot[sid].values())
            if not cands:
                continue
            mw = float(np.mean([self._traj_weight(tr) for tr in cands]))
            if all(tr['source'] == 'dagger_branch' for tr in cands):
                w_dag[sid] = mw
            else:
                w_canon[sid] = mw
        # Cap DAgger sampling share at 10% so canonical route windows always stay >90% sharp!
        s_c = w_canon.sum()
        s_d = w_dag.sum()
        if s_c > 0 and s_d > 0:
            dag_share = min(0.10, 0.02 * (w_dag > 0).sum())
            w = (1.0 - dag_share) * (w_canon / s_c) + dag_share * (w_dag / s_d)
        elif s_c > 0:
            w = w_canon / s_c
        else:
            w = w_dag / s_d
        self.env.set_level_plan(0, self.p_saved, w)

    def sample_for_slot(self, slot_id: int, rng: np.random.Generator):
        if slot_id < 0:
            # TRUE POWER-ON BOOT (cur_start == -1): run full winning trajectory until natural done/won!
            sid = int(rng.integers(0, 8))
            return self.power_on_trajs[sid]
        cands = list(self.by_slot[slot_id].values())
        if len(cands) == 1:
            return cands[0]
        ws = np.array([self._traj_weight(tr) for tr in cands], dtype=np.float64)
        ws /= ws.sum()
        return cands[int(rng.choice(len(cands), p=ws))]

    def stats(self):
        total = sum(len(v) for v in self.by_slot)
        dagger = sum(1 for v in self.by_slot for x in v.values() if x['source'] == 'dagger_branch')
        return len(self.by_slot), total, dagger


def save_ckpt_atomic(path: Path, model_raw: Policy, cfg: dict, chunk_idx: int, total_dec: int):
    tmp = path.with_suffix('.pt.tmp')
    state = {k: v.detach().cpu() for k, v in model_raw.state_dict().items()}
    torch.save(dict(
        model=state,
        cfg=cfg,
        it=chunk_idx,
        decisions=total_dec,
        version='kage-3gpu-unimodal-v3',
    ), tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', dest='run', type=Path, required=True)
    ap.add_argument('--style-routes', type=Path, required=True)
    ap.add_argument('--fallback-route', type=Path, required=True)
    ap.add_argument('--init', type=Path, default=None)
    ap.add_argument('--batch-envs', type=int, default=1536)
    ap.add_argument('--batch-envs-4090', type=int, default=0, help='Optional smaller N for sm_89 GPUs so heterogeneous DDP has 0 barrier wait')
    ap.add_argument('--cuda-lib-5090', type=str, default='', help='Optional sm_120 8-lane lib for RTX 5090 ranks')
    ap.add_argument('--cuda-lib-4090', type=str, default='', help='Optional sm_89 lib for RTX 4090 ranks')
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--minibatch', type=int, default=128)
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=1, help='Accumulate N local minibatches before DDP all-reduce')
    ap.add_argument('--host-obs', type=int, default=1, help='1=pinned host rollout storage (HostObs) for huge N')
    ap.add_argument('--pack6', type=int, default=1, help='1=lossless 6-bit NES pixel packing in HostObs')
    ap.add_argument('--lanes-5090', type=int, default=8)
    ap.add_argument('--lanes-4090', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--min-lr', type=float, default=1.5e-5)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--compile', type=int, default=1)
    ap.add_argument('--save-every', type=float, default=60.0)
    ap.add_argument('--max-hours', type=float, default=8.0)
    a = ap.parse_args()

    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl')
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank, world, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    dev = torch.device(f'cuda:{local_rank}')
    cc = torch.cuda.get_device_capability(local_rank)
    is_5090 = cc[0] >= 12
    if is_5090 and a.cuda_lib_5090:
        os.environ['RL_CUDA_LIB'] = a.cuda_lib_5090
    elif (not is_5090) and a.cuda_lib_4090:
        os.environ['RL_CUDA_LIB'] = a.cuda_lib_4090
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    a.run.mkdir(parents=True, exist_ok=True)
    live_pool = a.run / 'live_pool'
    live_pool.mkdir(exist_ok=True)
    stage_rates_path = a.run / 'stage_rates.json'
    ckpt_latest = a.run / 'ckpt_latest.pt'
    metrics_path = a.run / 'train_metrics.jsonl'

    cfg = dict(core=512, moods=8, ram_io=0, play_styles='kage-v2', style_film=True,
               dropout=0, gamma=0.999, games=['kage'])
    model_raw = Policy(core=512, moods=8, ram=False, style_film=True).to(dev)
    start_chunk = 0
    total_dec = 0
    load_path = ckpt_latest if ckpt_latest.exists() else a.init
    if load_path and load_path.exists():
        saved = torch.load(load_path, map_location='cpu', weights_only=False)
        missing, unexpected = model_raw.load_state_dict(saved['model'], strict=False)
        if rank == 0:
            print(f'[train] Loaded {load_path} (missing={len(missing)}, unexpected={len(unexpected)})', flush=True)
        if load_path == ckpt_latest:
            start_chunk = int(saved.get('it', 0))
            total_dec = int(saved.get('decisions', 0))
        del saved
    model_raw = model_raw.to(memory_format=torch.channels_last)

    wrapper = ChunkTrainWrapper(model_raw, compile_encode=bool(a.compile))
    ddp_model = DDP(wrapper, device_ids=[local_rank], broadcast_buffers=False,
                    find_unused_parameters=False, gradient_as_bucket_view=True) if ddp else wrapper
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=a.lr, eps=1e-5, weight_decay=a.weight_decay, fused=True)

    N = a.batch_envs if (is_5090 or a.batch_envs_4090 <= 0) else a.batch_envs_4090
    # Keep identical number of minibatch steps per pass across heterogeneous GPUs so DDP barriers align 1:1!
    n_mb_fixed = max(1, (a.batch_envs + a.minibatch - 1) // a.minibatch)
    local_mb = max(1, (N + n_mb_fixed - 1) // n_mb_fixed)
    assert N == n_mb_fixed * local_mb, f'N={N} must equal n_mb_fixed={n_mb_fixed} * local_mb={local_mb}'
    world_N_t = torch.tensor([N], dtype=torch.long, device=dev)
    if ddp:
        dist.all_reduce(world_N_t, op=dist.ReduceOp.SUM)
    world_N = int(world_N_t.item())
    CAP = 2048
    env = RlEnv({'kage': N}, device='cuda', seed=300 + rank * 79, sticky=False, idle_max=0, dropout=False,
                level_cap=CAP, level_slots=CAP)
    set_lanes(env, a.lanes_5090 if is_5090 else a.lanes_4090)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_episode_limit(100000)
    env.bind_cur_start()

    T = a.chunk
    use_host_obs = bool(a.host_obs) and hasattr(env.lib, 'rl_host_alloc')
    host_obs = HostObs(env.lib, T, N, dev, local_mb, pack6=bool(a.pack6)) if use_host_obs else None
    obs_b = None if use_host_obs else torch.empty((T, N, 4, 224, 240), dtype=torch.uint8, device=dev)
    emph_b = torch.empty((T + 1 if use_host_obs else T, N, 4, 224), dtype=torch.uint8, device=dev)
    tl_b = torch.empty((T, N, 8, 45), dtype=torch.uint8, device=dev)
    masks_b = torch.empty((T, N, 19), dtype=torch.uint8, device=dev)
    prev_b = torch.empty((T, N), dtype=torch.int16, device=dev)
    mood_b = torch.empty((T, N), dtype=torch.long, device=dev)
    starts_b = torch.empty((T, N), dtype=torch.bool, device=dev)
    act_b = torch.empty((T, N), dtype=torch.int16, device=dev)
    valid_b = torch.ones((T, N), dtype=torch.bool, device=dev)

    bank = UnimodalSlotBank(env, a.style_routes, live_pool, a.fallback_route)
    bank.refresh(stage_rates_path)
    bank.sync_gpu_tables(dev)
    if use_host_obs:
        env.bind_obs(host_obs.slot(0), emph_b[0])
    env.start()

    rng = np.random.default_rng(2026 + rank * 1009 + start_chunk)
    cur_slots = env.cur_start.long().cpu().numpy()
    trajs = [bank.sample_for_slot(int(s), rng) for s in cur_slots]
    lens_np = np.array([len(tr['buttons']) for tr in trajs], dtype=np.int64)
    early_cap_np = rng.integers(32, np.maximum(33, np.minimum(lens_np, 1200)))

    # 100% GPU-resident stepping state (ZERO per-step Python loops or CPU-GPU syncs!)
    traj_id_gpu = torch.tensor([tr['tid'] for tr in trajs], dtype=torch.long, device=dev)
    pos_gpu = torch.zeros(N, dtype=torch.long, device=dev)
    zero_i64 = torch.zeros(N, dtype=torch.long, device=dev)
    len_gpu = torch.from_numpy(lens_np).to(dev)
    eff_len_gpu = torch.from_numpy(early_cap_np).to(dev)
    mood_gpu = torch.tensor([tr['style'] for tr in trajs], dtype=torch.long, device=dev)

    h = torch.zeros(N, model_raw.core, device=dev)
    prev_ids = torch.tensor([int(tr.get('init_prev', 0)) for tr in trajs], dtype=torch.int16, device=dev)
    just_reset = torch.ones(N, dtype=torch.bool, device=dev)

    u_cnt, tot_cnt, dag_cnt = bank.stats()
    if rank == 0:
        n_po = int((cur_slots < 0).sum())
        print(f'[train] UNIMODAL STREAM v4 world={world} world_N={world_N} (r0_N={N}, mb={local_mb}, n_mb={n_mb_fixed}) '
              f'host_obs={int(use_host_obs)} pack6={int(bool(host_obs and host_obs.pack6))} '
              f'T={T} passes={a.passes} ga={a.grad_accum} lr={a.lr} slots={u_cnt} trajs={tot_cnt} dagger={dag_cnt} '
              f'(init_po={n_po})', flush=True)

    t0 = time.time()
    t_save = t0
    t_log = t0
    chunk_idx = start_chunk
    opt_steps = 0
    recent_nll, recent_acc = [], []
    t_emu_acc, t_trn_acc = 0.0, 0.0
    decs_since_log = 0
    ga = max(1, int(a.grad_accum))

    while (time.time() - t0) < a.max_hours * 3600 and not (a.run / 'STOP').exists():
        chunk_idx += 1
        if chunk_idx % 20 == 0:
            bank.refresh(stage_rates_path)
            bank.sync_gpu_tables(dev)

        te0 = time.perf_counter()
        with torch.no_grad():
            max_idx = bank.max_btn_len - 1
            if use_host_obs:
                host_obs.saved(0)
            for t in range(T):
                if not use_host_obs:
                    obs_b[t].copy_(env.obs)
                    emph_b[t].copy_(env.emph)
                tl_b[t].copy_(env.timeline)
                masks_b[t].copy_(env.masks)
                prev_b[t].copy_(prev_ids)
                starts_b[t].copy_(just_reset)
                mood_b[t].copy_(mood_gpu)

                a_gpu = bank.btn_table[traj_id_gpu, pos_gpu.clamp(max=max_idx)]
                act_b[t].copy_(a_gpu)
                valid_b[t].copy_(pos_gpu < len_gpu)
                env.actions.copy_(a_gpu)
                env.kill.copy_((pos_gpu + 1 >= eff_len_gpu).to(torch.uint8))
                if use_host_obs:
                    host_obs.before_write(t)
                    env.bind_obs(host_obs.slot(t + 1), emph_b[t + 1])
                env.step()
                if use_host_obs:
                    host_obs.saved(t + 1)

                done_g = env.done.bool()
                pos_gpu.add_(1)
                prev_ids = a_gpu
                just_reset = done_g

                # 100% GPU-resident vectorized reset sampling (ZERO .any() / .cpu() sync!)
                sl_new = env.cur_start.long()
                is_po = sl_new < 0
                sl_safe = sl_new.clamp(min=0, max=CAP - 1)
                cnt = bank.slot_cnt_gpu[sl_safe]
                r_idx = torch.randint(0, 8, (N,), device=dev) % cnt
                tid_saved = bank.slot_tids_gpu[sl_safe, r_idx]
                tid_po = bank.po_tids_gpu[torch.randint(0, 8, (N,), device=dev)]
                new_tid = torch.where(is_po, tid_po, tid_saved)
                traj_id_gpu = torch.where(done_g, new_tid, traj_id_gpu)
                pos_gpu = torch.where(done_g, zero_i64, pos_gpu)
                new_len = bank.traj_len_gpu[new_tid]
                len_gpu = torch.where(done_g, new_len, len_gpu)
                eff_len_gpu = torch.where(done_g, new_len, eff_len_gpu)
                mood_gpu = torch.where(done_g, bank.traj_mood_gpu[new_tid], mood_gpu)
                prev_ids = torch.where(done_g, bank.traj_init_prev_gpu[new_tid], prev_ids)

            if use_host_obs:
                torch.cuda.synchronize(dev)
        t_emu_acc += time.perf_counter() - te0

        tt0 = time.perf_counter()
        cur_lr = max(a.min_lr, a.lr * (0.985 ** (chunk_idx // 15)))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        n_mb = n_mb_fixed
        chunk_corr_g = torch.zeros((), device=dev)
        chunk_loss_g = torch.zeros((), device=dev)
        new_h = h.clone()
        for p_idx in range(a.passes):
            block_order = list(range(n_mb))
            if p_idx > 0:
                random.shuffle(block_order)
            if use_host_obs:
                perm_np = np.concatenate([np.arange(bi * local_mb, (bi + 1) * local_mb, dtype=np.int64)
                                          for bi in block_order])
                host_obs.epoch(perm_np)
            pass_loss_g = torch.zeros((), device=dev)
            opt.zero_grad(set_to_none=True)
            for mi, bi in enumerate(block_order):
                sl = slice(bi * local_mb, (bi + 1) * local_mb)
                denom_sl = float(T * local_mb)
                obs_flat = host_obs.batch(mi) if use_host_obs else obs_b[:, sl].flatten(0, 1)
                is_sync = ((mi + 1) % ga == 0) or (mi + 1 == n_mb)
                ctx = nullcontext() if (not ddp or is_sync) else ddp_model.no_sync()
                with ctx:
                    loss, hT, corr = ddp_model(
                        obs_flat, emph_b[:T, sl], tl_b[:, sl], prev_b[:, sl],
                        mood_b[:, sl], h[sl], starts_b[:, sl], masks_b[:, sl],
                        act_b[:, sl], valid_b[:, sl], denom_sl, compute_acc=(p_idx == 0),
                    )
                    (loss / ga).backward()
                if use_host_obs:
                    host_obs.done_with(mi)
                if is_sync:
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    opt_steps += 1
                pass_loss_g.add_(loss.detach(), alpha=1.0 / n_mb)
                if corr is not None:
                    chunk_corr_g.add_(corr)
                if p_idx == a.passes - 1:
                    new_h[sl] = hT
            chunk_loss_g = pass_loss_g
        if use_host_obs:
            emph_b[0].copy_(emph_b[T])
        h = new_h
        chunk_loss = float(chunk_loss_g.item())
        chunk_acc = float(chunk_corr_g.item()) / float(T * N)
        t_trn_acc += time.perf_counter() - tt0

        recent_nll.append(chunk_loss)
        recent_acc.append(chunk_acc)
        total_dec += T * world_N
        decs_since_log += T * world_N

        now = time.time()
        if rank == 0 and (now - t_log >= 20.0):
            dt = now - t_log
            dps = decs_since_log / max(1e-3, dt)
            nll_m = float(np.mean(recent_nll))
            acc_m = float(np.mean(recent_acc))
            u_cnt, tot_cnt, dag_cnt = bank.stats()
            print(f'[train] chunk={chunk_idx:5d} opt={opt_steps:6d} decs={total_dec/1e6:6.2f}M '
                  f'nll={nll_m:.4f} acc={100*acc_m:5.2f}% lr={cur_lr:.2e} dps={dps/1e3:5.1f}k/s '
                  f'(emu={t_emu_acc:.1f}s trn={t_trn_acc:.1f}s) slots={u_cnt} trajs={tot_cnt}(dag={dag_cnt})', flush=True)
            with metrics_path.open('a') as f:
                f.write(json.dumps(dict(
                    ts=now, chunk=chunk_idx, opt_steps=opt_steps, decisions=total_dec,
                    nll=round(nll_m, 5), acc=round(acc_m, 4), lr=cur_lr, dps=round(dps, 1),
                    t_emu=round(t_emu_acc, 2), t_trn=round(t_trn_acc, 2),
                    slots=u_cnt, trajs=tot_cnt, dagger=dag_cnt,
                )) + '\n')
            recent_nll.clear()
            recent_acc.clear()
            t_emu_acc = 0.0
            t_trn_acc = 0.0
            decs_since_log = 0
            t_log = now

        if rank == 0 and (now - t_save >= a.save_every):
            t_save = now
            save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec)
            print(f'[train] Saved {ckpt_latest} (chunk={chunk_idx}, opt={opt_steps}, nll={chunk_loss:.4f}, acc={100*chunk_acc:.2f}%)', flush=True)

    if rank == 0:
        save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec)
    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
