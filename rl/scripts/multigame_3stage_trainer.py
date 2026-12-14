#!/usr/bin/env python3
"""Unified 10-Game 3-Stage Multi-Style Pixel Trainer (DDP GPU + CPU Smoke-Testable).

Supports all 10 dedicated NES games:
  kage, smb, finalmission, adventureisland, bomberman,
  chipndale, superc, supertank, tinytoon, snowbros

Stages:
  --stage bc   : Stage 2 — Fast Multi-Style Pixel Warm-Start (7-GPU DDP, HostObs 6-bit
                 packing, 100% GPU-vectorized resets, unimodal route windows + true power-on).
  --stage ppo  : Stage 3 — Win-Gated Style-Conditioned PPO starting from a Stage 2 winning
                 checkpoint (`--init`), optimizing witness-verified opposite-style rewards from
                 rl/game_styles.py with PerStyleReturnNorm, KL anchor to frozen Stage 2 policy,
                 HL-Gauss value head, and death/failure gating.

Strictly pixel-only actor: Policy(core=512, moods=8, ram=False, style_film=True) (8.44M params).
RAM is bound ONLY offline inside Stage 3's GameStyleScorer (never an actor input).
"""
from __future__ import annotations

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
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))

from actions import pack, unpack  # noqa: E402
from game_styles import DEDICATED_10, GAME_STYLES, GameStyleScorer, PerStyleReturnNorm  # noqa: E402
from model import HLGauss, Policy  # noqa: E402
from rlenv import PART_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

PART_PROGRESS = PART_NAMES.index('progress')
PART_LEVEL = PART_NAMES.index('level')
PART_DEATH = PART_NAMES.index('death')
PART_WIN = PART_NAMES.index('win')
FRAME_BYTES = 4 * 224 * 240


def set_lanes(env: RlEnv, lanes: int = 8):
    if not hasattr(env.lib, 'rlenv_set_emulation_lanes'):
        return
    fn = env.lib.rlenv_set_emulation_lanes
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    if fn(env.h, lanes):
        raise RuntimeError(env.lib.rlenv_error().decode())


class HostObs:
    """Lossless 6-bit packed pinned host rollout storage (CUDA only)."""

    def __init__(self, lib, T: int, N: int, dev: torch.device, mb: int, pack6: bool = True):
        assert T % 2 == 0, 'chunk length T must be even for HostObs ring buffer'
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
        cur = torch.cuda.current_stream(self.dev)
        src = self.slots[t % 2]
        if self.pack6:
            cur.wait_event(self.copied[(t - 1) % 2])
            if self.lib.rl_pack6(ctypes.c_void_p(src.data_ptr()), ctypes.c_void_p(self.packed.data_ptr()),
                                 self.N * FRAME_BYTES, ctypes.c_void_p(cur.cuda_stream)) != 0:
                raise RuntimeError(self.lib.rlenv_error().decode())
            src = self.packed
        self.d2h.wait_stream(cur)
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

    def _fetch(self, i: int):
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

    def batch(self, i: int):
        if i + 1 < self.nmb:
            self._fetch(i + 1)
        torch.cuda.current_stream(self.dev).wait_event(self.fetched[i % 2])
        return self.mbuf[i % 2]

    def done_with(self, i: int):
        self.used[i % 2].record(torch.cuda.current_stream(self.dev))


class MultiGameSlotBank:
    """Generalized unimodal slot bank for any of the 10 dedicated games."""

    def __init__(self, slug: str, env: RlEnv, style_routes_dir: Path | None, fallback_route: Path | None,
                 p_saved: float = 0.85):
        self.slug = slug
        self.styles = GAME_STYLES[slug]
        self.env = env
        self.style_routes_dir = style_routes_dir
        self.fallback_route = fallback_route
        self.cap = env.level_cap
        self.p_saved = float(p_saved)
        self.slot_keys = {}
        self.by_slot = []
        self.power_on_trajs = {}
        self._all_trajs = []
        self._pending_writes = []
        self.max_btn_len = 1
        self._gpu_dirty = True
        self._load_all()
        self._flush_slot_writes()
        self._update_plan()

    def _assign_tid(self, tr: dict):
        if 'tid' not in tr:
            tr['tid'] = len(self._all_trajs)
            self._all_trajs.append(tr)
            self._gpu_dirty = True
        return tr

    def _register_slot(self, start_rec: dict, buttons: np.ndarray, style: int, stage: int,
                       source: str, base_weight: float, replace: bool = False, init_prev: int = 0):
        if len(buttons) < 4:
            return
        mem_b = start_rec['mem'].tobytes()
        key = mem_b[:512] + mem_b[-512:] + start_rec['frame'].tobytes()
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
            source=source, base_weight=float(base_weight), init_prev=int(init_prev),
        ))

    def _register_route_file(self, route_path: Path, style_ids, source_prefix: str, base_weight: float, replace: bool):
        with np.load(route_path, allow_pickle=False) as d:
            btns = d['buttons'].astype(np.int16)
            for sid in style_ids:
                self.power_on_trajs[sid] = self._assign_tid(dict(
                    buttons=btns.copy(), style=sid, stage=0, is_full=True,
                    source=f'{source_prefix}_full:{self.styles[sid]}', base_weight=base_weight, init_prev=0,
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
                                f'{source_prefix}_win:{self.styles[sid]}:w{wi}',
                                base_weight, replace=replace, init_prev=int(w_prev[wi]),
                            )
            elif 'entry_steps' in d.files:
                esteps = d['entry_steps'].tolist()
                entries = {k: d[f'entry_{k}'] for k in slotlib.FIELDS}
                for stg in range(len(esteps)):
                    t0 = int(esteps[stg])
                    t1 = int(esteps[stg + 2]) if stg + 2 < len(esteps) else len(btns)
                    st_rec = {k: v[stg:stg + 1].copy() for k, v in entries.items()}
                    seg = btns[t0:t1].copy()
                    iprev = int(btns[t0 - 1]) if t0 > 0 else 0
                    for sid in style_ids:
                        self._register_slot(
                            st_rec, seg, sid, stg,
                            f'{source_prefix}_stg:{self.styles[sid]}:L{stg}',
                            base_weight, replace=replace, init_prev=iprev,
                        )
            elif 'steps' in d.files and 'state_mem' in d.files:
                # Compatible with runs/routes/<game>-game/route.npz format!
                steps = d['steps'].tolist()
                levels = d['levels'].tolist() if 'levels' in d.files else [0] * len(steps)
                states = {k: d[f'state_{k}'] for k in slotlib.FIELDS}
                stride = max(1, len(steps) // 160)
                for idx in range(0, len(steps), stride):
                    t0 = int(steps[idx])
                    t1 = min(len(btns), t0 + 420)
                    if t1 - t0 < 16:
                        continue
                    st_rec = {k: v[idx:idx + 1].copy() for k, v in states.items()}
                    seg = btns[t0:t1].copy()
                    iprev = int(btns[t0 - 1]) if t0 > 0 else 0
                    for sid in style_ids:
                        self._register_slot(
                            st_rec, seg, sid, int(levels[idx]),
                            f'{source_prefix}_st:{self.styles[sid]}:i{idx}',
                            base_weight, replace=replace, init_prev=iprev,
                        )

    def _load_all(self):
        loaded = set()
        if self.style_routes_dir and self.style_routes_dir.exists():
            for sid, sname in enumerate(self.styles):
                for fname in ('full_win_route.npz', 'route.npz'):
                    fp = self.style_routes_dir / sname / fname
                    if fp.exists():
                        self._register_route_file(fp, [sid], 'style', 1.5, replace=True)
                        loaded.add(sid)
                        break
        missing = [sid for sid in range(8) if sid not in loaded]
        if missing and self.fallback_route and self.fallback_route.exists():
            self._register_route_file(self.fallback_route, missing, 'base', 1.0, replace=False)
        assert len(self.power_on_trajs) == 8, f'Expected 8 style routes (or fallback), got {len(self.power_on_trajs)}'

    def _flush_slot_writes(self):
        if not self._pending_writes:
            return
        sids = [s for s, _ in self._pending_writes]
        batched = {k: np.concatenate([r[k] for _, r in self._pending_writes], axis=0) for k in slotlib.FIELDS}
        slotlib.write(self.env, 0, sids, batched)
        self._pending_writes.clear()

    def _update_plan(self):
        U = len(self.by_slot)
        if U == 0:
            self.env.set_level_plan(0, 0.0, None)
            return
        w = np.zeros(self.cap, dtype=np.float64)
        w[:U] = 1.0 / U
        self.env.set_level_plan(0, self.p_saved, w)

    def sync_tables(self, dev: torch.device):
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
        self.traj_len = torch.from_numpy(lens).to(dev)
        self.traj_mood = torch.from_numpy(moods).to(dev)
        self.traj_init_prev = torch.from_numpy(iprevs).to(dev)
        self.max_btn_len = Lmax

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
                slot_tids[sid, 0] = po_tids[0]
        self.slot_tids = torch.from_numpy(slot_tids).to(dev)
        self.slot_cnt = torch.from_numpy(slot_cnt).to(dev)
        self.po_tids = torch.from_numpy(po_tids).to(dev)


class BCChunkWrapper(torch.nn.Module):
    def __init__(self, policy: Policy, compile_encode: bool = False):
        super().__init__()
        self.policy = policy
        self.encode_fn = torch.compile(policy.encode, dynamic=False) if compile_encode else policy.encode

    def forward(self, obs_flat, emph, tl, prev, mood, h0, starts, masks, act, valid, denom, use_amp=False):
        tt, bb = emph.shape[0], emph.shape[1]
        ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_amp else nullcontext()
        with ctx:
            z = self.encode_fn(obs_flat, emph.flatten(0, 1), tl.flatten(0, 1),
                               unpack(prev.flatten(0, 1).long()), mood=mood.flatten(0, 1))
        hid, hT = self.policy.recur(z.view(tt, bb, -1), h0, starts)
        parts_tgt = unpack(act.flatten(0, 1).long())
        logp, _ = self.policy.evaluate(hid.flatten(0, 1), masks.flatten(0, 1), parts_tgt)
        v_flat = valid.flatten(0, 1).float()
        val_touch = 0.0 * self.policy.value(hid.flatten(0, 1)).sum()
        loss = -(logp * v_flat).sum() / denom + val_touch
        with torch.no_grad():
            g_parts, _ = self.policy.act(hid.flatten(0, 1), masks.flatten(0, 1), greedy=True)
            eq = ((g_parts[0] == parts_tgt[0]) & (g_parts[1] == parts_tgt[1]) & (g_parts[2] == parts_tgt[2])).float()
            correct = (eq * v_flat).sum()
        return loss, hT.detach(), correct


class PPOChunkWrapper(torch.nn.Module):
    def __init__(self, policy: Policy, compile_encode: bool = False):
        super().__init__()
        self.policy = policy
        self.encode_fn = torch.compile(policy.encode, dynamic=False) if compile_encode else policy.encode

    def forward(self, obs_flat, emph, tl, prev, mood, h0, starts, masks, act, old_logp,
                anchor_logp, adv, ret_target, clip_eps, vf_coef, ent_coef, kl_coef, use_amp=False):
        tt, bb = emph.shape[0], emph.shape[1]
        ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_amp else nullcontext()
        with ctx:
            z = self.encode_fn(obs_flat, emph.flatten(0, 1), tl.flatten(0, 1),
                               unpack(prev.flatten(0, 1).long()), mood=mood.flatten(0, 1))
        hid, _ = self.policy.recur(z.view(tt, bb, -1), h0, starts)
        h_flat = hid.flatten(0, 1)
        parts = unpack(act.flatten(0, 1).long())
        logp, ent = self.policy.evaluate(h_flat, masks.flatten(0, 1), parts)
        v_logits = self.policy.value(h_flat)

        olp = old_logp.flatten(0, 1)
        adv_f = adv.flatten(0, 1)
        ratio = (logp - olp).clamp(-10.0, 10.0).exp()
        surr1 = ratio * adv_f
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_f
        pi_loss = -torch.minimum(surr1, surr2).mean()

        # HL-Gauss cross-entropy value loss
        vf_loss = -(ret_target.flatten(0, 1) * F.log_softmax(v_logits.float(), dim=-1)).sum(-1).mean()
        ent_loss = -ent.mean()

        # KL anchor to frozen Stage 2 winning policy (keeps win capability locked while optimizing style!)
        if kl_coef > 0.0 and anchor_logp is not None:
            kl_diff = (logp - anchor_logp.flatten(0, 1)).clamp(-10.0, 10.0)
            kl_loss = 0.5 * (kl_diff * kl_diff).mean()
        else:
            kl_loss = torch.zeros((), device=logp.device)

        total = pi_loss + vf_coef * vf_loss + ent_coef * ent_loss + kl_coef * kl_loss
        return total, pi_loss.detach(), vf_loss.detach(), ent.mean().detach(), kl_loss.detach()


def save_ckpt_atomic(path: Path, model_raw: Policy, cfg: dict, chunk_idx: int, total_dec: int,
                     stage: str, style_norm: PerStyleReturnNorm | None = None):
    tmp = path.with_suffix('.pt.tmp')
    payload = dict(
        model={k: v.detach().cpu() for k, v in model_raw.state_dict().items()},
        cfg=cfg,
        it=chunk_idx,
        decisions=total_dec,
        stage=stage,
        version='multigame-3stage-v1',
    )
    if style_norm is not None:
        payload['style_norm'] = style_norm.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_bc(a, model_raw, dev, ddp, rank, world, local_rank, is_5090, cfg):
    use_cuda = dev.type == 'cuda'
    N = a.batch_envs if (not use_cuda or is_5090 or a.batch_envs_4090 <= 0) else a.batch_envs_4090
    n_mb = max(1, (a.batch_envs + a.minibatch - 1) // a.minibatch)
    local_mb = max(1, N // n_mb)
    assert N == n_mb * local_mb, f'N={N} must equal n_mb={n_mb} * local_mb={local_mb}'

    lib_path = None if use_cuda else (REPO / 'rl' / 'build' / 'librlenv_cpu.so')
    CAP = a.slot_cap
    env = RlEnv({a.game: N}, device=dev, seed=300 + rank * 79, sticky=False, idle_max=0, dropout=False,
                level_cap=CAP, level_slots=CAP, lib_path=lib_path)
    if use_cuda:
        set_lanes(env, a.lanes_5090 if is_5090 else a.lanes_4090)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_episode_limit(100000)
    env.bind_cur_start()

    bank = MultiGameSlotBank(a.game, env, a.style_routes, a.fallback_route, p_saved=a.p_saved)
    bank.sync_tables(dev)

    T = a.chunk
    use_host_obs = use_cuda and bool(a.host_obs) and hasattr(env.lib, 'rl_host_alloc')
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

    if use_host_obs:
        env.bind_obs(host_obs.slot(0), emph_b[0])
    env.start()

    sl0 = env.cur_start.long()
    is_po = sl0 < 0
    sl_safe = sl0.clamp(0, CAP - 1)
    r_idx = torch.randint(0, 8, (N,), device=dev) % bank.slot_cnt[sl_safe]
    traj_id = torch.where(is_po, bank.po_tids[torch.arange(N, device=dev) % 8], bank.slot_tids[sl_safe, r_idx])
    pos = torch.zeros(N, dtype=torch.long, device=dev)
    zero_i64 = torch.zeros(N, dtype=torch.long, device=dev)
    tlen = bank.traj_len[traj_id].clone()
    mood = bank.traj_mood[traj_id].clone()
    prev_ids = bank.traj_init_prev[traj_id].clone()
    h = torch.zeros(N, model_raw.core, device=dev)
    just_reset = torch.ones(N, dtype=torch.bool, device=dev)

    wrapper = BCChunkWrapper(model_raw, compile_encode=use_cuda and bool(a.compile))
    ddp_model = DDP(wrapper, device_ids=[local_rank], broadcast_buffers=False,
                    find_unused_parameters=False, gradient_as_bucket_view=True) if ddp else wrapper
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=a.lr, eps=1e-5, weight_decay=a.weight_decay,
                            fused=use_cuda)

    ckpt_latest = a.run / 'ckpt_latest.pt'
    t0, t_save = time.time(), time.time()
    total_dec = 0
    chunk_idx = 0

    while (time.time() - t0) < a.max_hours * 3600 and not (a.run / 'STOP').exists():
        if a.max_chunks > 0 and chunk_idx >= a.max_chunks:
            break
        chunk_idx += 1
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
                mood_b[t].copy_(mood)

                act_t = bank.btn_table[traj_id, pos.clamp(max=max_idx)]
                act_b[t].copy_(act_t)
                valid_b[t].copy_(pos < tlen)
                env.actions.copy_(act_t)
                env.kill.copy_((pos + 1 >= tlen).to(torch.uint8))
                if use_host_obs:
                    host_obs.before_write(t)
                    env.bind_obs(host_obs.slot(t + 1), emph_b[t + 1])
                env.step()
                if use_host_obs:
                    host_obs.saved(t + 1)

                done_g = env.done.bool()
                pos.add_(1)
                prev_ids = act_t
                just_reset = done_g

                sl_n = env.cur_start.long()
                is_po = sl_n < 0
                sl_s = sl_n.clamp(0, CAP - 1)
                ri = torch.randint(0, 8, (N,), device=dev) % bank.slot_cnt[sl_s]
                ntid = torch.where(is_po, bank.po_tids[torch.randint(0, 8, (N,), device=dev)], bank.slot_tids[sl_s, ri])
                traj_id = torch.where(done_g, ntid, traj_id)
                pos = torch.where(done_g, zero_i64, pos)
                tlen = torch.where(done_g, bank.traj_len[ntid], tlen)
                mood = torch.where(done_g, bank.traj_mood[ntid], mood)
                prev_ids = torch.where(done_g, bank.traj_init_prev[ntid], prev_ids)

            if use_host_obs:
                torch.cuda.synchronize(dev)

        new_h = h.clone()
        loss_acc, corr_acc = 0.0, 0.0
        for p_idx in range(a.passes):
            order = list(range(n_mb))
            if p_idx > 0:
                random.shuffle(order)
            if use_host_obs:
                perm = np.concatenate([np.arange(bi * local_mb, (bi + 1) * local_mb, dtype=np.int64) for bi in order])
                host_obs.epoch(perm)
            opt.zero_grad(set_to_none=True)
            for mi, bi in enumerate(order):
                sl = slice(bi * local_mb, (bi + 1) * local_mb)
                obs_f = host_obs.batch(mi) if use_host_obs else obs_b[:, sl].flatten(0, 1)
                loss, hT, corr = ddp_model(
                    obs_f, emph_b[:T, sl], tl_b[:, sl], prev_b[:, sl], mood_b[:, sl],
                    h[sl], starts_b[:, sl], masks_b[:, sl], act_b[:, sl], valid_b[:, sl],
                    float(T * local_mb), use_amp=use_cuda,
                )
                loss.backward()
                if use_host_obs:
                    host_obs.done_with(mi)
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                loss_acc += float(loss.item()) / (n_mb * a.passes)
                if p_idx == 0:
                    corr_acc += float(corr.item())
                if p_idx == a.passes - 1:
                    new_h[sl] = hT
        if use_host_obs:
            emph_b[0].copy_(emph_b[T])
        h = new_h
        total_dec += T * N * world
        if rank == 0 and (chunk_idx == 1 or chunk_idx % max(1, a.log_every) == 0):
            print(f'[bc:{a.game}] chunk={chunk_idx} decs={total_dec} nll={loss_acc:.4f} acc={100*corr_acc/(T*N):.2f}%',
                  flush=True)
        if rank == 0 and (time.time() - t_save >= a.save_every):
            t_save = time.time()
            save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec, 'bc')

    if rank == 0:
        save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec, 'bc')


def run_ppo(a, model_raw, anchor_raw, dev, ddp, rank, world, local_rank, is_5090, cfg):
    use_cuda = dev.type == 'cuda'
    N = a.batch_envs if (not use_cuda or is_5090 or a.batch_envs_4090 <= 0) else a.batch_envs_4090
    n_mb = max(1, (a.batch_envs + a.minibatch - 1) // a.minibatch)
    local_mb = max(1, N // n_mb)
    assert N == n_mb * local_mb, f'N={N} must equal n_mb={n_mb} * local_mb={local_mb}'

    scorer = GameStyleScorer(a.game, count=N, device=dev, gamma=a.gamma, style_budget=a.style_budget)
    style_norm = PerStyleReturnNorm(n_styles=8, device=dev)
    hl = HLGauss(vmin=-10.0, vmax=10.0, bins=101, device=dev)

    lib_path = None if use_cuda else (REPO / 'rl' / 'build' / 'librlenv_cpu.so')
    env = RlEnv({a.game: N}, device=dev, seed=700 + rank * 131, sticky=bool(a.sticky),
                idle_max=a.idle_max, dropout=bool(a.dropout), level_cap=0, lib_path=lib_path)
    if use_cuda:
        set_lanes(env, a.lanes_5090 if is_5090 else a.lanes_4090)
    env.bind_ram(scorer.ram_addrs)
    env.start()

    T = a.chunk
    obs_b = torch.empty((T, N, 4, 224, 240), dtype=torch.uint8, device=dev)
    emph_b = torch.empty((T, N, 4, 224), dtype=torch.uint8, device=dev)
    tl_b = torch.empty((T, N, 8, 45), dtype=torch.uint8, device=dev)
    masks_b = torch.empty((T, N, 19), dtype=torch.uint8, device=dev)
    prev_b = torch.empty((T, N), dtype=torch.int16, device=dev)
    mood_b = torch.empty((T, N), dtype=torch.long, device=dev)
    starts_b = torch.empty((T, N), dtype=torch.bool, device=dev)
    act_b = torch.empty((T, N), dtype=torch.int16, device=dev)
    logp_b = torch.empty((T, N), dtype=torch.float32, device=dev)
    anchor_lp_b = torch.empty((T, N), dtype=torch.float32, device=dev)
    val_b = torch.empty((T, N), dtype=torch.float32, device=dev)
    rew_b = torch.empty((T, N), dtype=torch.float32, device=dev)
    done_b = torch.empty((T, N), dtype=torch.bool, device=dev)
    style_r_b = torch.empty((T, N), dtype=torch.float32, device=dev)

    mood = torch.arange(N, dtype=torch.long, device=dev) % 8
    prev_ids = torch.zeros(N, dtype=torch.int16, device=dev)
    just_reset = torch.ones(N, dtype=torch.bool, device=dev)
    h = torch.zeros(N, model_raw.core, device=dev)
    h_anc = torch.zeros(N, model_raw.core, device=dev) if anchor_raw is not None else None
    before_ram = env.ram.clone()

    wrapper = PPOChunkWrapper(model_raw, compile_encode=use_cuda and bool(a.compile))
    ddp_model = DDP(wrapper, device_ids=[local_rank], broadcast_buffers=False,
                    find_unused_parameters=False, gradient_as_bucket_view=True) if ddp else wrapper
    opt = torch.optim.AdamW(ddp_model.parameters(), lr=a.lr, eps=1e-5, weight_decay=a.weight_decay,
                            fused=use_cuda)

    ckpt_latest = a.run / 'ckpt_latest.pt'
    t0, t_save = time.time(), time.time()
    total_dec = 0
    chunk_idx = 0

    while (time.time() - t0) < a.max_hours * 3600 and not (a.run / 'STOP').exists():
        if a.max_chunks > 0 and chunk_idx >= a.max_chunks:
            break
        chunk_idx += 1
        h0_chunk = h.clone()

        with torch.no_grad():
            for t in range(T):
                obs_b[t].copy_(env.obs)
                emph_b[t].copy_(env.emph)
                tl_b[t].copy_(env.timeline)
                masks_b[t].copy_(env.masks)
                prev_b[t].copy_(prev_ids)
                starts_b[t].copy_(just_reset)
                mood_b[t].copy_(mood)

                ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_cuda else nullcontext()
                with ctx:
                    z = model_raw.encode(env.obs, env.emph, env.timeline, unpack(prev_ids.long()), mood=mood)
                h = model_raw.gru(z.float(), torch.where(just_reset[:, None], torch.zeros_like(h), h))
                parts, lp = model_raw.act(h, env.masks, greedy=False)
                act_t = pack(parts).to(torch.int16)
                val_t = hl.mean(model_raw.value(h))

                if anchor_raw is not None:
                    with ctx:
                        za = anchor_raw.encode(env.obs, env.emph, env.timeline, unpack(prev_ids.long()), mood=mood)
                    h_anc = anchor_raw.gru(za.float(), torch.where(just_reset[:, None], torch.zeros_like(h_anc), h_anc))
                    alp, _ = anchor_raw.evaluate(h_anc, env.masks, parts)
                    anchor_lp_b[t].copy_(alp)
                else:
                    anchor_lp_b[t].copy_(lp)

                act_b[t].copy_(act_t)
                logp_b[t].copy_(lp)
                val_b[t].copy_(val_t)

                env.actions.copy_(act_t)
                env.step()

                done_g = env.done.bool()
                ev = env.events
                mile_g = ((ev & 2) != 0) | ((ev & 8) != 0)
                after_ram = env.ram.clone()
                s_rew, _ = scorer.step(before_ram, after_ram, done_g, mile_g, mood)
                before_ram = after_ram

                # Win-gated task reward: keep native clears, wins, deaths, progress guide
                parts_r = env.parts
                task_r = (0.35 * parts_r[:, PART_PROGRESS] + parts_r[:, PART_LEVEL]
                          + parts_r[:, PART_DEATH] + parts_r[:, PART_WIN])
                end_code = env.info[:, 2].long()
                failed = done_g & ((end_code == 1) | (end_code == 4) | (end_code == 7))
                task_r = task_r - a.fail_penalty * failed.float()

                rew_b[t].copy_(task_r)
                style_r_b[t].copy_(s_rew)
                done_b[t].copy_(done_g)
                prev_ids = torch.where(done_g, torch.zeros_like(act_t), act_t)
                just_reset = done_g
                # Rotate mood uniformly on episode end
                new_mood = torch.randint(0, 8, (N,), device=dev)
                mood = torch.where(done_g, new_mood, mood)

            # Bootstrap value
            ctx = torch.autocast('cuda', dtype=torch.bfloat16) if use_cuda else nullcontext()
            with ctx:
                z_last = model_raw.encode(env.obs, env.emph, env.timeline, unpack(prev_ids.long()), mood=mood)
            h_last = model_raw.gru(z_last.float(), torch.where(just_reset[:, None], torch.zeros_like(h), h))
            next_val = hl.mean(model_raw.value(h_last))

            # Per-style normalization of dense style reward, then combine with win-gated task reward
            style_norm.update(style_r_b, mood_b)
            s_norm = style_norm.normalize(style_r_b, mood_b)
            tot_rew = rew_b + a.style_coef * s_norm

            # GAE
            adv = torch.zeros_like(tot_rew)
            gae = torch.zeros(N, dtype=torch.float32, device=dev)
            for t in reversed(range(T)):
                nt = (~done_b[t]).float()
                v_next = next_val if t == T - 1 else val_b[t + 1]
                delta = tot_rew[t] + a.gamma * v_next * nt - val_b[t]
                gae = delta + a.gamma * a.gae_lambda * nt * gae
                adv[t] = gae
            rets = adv + val_b
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ret_tgt = hl.target(rets)

        pi_acc = vf_acc = ent_acc = kl_acc = 0.0
        for _ in range(a.passes):
            order = list(range(n_mb))
            random.shuffle(order)
            opt.zero_grad(set_to_none=True)
            for bi in order:
                sl = slice(bi * local_mb, (bi + 1) * local_mb)
                tot_l, pi_l, vf_l, ent_m, kl_l = ddp_model(
                    obs_b[:, sl].flatten(0, 1), emph_b[:, sl], tl_b[:, sl], prev_b[:, sl], mood_b[:, sl],
                    h0_chunk[sl], starts_b[:, sl], masks_b[:, sl], act_b[:, sl], logp_b[:, sl],
                    anchor_lp_b[:, sl] if anchor_raw is not None else None,
                    adv[:, sl], ret_tgt[:, sl], a.clip_eps, a.vf_coef, a.ent_coef, a.kl_coef,
                    use_amp=use_cuda,
                )
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                d_n = n_mb * a.passes
                pi_acc += float(pi_l.item()) / d_n
                vf_acc += float(vf_l.item()) / d_n
                ent_acc += float(ent_m.item()) / d_n
                kl_acc += float(kl_l.item()) / d_n

        total_dec += T * N * world
        if rank == 0 and (chunk_idx == 1 or chunk_idx % max(1, a.log_every) == 0):
            print(f'[ppo:{a.game}] chunk={chunk_idx} decs={total_dec} pi={pi_acc:+.4f} vf={vf_acc:.4f} '
                  f'ent={ent_acc:.3f} kl={kl_acc:.4f} task_r={rew_b.mean().item():+.4f} style_r={style_r_b.mean().item():+.4f}',
                  flush=True)
        if rank == 0 and (time.time() - t_save >= a.save_every):
            t_save = time.time()
            save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec, 'ppo', style_norm)

    if rank == 0:
        save_ckpt_atomic(ckpt_latest, model_raw, cfg, chunk_idx, total_dec, 'ppo', style_norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True, choices=DEDICATED_10)
    ap.add_argument('--stage', required=True, choices=('bc', 'ppo'))
    ap.add_argument('--run-dir', dest='run', type=Path, required=True)
    ap.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    ap.add_argument('--style-routes', type=Path, default=None)
    ap.add_argument('--fallback-route', type=Path, default=None)
    ap.add_argument('--init', type=Path, default=None)
    ap.add_argument('--batch-envs', type=int, default=1536)
    ap.add_argument('--batch-envs-4090', type=int, default=0)
    ap.add_argument('--cuda-lib-5090', type=str, default=str(REPO / 'rl/build/librlenv_cuda_sm120.so'))
    ap.add_argument('--cuda-lib-4090', type=str, default=str(REPO / 'rl/build/librlenv_cuda_sm89.so'))
    ap.add_argument('--slot-cap', type=int, default=2048)
    ap.add_argument('--p-saved', type=float, default=0.85)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--minibatch', type=int, default=128)
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--host-obs', type=int, default=1)
    ap.add_argument('--pack6', type=int, default=1)
    ap.add_argument('--lanes-5090', type=int, default=8)
    ap.add_argument('--lanes-4090', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--compile', type=int, default=1)
    # Stage 3 Win-Gated Style-PPO hyperparams
    ap.add_argument('--gamma', type=float, default=0.995)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--clip-eps', type=float, default=0.2)
    ap.add_argument('--vf-coef', type=float, default=0.5)
    ap.add_argument('--ent-coef', type=float, default=0.005)
    ap.add_argument('--kl-coef', type=float, default=0.05)
    ap.add_argument('--style-coef', type=float, default=0.04)
    ap.add_argument('--style-budget', type=float, default=0.50)
    ap.add_argument('--fail-penalty', type=float, default=1.0)
    ap.add_argument('--sticky', type=int, default=0)
    ap.add_argument('--idle-max', type=int, default=0)
    ap.add_argument('--dropout', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=10)
    ap.add_argument('--save-every', type=float, default=60.0)
    ap.add_argument('--max-hours', type=float, default=8.0)
    ap.add_argument('--max-chunks', type=int, default=0)
    a = ap.parse_args()

    ddp = 'RANK' in os.environ and a.device == 'cuda'
    if ddp:
        dist.init_process_group('nccl')
        rank, world, local_rank = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    else:
        rank, world, local_rank = 0, 1, 0

    is_5090 = False
    if a.device == 'cuda':
        torch.cuda.set_device(local_rank)
        dev = torch.device(f'cuda:{local_rank}')
        cc = torch.cuda.get_device_capability(local_rank)
        is_5090 = cc[0] >= 12
        if is_5090 and Path(a.cuda_lib_5090).exists():
            os.environ['RL_CUDA_LIB'] = a.cuda_lib_5090
        elif (not is_5090) and Path(a.cuda_lib_4090).exists():
            os.environ['RL_CUDA_LIB'] = a.cuda_lib_4090
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        dev = torch.device('cpu')

    a.run.mkdir(parents=True, exist_ok=True)
    cfg = dict(core=512, moods=8, ram_io=0, style_film=True, game=a.game,
               styles=list(GAME_STYLES[a.game]), gamma=a.gamma, games=[a.game])
    model_raw = Policy(core=512, moods=8, ram=False, style_film=True).to(dev)
    anchor_raw = None

    load_path = (a.run / 'ckpt_latest.pt') if (a.run / 'ckpt_latest.pt').exists() else a.init
    if load_path and load_path.exists():
        sd = torch.load(load_path, map_location='cpu', weights_only=False)
        model_raw.load_state_dict(sd['model'], strict=False)
        if rank == 0:
            print(f'[init] Loaded {load_path}', flush=True)
        if a.stage == 'ppo' and a.kl_coef > 0.0:
            anchor_raw = Policy(core=512, moods=8, ram=False, style_film=True).to(dev)
            anchor_sd = torch.load(a.init if (a.init and a.init.exists()) else load_path,
                                   map_location='cpu', weights_only=False)
            anchor_raw.load_state_dict(anchor_sd['model'], strict=False)
            anchor_raw.eval()
            for p in anchor_raw.parameters():
                p.requires_grad_(False)
    if dev.type == 'cuda':
        model_raw = model_raw.to(memory_format=torch.channels_last)
        if anchor_raw is not None:
            anchor_raw = anchor_raw.to(memory_format=torch.channels_last)

    if a.stage == 'bc':
        run_bc(a, model_raw, dev, ddp, rank, world, local_rank, is_5090, cfg)
    else:
        run_ppo(a, model_raw, anchor_raw, dev, ddp, rank, world, local_rank, is_5090, cfg)

    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
