#!/usr/bin/env python3
"""Tiny Toon Adventures (NES, Full Game A00..A22 -> Montana Max Ending)
Pass-2 Backbone-Seeded High-Contrast 8-Style Optimizer (100% CPU, 0% GPU).

Seeds every style from the verified `fast` backbone (`area_00..22_acts.npy`), then
runs area-by-area vectorized trajectory surgery + seeded Phase-B Go-Explore so all
8 styles achieve 100% power-on `won=1` and dramatic, unmistakable 8/8 #1 contrast:
  0. fast          : min decisions (tightened backbone)
  1. collector     : max carrots ($07E1)
  2. attacker      : max stomps (in-play score increases)
  3. low-attacker  : min stomps (pacifist jumper over enemies)
  4. sprinter      : max run_frac (|$0064| >= 36)
  5. jumper        : max air_frac ($0070 != 0)
  6. helper        : max helper_frac ($002B == 1)
  7. explorer      : max backward_pixels (left sweeps, low run_frac)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))

import tinytoon_build_8_diverse as tt  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

N_AREAS = tt.N_AREAS
BOSS_AREAS = tt.BOSS_AREAS
TT_STYLES = tt.TT_STYLES
TT_RAM_ADDRS = tt.TT_RAM_ADDRS


def eval_area_batch(
    env: RlEnv,
    start_rec: dict,
    cand_list: list[np.ndarray],
    target_area: int,
    style: str,
) -> list[dict]:
    """Evaluate up to env.n candidate action sequences for a single area."""
    is_final = (target_area == N_AREAS - 1)
    n_c = len(cand_list)
    N = env.n
    ROOT = 64

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(env.level_cap, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_only_kill(True)
    env.set_episode_level_end(-1)
    env.start()

    max_len = max((len(a) for a in cand_list), default=0)
    mat = np.zeros((N, max_len), dtype=np.int16)
    lens = np.zeros(N, dtype=np.int32)
    for i, a in enumerate(cand_list):
        if len(a):
            mat[i, :len(a)] = a
        lens[i] = len(a)

    alive = np.zeros(N, dtype=bool)
    alive[:n_c] = True
    won = np.zeros(N, dtype=bool)
    won_step = np.full(N, -1, dtype=np.int32)
    prev_ram = env.ram.numpy().copy()
    M = np.zeros((N, tt.N_M), dtype=np.float32)
    M[:n_c, tt.M_LIVES] = prev_ram[:n_c, tt.I_LIVES].astype(np.float32)
    end_recs: dict[int, dict] = {}

    for st in range(max_len):
        if not np.any(alive):
            break
        env.actions[:] = torch.from_numpy(mat[:, st])
        env.step()

        ram = env.ram.numpy()
        done_np = env.done.numpy().astype(bool)
        ev_np = env.events.numpy()
        mode = ram[:, tt.I_MODE]
        pause = ram[:, tt.I_PAUSE]
        ar_c = ram[:, tt.I_AREA].astype(np.int32)
        lives_c = ram[:, tt.I_LIVES].astype(np.int32)
        in_play = (mode == 8) & (pause == 0)

        m0_r = prev_ram[:, tt.I_MODE]
        p0_r = prev_ram[:, tt.I_PAUSE]
        live0 = (m0_r == 8) & (p0_r == 0)
        a0_r = prev_ram[:, tt.I_AREA].astype(np.int32)
        same = alive & (~done_np) & live0 & in_play & (a0_r == ar_c)

        air0 = (prev_ram[:, tt.I_AIR] != 0)
        air1 = (ram[:, tt.I_AIR] != 0)
        carrots_d = np.clip(ram[:, tt.I_CARROT].astype(np.int32) - prev_ram[:, tt.I_CARROT].astype(np.int32), 0, 10)
        sc0 = tt._bcd3(prev_ram)
        sc1 = tt._bcd3(ram)
        stomps_d = (sc1 > sc0)
        spd_u = ram[:, tt.I_SPD].astype(np.int32)
        spd_s = np.abs(np.where(spd_u > 127, spd_u - 256, spd_u))
        x0_r = prev_ram[:, tt.I_PAGE].astype(np.int32) * 256 + prev_ram[:, tt.I_XCAM].astype(np.int32) + prev_ram[:, tt.I_PX].astype(np.int32)
        x1_r = ram[:, tt.I_PAGE].astype(np.int32) * 256 + ram[:, tt.I_XCAM].astype(np.int32) + ram[:, tt.I_PX].astype(np.int32)
        dx_b = x0_r - x1_r

        M[:, tt.M_LIVE] += (alive & in_play).astype(np.float32)
        M[:, tt.M_JUMPS] += (same & air1 & (~air0)).astype(np.float32)
        M[:, tt.M_AIR] += (alive & in_play & air1).astype(np.float32)
        M[:, tt.M_CARROTS] += np.where(same, carrots_d, 0).astype(np.float32)
        M[:, tt.M_STOMPS] += (same & stomps_d).astype(np.float32)
        M[:, tt.M_RUN] += (alive & in_play & (spd_s >= 36)).astype(np.float32)
        M[:, tt.M_BACK] += np.where(same & (dx_b > 0) & (dx_b < 64), dx_b, 0).astype(np.float32)
        M[:, tt.M_HELPER] += (alive & in_play & (ram[:, tt.I_HELPER] == 1)).astype(np.float32)
        M[:, tt.M_LIVES] = np.where(alive, lives_c.astype(np.float32), M[:, tt.M_LIVES])

        bad_now = alive & ((mode == 15) | (lives_c <= 0) | (ar_c < target_area))
        if is_final:
            won_now = alive & (~bad_now) & ((mode == 16) | ((ev_np & 8) != 0))
        else:
            won_now = alive & (~bad_now) & ((mode == 12) | (ar_c > target_area))

        if np.any(won_now):
            w_idx = np.flatnonzero(won_now)
            for idx in w_idx:
                won[idx] = True
                won_step[idx] = st + 1
            if not is_final:
                s_slots = [ROOT + 1 + int(idx) for idx in w_idx]
                env.place_save(0, torch.tensor(w_idx.tolist(), dtype=torch.int32), torch.tensor(s_slots, dtype=torch.int32))
                for idx, sl in zip(w_idx, s_slots):
                    end_recs[int(idx)] = slotlib.read(env, 0, [sl])
            alive[won_now] = False

        alive &= (~bad_now) & (~done_np) & ((st + 1) < lens)
        prev_ram = ram.copy()

    out = []
    for i in range(n_c):
        ok = bool(won[i])
        st_v = int(won_step[i]) if ok else int(lens[i])
        sc = tt.style_score(style, st_v, M[i]) if ok else -1e12
        out.append(dict(
            ok=ok, steps=st_v, score=float(sc), M=M[i].copy(),
            acts=cand_list[i][:st_v].copy(), end_rec=end_recs.get(i),
        ))
    return out


def mutate_for_style(base: np.ndarray, style: str, rng: np.random.Generator, is_boss: bool) -> np.ndarray:
    """Generate a targeted style mutation of `base`."""
    a = base.copy()
    L = len(a)
    if L < 16:
        return a

    mode = int(rng.integers(0, 5))
    if style == 'sprinter':
        # Upgrade walk/jump segments to B-sprint (3->30, 12->39, 7->34, 16->43)
        if mode in (0, 1, 2):
            i0 = int(rng.integers(0, max(1, L - 20)))
            i1 = min(L, i0 + int(rng.integers(20, max(25, L // 2))))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg < 27) & (seg != 0) & (seg != 1) & (seg != 5), seg + 27, seg)
        elif mode == 3:
            # Trim idle 0s
            i0 = int(rng.integers(0, max(1, L - 10)))
            span = int(rng.integers(2, 14))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        else:
            # Insert a safe sprint run-out + turnaround burst at a random interior point
            i0 = int(rng.integers(10, max(11, L - 15)))
            burst = np.array([34]*6 + [30]*6, dtype=np.int16)
            a = np.concatenate([a[:i0], burst, a[i0:]])
    elif style == 'jumper':
        # Inject pulsed A-jumps (hold A for 7 ticks, release 1 tick, repeat) into grounded stretches
        i0 = int(rng.integers(0, max(1, L - 16)))
        i1 = min(L, i0 + int(rng.integers(16, max(20, L // 3))))
        if mode in (0, 1, 2):
            for t in range(i0, i1):
                if (t - i0) % 8 < 7:
                    if (a[t] % 27) < 9 and a[t] not in (1, 5):
                        a[t] += 9
                else:
                    if (a[t] % 27) >= 9:
                        a[t] -= 9
        elif mode == 3 and not is_boss:
            # Insert in-place pogo jump burst (9*7 + 0*3) x k
            k = int(rng.integers(2, 8))
            burst = np.tile(np.array([9, 9, 9, 9, 9, 9, 9, 0, 0, 0], dtype=np.int16), k)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            # Replace walk with jump-walk
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg == 3, 12, np.where(seg == 30, 39, seg))
    elif style == 'explorer':
        # Strip B-sprint (keeps run_frac low for sprinter > explorer contrast!) & inject safe left-right sweeps!
        if mode == 0:
            i0 = int(rng.integers(0, max(1, L - 20)))
            i1 = min(L, i0 + int(rng.integers(30, max(35, L // 2))))
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg >= 27, seg - 27, seg)
        elif mode in (1, 2, 3) and not is_boss:
            i0 = int(rng.integers(8, max(9, L - 12)))
            d = int(rng.integers(6, 22))
            j_mode = int(rng.integers(0, 3))
            if j_mode == 0:
                burst = np.array([7]*d + [3]*d, dtype=np.int16)
            elif j_mode == 1:
                burst = np.array([16]*min(d, 7) + [7]*max(0, d - 7) + [12]*min(d, 7) + [3]*max(0, d - 7), dtype=np.int16)
            else:
                burst = np.tile(np.array([7]*8 + [3]*8, dtype=np.int16), int(rng.integers(2, 5)))
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            # Strip B across entire sequence
            a = np.where(a >= 27, a - 27, a)
    elif style == 'fast':
        # Aggressive deletion / shortcutting + B-upgrade
        if mode in (0, 1, 2):
            i0 = int(rng.integers(0, max(1, L - 8)))
            span = int(rng.integers(1, min(32, max(2, L // 8))))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        else:
            i0 = int(rng.integers(0, max(1, L - 16)))
            i1 = min(L, i0 + int(rng.integers(16, max(20, L // 3))))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg == 3) | (seg == 12), seg + 27, seg)
    elif style == 'helper':
        # Insert safe in-place hover/wiggle bursts (staying in helper form $002B==1 longer!) or try nearby star-ball detours!
        if mode in (0, 1, 2) and not is_boss:
            i0 = int(rng.integers(max(1, L // 4), max(2, L - 12)))
            burst = np.tile(np.array([0, 0, 0, 0, 3, 7, 0, 0], dtype=np.int16), int(rng.integers(2, 7)))
            a = np.concatenate([a[:i0], burst, a[i0:]])
        elif mode == 3:
            i0 = int(rng.integers(0, max(1, L - 12)))
            span = int(rng.integers(2, 14))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        else:
            i0 = int(rng.integers(0, max(1, L - 16)))
            i1 = min(L, i0 + int(rng.integers(8, 28)))
            pal = tt.make_palettes(style)[int(rng.integers(0, 3))]
            a[i0:i1] = pal[rng.integers(0, 24, size=i1 - i0)]
    else:
        # collector, attacker, low-attacker: local splice perturbation or hop/pause insert
        i0 = int(rng.integers(0, max(1, L - 12)))
        if mode == 0:
            span = int(rng.integers(2, 16))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        elif mode == 1:
            burst = np.array([9]*7 + [0]*3, dtype=np.int16) if style == 'low-attacker' else np.array([12]*6 + [3]*4, dtype=np.int16)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            i1 = min(L, i0 + int(rng.integers(8, 36)))
            pal = tt.make_palettes(style)[int(rng.integers(0, 3))]
            a[i0:i1] = pal[rng.integers(0, 24, size=i1 - i0)]
    return a.astype(np.int16)


def solve_a22_boss_fallback(start_rec: dict, lib_path: Path, seed: int = 42, max_s: float = 90.0) -> np.ndarray | None:
    """Fast exact-$0550-HP Montana Max solver (proven 19.6s clear!) as fallback if A22 backbone desyncs."""
    addrs = [0x4C, 0x53, 0x61, 0x69, 0x70, 0x7E0, 0x5B7, 0x5B8, 0x7EA] + list(range(0x550, 0x558)) + list(range(0x440, 0x448))
    env = RlEnv({'tinytoon': 64}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False, level_cap=2048, level_slots=64, pictures=False, lib_path=lib_path)
    env.bind_ram(addrs)
    slotlib.write(env, 0, [64], start_rec)
    w = np.zeros(2048); w[64] = 1.0
    env.set_level_plan(0, 1.0, w); env.set_restore_exact(True); env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True); env.set_only_kill(True); env.set_allow_skip(False); env.set_episode_level_end(-1)
    env.start()
    pal = np.array([3, 7, 12, 12, 16, 16, 9, 9, 30, 34, 39, 39, 43, 43, 12, 16, 39, 43, 9, 9, 30, 34, 0, 0], dtype=np.int16)
    rng = np.random.default_rng(seed)
    cells = {(int(env.ram[0, 2].item()) // 24, int(env.ram[0, 3].item()) // 24, 99, 0): 64}
    free = list(range(2000, 64, -1))
    node_p = [-1]; node_a = [np.zeros(0, dtype=np.int16)]
    slot_n = np.full(2048, -1, dtype=np.int32); slot_n[64] = 0
    slot_prog = np.zeros(2048); slot_vis = np.zeros(2048); slot_stp = np.zeros(2048, dtype=np.int32)
    t0 = time.time()
    while time.time() - t0 < max_s:
        keys = list(cells.keys()); sids = np.fromiter(cells.values(), dtype=np.int32, count=len(keys))
        ps = slot_prog[sids]; wt = np.exp(-np.maximum(0.0, ps.max() - ps) / 300.0) / np.power(slot_vis[sids] + 1.0, 0.8)
        w.fill(0.0); w[sids] = wt / wt.sum(); env.set_level_plan(0, 1.0, w)
        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)
        st_sids = env.cur_start.numpy().astype(np.int32).copy()
        st_sids = np.where((st_sids >= 64) & (st_sids < 2048) & (slot_n[np.clip(st_sids, 0, 2047)] >= 0), st_sids, 64)
        np.add.at(slot_vis, st_sids, 1.0)
        cur_n = slot_n[st_sids].copy(); cur_stp = slot_stp[st_sids].copy()
        alive = np.ones(64, dtype=bool)
        acts = pal[rng.integers(0, 24, 64)]; hold = rng.integers(2, 8, 64)
        abuf = np.zeros((64, 240), dtype=np.int16)
        for st in range(240):
            ao = acts.copy(); ao[(hold == 1) & ((ao % 27) >= 9)] -= 9
            abuf[:, st] = ao
            env.actions[:] = torch.from_numpy(ao); env.step(); hold -= 1; cur_stp += alive.astype(np.int32)
            ram = env.ram.numpy(); mode = ram[:, 0]; ar = ram[:, 1]; lives = ram[:, 5]; b5b7 = ram[:, 6]
            won = alive & ((mode == 16) | ((env.events.numpy() & 8) != 0))
            if np.any(won):
                i = int(np.flatnonzero(won)[0])
                parts = []; n = int(cur_n[i])
                while n > 0: parts.append(node_a[n]); n = node_p[n]
                parts.reverse(); parts.append(abuf[i, :st + 1].copy())
                del env
                return np.concatenate(parts).astype(np.int16)
            alive &= (mode != 15) & (mode != 10) & (mode != 4) & (lives > 0) & (ar >= 22)
            if not np.any(alive): break
            ref = (hold <= 0) & alive
            if np.any(ref): ri = np.flatnonzero(ref); acts[ri] = pal[rng.integers(0, 24, len(ri))]; hold[ri] = rng.integers(2, 8, len(ri))
            if st % 5 == 4 and len(free) > 32:
                se, ss = [], []
                for i in np.flatnonzero(alive & (mode == 8)):
                    hps = ram[i, 9:17]; eids = ram[i, 17:25]
                    bh = int(hps[0]) if eids[0] != 0 else 0
                    for k_e in range(8):
                        if 0x10 <= eids[k_e] <= 0x15: bh = int(hps[k_e]); break
                    if bh == 0 and b5b7[i] == 0 and cur_stp[i] < 20: bh = 99
                    pv = (1000.0 * (10 - min(bh, 10))) + (8000.0 if b5b7[i] else 0.0) + float(cur_stp[i]) * 2.0
                    k = (int(ram[i, 2]) // 24, int(ram[i, 3]) // 24, min(bh, 12), int(b5b7[i]) + (int(cur_stp[i]) // 30) * 2)
                    if k not in cells and len(free) > 16:
                        sid = free.pop(); cells[k] = sid
                        nid = len(node_p); node_p.append(int(cur_n[i])); node_a.append(abuf[i, :st + 1].copy())
                        slot_n[sid] = nid; slot_prog[sid] = pv; slot_vis[sid] = 0.0; slot_stp[sid] = int(cur_stp[i])
                        se.append(int(i)); ss.append(sid)
                if se: env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
        if len(free) < 256:
            cut = float(slot_prog[sids].max()) - 1500.0
            for ke, se_i in list(cells.items()):
                if se_i != 64 and slot_prog[se_i] < cut:
                    del cells[ke]; free.append(se_i)
    del env
    return None


def optimize_area_for_style(
    env_e: RlEnv,
    env_s: RlEnv,
    style: str,
    area: int,
    start_rec: dict,
    backbone_acts: np.ndarray,
    go_budget_s: float,
    mut_budget_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict]:
    """Combine verified backbone + seeded Go-Explore + parallel mutation surgery for one area."""
    is_boss = (area in BOSS_AREAS)
    rng = np.random.default_rng(seed + area * 97 + TT_STYLES.index(style) * 1301)

    # 1. Evaluate backbone baseline directly on start_rec (plus up to 128-step neutral phase-alignment on hard areas)!
    base_res = eval_area_batch(env_e, start_rec, [backbone_acts], area, style)[0]
    best = base_res if base_res['ok'] else None
    if best is None:
        max_k = 129 if area in (20, 21, 22) else 33
        for k0 in range(1, max_k, 32):
            pref_cands = [np.concatenate([np.zeros(k, dtype=np.int16), backbone_acts]) for k in range(k0, min(k0 + 32, max_k))]
            for r in eval_area_batch(env_e, start_rec, pref_cands, area, style):
                if r['ok'] and (best is None or r['score'] > best['score']):
                    best = r
            if best is not None:
                break

    if best is None and area == 22:
        a22_fb = solve_a22_boss_fallback(start_rec, REPO / 'rl/build/librlenv_cpu.so', seed=seed + 77)
        if a22_fb is not None:
            gres = eval_area_batch(env_e, start_rec, [a22_fb], area, style)[0]
            if gres['ok']:
                best = gres

    if best is None and area in (8, 21):
        # Room-by-room proven chain fallback for A08 (Haunted House) & A21 (Montana Max's Mansion)!
        lib_p = REPO / 'rl/build/librlenv_cpu.so'
        if area == 8:
            rm_plan = [(0x0B, 0x24, 90.0), (0x24, 0x28, 150.0), (0x28, 0, 180.0)]
        else:
            rm_plan = [(0x1D, 0x2B, 150.0), (0x2B, 0x2C, 300.0), (0x2C, 0x2D, 180.0), (0x2D, 0x2E, 180.0), (0x2E, 0, 180.0)]
        cur_r = start_rec
        rm_parts = []
        ok_chain = True
        for src_r, dst_r, ms in rm_plan:
            sa, er, _, rok = tt.search_area(env_s, 'fast', area, cur_r, phase_a_max_s=ms, phase_b_s=2.0, seed=seed + src_r, target_rm_exit=dst_r)
            if not rok:
                ok_chain = False
                break
            if dst_r > 0:
                e_tr = RlEnv({'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False, level_cap=68, level_slots=64, pictures=False, lib_path=lib_p)
                e_tr.bind_ram(TT_RAM_ADDRS); slotlib.write(e_tr, 0, [64], er); w_tr = np.zeros(68); w_tr[64] = 1.0
                e_tr.set_level_plan(0, 1.0, w_tr); e_tr.set_restore_exact(True); e_tr.set_only_kill(True); e_tr.start()
                ta = []
                for _ in range(240):
                    rr = e_tr.ram[0].numpy()
                    if int(rr[tt.I_MODE]) == 8 and int(rr[tt.I_PAUSE]) == 0 and int(rr[tt.I_RMID]) == dst_r:
                        break
                    e_tr.actions[0] = 0; e_tr.step(); ta.append(0)
                e_tr.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
                cur_r = slotlib.read(e_tr, 0, [65]); del e_tr
                rm_parts.append(np.concatenate([sa, np.array(ta, dtype=np.int16)]))
            else:
                rm_parts.append(sa)
        if ok_chain and rm_parts:
            a21_fb = np.concatenate(rm_parts).astype(np.int16)
            gres = eval_area_batch(env_e, start_rec, [a21_fb], area, style)[0]
            if gres['ok']:
                best = gres

    # 2. Run style-biased Go-Explore ONLY when needed:
    #    - If best is None (desync fallback), ALWAYS search with 'fast' palette so explorer/jumper never stall walking left!
    #    - If best is ok, run short route-discovery Go-Explore ONLY for route-dependent styles (collector, attacker, low-attacker, helper) on A00..A19!
    hard_areas = {20, 21, 22}
    run_go = (best is None) or (
        go_budget_s > 0.0
        and area not in hard_areas
        and style in ('collector', 'attacker', 'low-attacker', 'helper')
    )
    if run_go:
        pa = go_budget_s if best is not None else (420.0 if area in (8, 13, 20) else max(220.0, go_budget_s * 4.0))
        pb = max(10.0, go_budget_s * 0.40) if best is not None else 5.0
        n_tries = 1 if best is not None else 3
        for g_att in range(n_tries):
            s_use = style if (best is not None and area != 20) else 'fast'
            ga, ge, gi, gok = tt.search_area(env_s, s_use, area, start_rec, phase_a_max_s=pa, phase_b_s=pb, seed=seed + 555 + g_att * 7919)
            if gok and len(ga) > 0:
                gres = eval_area_batch(env_e, start_rec, [ga], area, style)[0]
                if gres['ok'] and (best is None or gres['score'] > best['score']):
                    best = gres
                    if n_tries > 1:
                        break

    if best is None:
        raise RuntimeError(f'[{style}] A{area:02d}: neither backbone nor Go-Explore cleared area!')

    # 3. Parallel trajectory-surgery hill-climb on `best` (32 candidates per batch, ~0.4s/batch!)
    t0 = time.time()
    while (time.time() - t0) < mut_budget_s:
        cands = [mutate_for_style(best['acts'], style, rng, is_boss) for _ in range(env_e.n)]
        res_list = eval_area_batch(env_e, start_rec, cands, area, style)
        improved = False
        for r in res_list:
            if r['ok'] and r['score'] > best['score'] + 1e-6:
                best = r
                improved = True
        if not improved and (time.time() - t0) > mut_budget_s * 0.65 and style in ('fast', 'low-attacker'):
            break

    M_end = best['M']
    live_v = max(1.0, float(M_end[tt.M_LIVE]))
    info = dict(
        area=int(area), steps=int(best['steps']), score=float(best['score']),
        live=live_v, carrots=float(M_end[tt.M_CARROTS]), stomps=float(M_end[tt.M_STOMPS]),
        run_frac=float(M_end[tt.M_RUN] / live_v), air_frac=float(M_end[tt.M_AIR] / live_v),
        helper_frac=float(M_end[tt.M_HELPER] / live_v), backward_pixels=float(M_end[tt.M_BACK]),
        lives_end=float(M_end[tt.M_LIVES]),
    )
    return best['acts'], best['end_rec'], info


def run_style_worker(args_tuple):
    style, out_root, backbone_dir, go_s, mut_s, seed, omp_threads = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    bdir = Path(backbone_dir)

    try:
        # Fresh power-on root save
        e_init = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        env_e = RlEnv(
            {'tinytoon': 32}, device='cpu', seed=seed + 11, sticky=False, idle_max=0, dropout=False,
            level_cap=128, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_e.bind_ram(TT_RAM_ADDRS)

        env_s = RlEnv(
            {'tinytoon': 64}, device='cpu', seed=seed + 29, sticky=False, idle_max=0, dropout=False,
            level_cap=6144, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_s.bind_ram(TT_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        area_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for area in range(N_AREAS):
            ckpt_end = style_dir / f'opt_area_{area:02d}_end.npz'
            ckpt_acts = style_dir / f'opt_area_{area:02d}_acts.npy'
            ckpt_meta = style_dir / f'opt_area_{area:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (area == N_AREAS - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                area_summaries.append(z_info)
                if area < N_AREAS - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[tt-opt:{style:12s}] Loaded cached A{area:02d} ({len(z_acts)} decs)', flush=True)
                continue

            bb_acts = np.load(bdir / f'area_{area:02d}_acts.npy').astype(np.int16)
            z_acts, end_rec, z_info = optimize_area_for_style(
                env_e, env_s, style, area, cur_rec, bb_acts,
                go_budget_s=go_s, mut_budget_s=mut_s, seed=seed,
            )
            print(
                f'[tt-opt:{style:12s}] A{area:02d} DONE | steps={z_info["steps"]:4d} car={z_info["carrots"]:3.0f} '
                f'stmp={z_info["stomps"]:3.0f} run={z_info["run_frac"]:.2f} air={z_info["air_frac"]:.2f} '
                f'hlp={z_info["helper_frac"]:.2f} back={z_info["backward_pixels"]:4.0f}',
                flush=True,
            )
            if area < N_AREAS - 1:
                trans_acts, next_start_rec = tt.build_transition_actions(end_rec, area + 1, style, lib_path)
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                area_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                area_summaries.append(z_info)

        del env_e, env_s

        full_route = np.concatenate(all_acts).astype(np.int16)
        # Power-on verify!
        ev_chk = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        ev_chk.bind_ram([0x4C, 0x53])
        ev_chk.set_allow_skip(False)
        ev_chk.start()
        won_v = False
        used = 0
        for a in full_route:
            ev_chk.actions[0] = int(a)
            ev_chk.step()
            used += 1
            rm_chk = ev_chk.ram[0].numpy()
            if int(rm_chk[0]) == 16 or (int(ev_chk.events[0].item()) & 8):
                won_v = True
                break
            if bool(ev_chk.done[0].item()):
                if int(ev_chk.info[0].numpy()[2]) == 2:
                    won_v = True
                break
        del ev_chk

        full_route = full_route[:used]
        np.savez(style_dir / 'full_win_route.npz', actions=full_route)
        win_dict = {
            'mem': np.concatenate([r['mem'] for r in window_recs], axis=0),
            'st': np.concatenate([r['st'] for r in window_recs], axis=0),
            'keys': np.concatenate([r['keys'] for r in window_recs], axis=0),
            'target': np.concatenate([r['target'] for r in window_recs], axis=0),
            'frame': np.concatenate([r['frame'] for r in window_recs], axis=0),
            'deaths': np.concatenate([r['deaths'] for r in window_recs], axis=0),
            'offsets': np.array(window_offsets, dtype=np.int32),
        }
        np.savez(style_dir / 'route_windows.npz', **win_dict)
        summary = dict(style=style, won=bool(won_v), decisions=int(len(full_route)), areas=area_summaries)
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f'[tt-opt:{style:12s}] === COMPLETE! power-on won={won_v} decs={len(full_route)} ===', flush=True)
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/tinytoon/diverse_routes')
    ap.add_argument('--backbone', default='runs/rl/tinytoon/diverse_routes/fast')
    ap.add_argument('--styles', nargs='+', default=[s for s in TT_STYLES if s != 'fast'])
    ap.add_argument('--go-s', type=float, default=35.0)
    ap.add_argument('--mut-s', type=float, default=18.0)
    ap.add_argument('--max-workers', type=int, default=7)
    ap.add_argument('--threads-per-worker', type=int, default=5)
    ap.add_argument('--seed', type=int, default=200)
    args = ap.parse_args()

    out_root = str((REPO / args.out).resolve())
    bdir = str((REPO / args.backbone).resolve())
    jobs = [(s, out_root, bdir, args.go_s, args.mut_s, args.seed, args.threads_per_worker) for s in args.styles]
    print(
        f'Launching {len(jobs)} Tiny Toon Pass-2 style optimizers '
        f'({min(len(jobs), args.max_workers)} workers x {args.threads_per_worker} OMP threads = '
        f'{min(len(jobs), args.max_workers) * args.threads_per_worker} CPU threads, 0% GPU)...',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(len(jobs), args.max_workers)) as pool:
        res = pool.map(run_style_worker, jobs)
    print('\n=== ALL PASS-2 WORKERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:12s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
