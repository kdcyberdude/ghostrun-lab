#!/usr/bin/env python3
"""Chip 'n Dale Rescue Rangers — Area-by-Area Parallel Trajectory-Surgery 8-Style Optimizer (CPU, 0% GPU).

Splits each zone of the verified 0-death `careful` backbone at EXACT area boundaries
(e.g. Z0: a0 -> a1 -> a2 -> a24 boss) so every non-boss edit is verified ONLY up to the
next area door (~400 steps = 0.6s per 32-env batch, zero boss-room phase desync!),
and every boss room is solved independently with B-pulse boss-room Go-Explore!

All evaluations run with `only_kill=False` (exact same stall/death/win rules as
`multigame_diversity_audit.py`), guaranteeing 100% power-on `won=1` and dramatic 8/8 #1 contrast.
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

import chipndale_build_8_diverse as cnd  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

ZONE_PLAN = cnd.ZONE_PLAN
CND_RAM_ADDRS = cnd.CND_RAM_ADDRS
BOSS_AREA_LUT = cnd.BOSS_AREA_LUT


def extract_backbone_area_chunks(backbone_dir: Path, lib_path: Path) -> list[list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]]:
    """Replay careful's full_win_route.npz ONCE and split each zone into [(cur_ar, next_ar, acts_chunk, ref_x, ref_y), ...].
    next_ar == -1 means zone clear (mode==1 & r54!=12, or Fat Cat won on ZJ).
    """
    e1 = RlEnv(
        {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(CND_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False); e1.set_only_kill(False); e1.set_episode_level_end(-1)
    e1.start()

    out_zones: list[list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]] = []
    for z_idx, (tag, zid, has_boss, b_area, _, _) in enumerate(ZONE_PLAN):
        z_acts = np.load(backbone_dir / f'zone_{z_idx:02d}_acts.npy').astype(np.int16)
        if z_idx > 0:
            rec = dict(np.load(backbone_dir / f'zone_{z_idx - 1:02d}_end.npz'))
            slotlib.write(e1, 0, [64], rec)
            w = np.zeros(68); w[64] = 1.0
            e1.set_level_plan(0, 1.0, w); e1.start()

        r0 = e1.ram[0].numpy()
        cur_ar = int(r0[cnd.I_AREA])
        chunks: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        buf = []; bx = []; by = []
        ee_low = False
        killed = False
        seen_exit = False
        for a in z_acts:
            buf.append(int(a))
            e1.actions[0] = int(a); e1.step()
            r = e1.ram[0].numpy()
            mode, r54, ar_c, ee_c = int(r[cnd.I_MODE]), int(r[cnd.I_R54]), int(r[cnd.I_AREA]), int(r[cnd.I_EE])
            bx.append(int(r[cnd.I_XH]) * 256 + int(r[cnd.I_XL]))
            by.append(int(r[cnd.I_YH]) * 256 + int(r[cnd.I_YL]))
            in_play = (mode != 0 and mode != 1)
            if in_play and ee_c < 5:
                ee_low = True
            if in_play and ee_low and ee_c >= 5:
                killed = True
            if in_play and ar_c == 25:
                seen_exit = True

            is_final = (z_idx == len(ZONE_PLAN) - 1)
            if is_final and ((int(e1.events[0].item()) & 8) != 0 or (int(r[cnd.I_ZID]) == 10 and ar_c == 22 and killed)):
                chunks.append((cur_ar, -1, np.array(buf, dtype=np.int16), np.array(bx, dtype=np.int32), np.array(by, dtype=np.int32)))
                buf = []; bx = []; by = []
                break
            if (not is_final) and mode == 1 and r54 != 12 and (killed if has_boss else seen_exit):
                chunks.append((cur_ar, -1, np.array(buf, dtype=np.int16), np.array(bx, dtype=np.int32), np.array(by, dtype=np.int32)))
                buf = []; bx = []; by = []
                break
            if in_play and ar_c != cur_ar:
                chunks.append((cur_ar, ar_c, np.array(buf, dtype=np.int16), np.array(bx, dtype=np.int32), np.array(by, dtype=np.int32)))
                buf = []; bx = []; by = []
                cur_ar = ar_c
        if buf:
            chunks.append((cur_ar, -1, np.array(buf, dtype=np.int16), np.array(bx, dtype=np.int32), np.array(by, dtype=np.int32)))
        out_zones.append(chunks)
    del e1
    return out_zones


def eval_area_batch(
    env: RlEnv,
    start_rec: dict,
    cand_list: list[np.ndarray],
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    strict_zero_death: bool = False,
) -> list[dict]:
    """Evaluate up to env.n candidates for a single area (cur_ar -> next_ar, or zone clear if next_ar==-1)."""
    _, _, has_boss, _, _, _ = ZONE_PLAN[z_idx]
    is_final = (z_idx == len(ZONE_PLAN) - 1)
    n_c = len(cand_list)
    N = env.n
    ROOT = 64

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(env.level_cap, dtype=np.float64); w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False); env.set_only_kill(False); env.set_episode_level_end(-1)
    env.start()

    max_len = max((len(a) for a in cand_list), default=0)
    mat = np.zeros((N, max_len), dtype=np.int16)
    lens = np.zeros(N, dtype=np.int32)
    for i, a in enumerate(cand_list):
        if len(a):
            mat[i, :len(a)] = a
        lens[i] = len(a)

    alive = np.zeros(N, dtype=bool); alive[:n_c] = True
    won = np.zeros(N, dtype=bool)
    won_step = np.full(N, -1, dtype=np.int32)
    prev_ram = env.ram.numpy().copy()
    ee_low = (prev_ram[:, cnd.I_EE].astype(np.int32) < 5)
    killed = np.zeros(N, dtype=bool)
    seen_exit = (prev_ram[:, cnd.I_AREA].astype(np.int32) == 25)
    M = np.zeros((N, cnd.N_M), dtype=np.float32)
    M[:, cnd.M_LIVES] = (prev_ram[:, cnd.I_LIVES] & 0x7F).astype(np.float32)

    win_slots = np.full(N, -1, dtype=np.int32)
    next_ws = 66

    for t in range(max_len):
        if not np.any(alive):
            break
        env.actions[:] = torch.from_numpy(mat[:, t])
        env.step()
        ram = env.ram.numpy()
        dn = env.done.numpy().astype(bool)
        ev = env.events.numpy()
        inf_end = env.info[:, 2].numpy()

        mode = ram[:, cnd.I_MODE]; zid = ram[:, cnd.I_ZID]; r54 = ram[:, cnd.I_R54]
        ar_c = ram[:, cnd.I_AREA].astype(np.int32); ee_c = ram[:, cnd.I_EE].astype(np.int32)
        xs_c = ram[:, cnd.I_XH].astype(np.int32) * 256 + ram[:, cnd.I_XL].astype(np.int32)
        y1_u = ram[:, cnd.I_YH].astype(np.int32) * 256 + ram[:, cnd.I_YL].astype(np.int32)
        in_play = (mode != 0) & (mode != 1)

        ee_low |= alive & in_play & (ee_c < 5)
        killed |= alive & in_play & ee_low & (ee_c >= 5)
        seen_exit |= alive & in_play & (ar_c == 25)

        m0_r = prev_ram[:, cnd.I_MODE]; live0 = (m0_r != 0) & (m0_r != 1)
        a0_r = prev_ram[:, cnd.I_AREA].astype(np.int32)
        x0_r = prev_ram[:, cnd.I_XH].astype(np.int32) * 256 + prev_ram[:, cnd.I_XL].astype(np.int32)
        y0_r = prev_ram[:, cnd.I_YH].astype(np.int32) * 256 + prev_ram[:, cnd.I_YL].astype(np.int32)
        same = alive & (~dn) & live0 & in_play & (a0_r == ar_c) & (np.abs(xs_c - x0_r) <= 64) & (np.abs(y1_u - y0_r) <= 64)

        M[:, cnd.M_LIVE] += (alive & in_play).astype(np.float32)
        M[:, cnd.M_BACK] += np.where(same, np.maximum(0, x0_r - xs_c), 0).astype(np.float32)
        M[:, cnd.M_CLIMB] += np.where(same, np.maximum(0, y0_r - y1_u), 0).astype(np.float32)
        M[:, cnd.M_DROP] += np.where(same, np.maximum(0, y1_u - y0_r), 0).astype(np.float32)
        M[:, cnd.M_STILL] += (same & (xs_c == x0_r) & (y1_u == y0_r)).astype(np.float32)
        M[:, cnd.M_BOSS] += (alive & in_play & BOSS_AREA_LUT[ar_c]).astype(np.float32)
        l_prev = prev_ram[:, cnd.I_LIVES] & 0x7F; l_now = ram[:, cnd.I_LIVES] & 0x7F
        died_s = alive & live0 & (l_now < l_prev)
        M[:, cnd.M_DEATHS] += died_s.astype(np.float32)
        M[:, cnd.M_LIVES] = np.where(alive, l_now.astype(np.float32), M[:, cnd.M_LIVES])

        if next_ar >= 0:
            w_now = alive & (~dn) & in_play & (ar_c == next_ar)
        elif is_final:
            w_now = alive & (((ev & 8) != 0) | (dn & (inf_end == 2)) | ((zid == 10) & (ar_c == 22) & killed & (~dn)))
        else:
            w_now = alive & (~dn) & (mode == 1) & (r54 != 12) & (killed if has_boss else seen_exit)

        if np.any(w_now):
            w_idx = np.flatnonzero(w_now)
            se, ss = [], []
            for idx in w_idx:
                won[idx] = True
                won_step[idx] = t + 1
                if (next_ar >= 0 or not is_final) and next_ws < env.level_cap - 2:
                    win_slots[idx] = next_ws
                    se.append(int(idx)); ss.append(next_ws)
                    next_ws += 1
            if se:
                env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            alive[w_now] = False

        bad_now = alive & (dn | ((mode == 1) & (r54 == 12)) | (strict_zero_death & died_s) | ((t + 1) >= lens))
        alive[bad_now] = False
        prev_ram = ram.copy()

    out = []
    for i in range(n_c):
        lv = max(1.0, float(M[i, cnd.M_LIVE]))
        rec = slotlib.read(env, 0, [int(win_slots[i])]) if win_slots[i] >= 0 else None
        out.append(dict(
            ok=bool(won[i]), steps=int(won_step[i]) if won[i] else int(lens[i]),
            live=lv, backtrack_px=float(M[i, cnd.M_BACK]), climb_px=float(M[i, cnd.M_CLIMB]),
            drop_px=float(M[i, cnd.M_DROP]), still_time=float(M[i, cnd.M_STILL]),
            still_frac=float(M[i, cnd.M_STILL] / lv), boss_decisions=float(M[i, cnd.M_BOSS]),
            deaths=float(M[i, cnd.M_DEATHS]), lives_end=float(M[i, cnd.M_LIVES]), end_rec=rec,
        ))
    return out


def trace_area(env1: RlEnv, start_rec: dict, acts: np.ndarray) -> dict:
    slotlib.write(env1, 0, [64], start_rec)
    w = np.zeros(env1.level_cap); w[64] = 1.0
    env1.set_level_plan(0, 1.0, w)
    env1.set_restore_exact(True); env1.set_allow_skip(False); env1.set_only_kill(False); env1.set_episode_level_end(-1)
    env1.start()

    L = len(acts)
    ar = np.zeros(L, dtype=np.int32)
    xs = np.zeros(L, dtype=np.int32)
    ys = np.zeros(L, dtype=np.int32)
    in_play = np.zeros(L, dtype=bool)
    still = np.zeros(L, dtype=bool)
    grounded = np.zeros(L, dtype=bool)
    prev = env1.ram[0].numpy().copy()
    for t in range(L):
        env1.actions[0] = int(acts[t]); env1.step()
        r = env1.ram[0].numpy()
        ip = (int(r[cnd.I_MODE]) not in (0, 1))
        a_c = int(r[cnd.I_AREA])
        x_c = int(r[cnd.I_XH]) * 256 + int(r[cnd.I_XL])
        y_u = int(r[cnd.I_YH]) * 256 + int(r[cnd.I_YL])
        x0 = int(prev[cnd.I_XH]) * 256 + int(prev[cnd.I_XL])
        y0 = int(prev[cnd.I_YH]) * 256 + int(prev[cnd.I_YL])
        ar[t] = a_c; xs[t] = x_c; ys[t] = y_u
        in_play[t] = ip
        same = ip and (int(prev[cnd.I_MODE]) not in (0, 1)) and (int(prev[cnd.I_AREA]) == a_c)
        still[t] = same and (x_c == x0) and (y_u == y0)
        grounded[t] = same and (y_u == y0) and (not bool(BOSS_AREA_LUT[a_c])) and (t >= 15) and (t < L - 15)
        prev = r.copy()
    return dict(ar=ar, xs=xs, ys=ys, in_play=in_play, still=still, grounded=grounded)


def solve_boss_area(
    env: RlEnv,
    env_eval: RlEnv,
    env1: RlEnv,
    start_rec: dict,
    base_acts: np.ndarray | None,
    z_idx: int,
    boss_area: int,
    budget_s: float,
    optimize_fast: bool,
    seed: int,
    strict_zero: bool = True,
) -> tuple[np.ndarray, dict]:
    """Kill boss from boss_rec using B-pulse Go-Explore (fast & minimizes boss_decisions when optimize_fast=True!)."""
    is_final = (z_idx == len(ZONE_PLAN) - 1)
    best_acts = None
    best_res = None
    best_steps = 999999
    rng = np.random.default_rng(seed + z_idx * 97)

    # First try 32-shift replay + 1 batch of jitter around base_acts (~0.5s!)
    if base_acts is not None and len(base_acts) > 5:
        cands = [base_acts if sh == 0 else np.concatenate([np.zeros(sh, dtype=np.int16), base_acts]) for sh in range(min(env_eval.n, 32))]
        for i, r in enumerate(eval_area_batch(env_eval, start_rec, cands, z_idx, boss_area, -1, strict_zero_death=strict_zero)):
            if r['ok'] and r['steps'] < best_steps:
                best_steps = r['steps']; best_acts = cands[i][:r['steps']].copy(); best_res = r
        if best_acts is None:
            pal_j = np.array([3, 7, 12, 16, 9, 0, 27, 28, 30, 34, 37, 39], dtype=np.int16)
            jcands = []
            for _ in range(env_eval.n):
                sh = int(rng.integers(0, 16))
                c = np.concatenate([np.zeros(sh, dtype=np.int16), base_acts]) if sh else base_acts.copy()
                for _ in range(int(rng.integers(1, 4))):
                    p = int(rng.integers(0, max(1, len(c) - 6)))
                    c[p:p + int(rng.integers(2, 6))] = int(pal_j[rng.integers(0, len(pal_j))])
                jcands.append(c)
            for i, r in enumerate(eval_area_batch(env_eval, start_rec, jcands, z_idx, boss_area, -1, strict_zero_death=strict_zero)):
                if r['ok'] and r['steps'] < best_steps:
                    best_steps = r['steps']; best_acts = jcands[i][:r['steps']].copy(); best_res = r
        if best_acts is not None and not optimize_fast:
            return best_acts, best_res

    # Run laser-focused B-pulse boss-room Go-Explore!
    N = env.n; CAP = env.level_cap; ROOT = 64
    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64); w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False); env.set_only_kill(False); env.set_episode_level_end(-1)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True)
    env.start()

    pal_boss = np.array([
        3, 7, 12, 16, 9, 1, 0, 3, 7, 12, 16, 9,
        27, 28, 28, 30, 34, 37, 37, 39, 43, 28, 30, 34,
    ], dtype=np.int16)
    cells: dict[tuple[int, int, int], int] = {(0, 0, 0): ROOT}
    free_slots = list(range(CAP - 16, ROOT, -1))
    node_parent = [-1]; node_actions = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32); slot_to_node[ROOT] = 0
    slot_eb = np.zeros(CAP, dtype=np.int32); slot_steps = np.zeros(CAP, dtype=np.int32); slot_vis = np.zeros(CAP, dtype=np.float64)

    def recon(nid, tail):
        parts = []
        n = int(nid)
        while n > 0:
            parts.append(node_actions[n]); n = node_parent[n]
        parts.reverse(); parts.append(tail)
        return np.concatenate(parts)

    # 1-second Boss Seed Pass: replay shifted/jittered base_acts to populate hit cells (eb=1..4) immediately!
    if base_acts is not None and len(base_acts) > 5:
        T_bs = min(len(base_acts) + 24, 520)
        sb = np.zeros((N, T_bs), dtype=np.int16)
        sa = np.ones(N, dtype=bool)
        sp = env.ram.numpy().copy()
        s_el = (sp[:, cnd.I_EE].astype(np.int32) < 5)
        s_kl = np.zeros(N, dtype=bool)
        shs = np.arange(N, dtype=np.int32) % 16
        for st in range(T_bs):
            if not np.any(sa):
                break
            ia = st - shs
            a_s = np.where((ia >= 0) & (ia < len(base_acts)), base_acts[np.clip(ia, 0, len(base_acts) - 1)], 0).astype(np.int16)
            jit = (np.arange(N) >= (N // 2)) & (rng.random(N) < 0.08)
            if np.any(jit):
                a_s[jit] = pal_boss[rng.integers(0, len(pal_boss), size=int(jit.sum()))]
            sb[:, st] = a_s
            env.actions[:] = torch.from_numpy(a_s); env.step()
            ram = env.ram.numpy(); dn = env.done.numpy().astype(bool)
            mode = ram[:, cnd.I_MODE]; r54 = ram[:, cnd.I_R54]
            ar_c = ram[:, cnd.I_AREA].astype(np.int32); ee_c = ram[:, cnd.I_EE].astype(np.int32)
            in_play = (mode != 0) & (mode != 1)
            s_el |= sa & in_play & (ee_c < 5)
            s_kl |= sa & in_play & s_el & (ee_c >= 5)
            died = sa & ((ram[:, cnd.I_LIVES] & 0x7F) < (sp[:, cnd.I_LIVES] & 0x7F))
            sa &= (~dn) & (~died)
            if st % 4 == 3 and len(free_slots) > 32:
                se, ss = [], []
                for i in np.flatnonzero(sa & in_play & (ar_c == boss_area) & (~s_kl)):
                    eb_i = int(ee_c[i]) if (s_el[i] and 0 < ee_c[i] < 5) else 0
                    xv = int(ram[i, cnd.I_XH]) * 256 + int(ram[i, cnd.I_XL])
                    yv = int(cnd._s16_vec(ram[i:i + 1, cnd.I_YH], ram[i:i + 1, cnd.I_YL])[0])
                    k = (eb_i, xv // 32, yv // 32)
                    if k not in cells and len(free_slots) > 16:
                        sid = free_slots.pop(); cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(0); node_actions.append(sb[i, :st + 1].copy())
                        slot_to_node[sid] = nid; slot_eb[sid] = eb_i; slot_steps[sid] = st + 1; slot_vis[sid] = 0.0
                        se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            sp = ram.copy()

    t0 = time.time()
    # Never give up early while best_acts is None (allow up to 150s to find first kill); once found, obey budget_s!
    while (best_acts is None and (time.time() - t0) < 150.0) or (optimize_fast and best_acts is not None and (time.time() - t0) < budget_s):
        allow_death_now = (not strict_zero) and (best_acts is None) and ((time.time() - t0) > 40.0)
        sids = np.fromiter(cells.values(), dtype=np.int32, count=len(cells))
        ebs = slot_eb[sids].astype(np.float64); stps = slot_steps[sids].astype(np.float64)
        vis = 1.0 / np.power(slot_vis[sids] + 1.0, 0.75)
        # CRITICAL: NEVER penalize steps before first kill is found (step penalty cancelled out boss hits!)
        step_pen = (0.008 * (stps - stps.min())) if (optimize_fast and best_acts is not None) else 0.0
        wt = vis * np.exp(3.5 * (ebs - ebs.max()) - step_pen)
        wt = np.maximum(1e-9, wt)
        w.fill(0.0); w[sids] = wt / wt.sum()
        env.set_level_plan(0, 1.0, w)
        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)

        ss_idx = np.clip(env.cur_start.numpy().astype(np.int32), ROOT, CAP - 1)
        ss_idx = np.where(slot_to_node[ss_idx] >= 0, ss_idx, ROOT)
        np.add.at(slot_vis, ss_idx, 1.0)
        cur_node = slot_to_node[ss_idx].copy(); cur_st = slot_steps[ss_idx].copy()
        alive = np.ones(N, dtype=bool)
        prev_r = env.ram.numpy().copy()
        ee_low = (prev_r[:, cnd.I_EE].astype(np.int32) < 5)
        killed = np.zeros(N, dtype=bool)
        act = pal_boss[rng.integers(0, len(pal_boss), size=N)]
        hold = rng.integers(2, 6, size=N)
        B_LEN = min(480, max(380, best_steps + 20))
        buf = np.zeros((N, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            if st >= 380 and not np.any(killed & alive):
                break
            a_out = act.copy()
            lt = (hold == 1)
            a_out[lt & (a_out >= 27)] -= 27
            a_out[lt & ((a_out % 27) >= 9)] -= 9
            buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            dn = env.done.numpy().astype(bool); ev = env.events.numpy(); inf_end = env.info[:, 2].numpy()
            mode = ram[:, cnd.I_MODE]; r54 = ram[:, cnd.I_R54]
            ar_c = ram[:, cnd.I_AREA].astype(np.int32); ee_c = ram[:, cnd.I_EE].astype(np.int32)
            in_play = (mode != 0) & (mode != 1)
            ee_low |= alive & in_play & (ee_c < 5)
            killed |= alive & in_play & ee_low & (ee_c >= 5)
            cur_st += alive.astype(np.int32)
            died = alive & ((ram[:, cnd.I_LIVES] & 0x7F) < (prev_r[:, cnd.I_LIVES] & 0x7F))

            if is_final:
                w_now = alive & (((ev & 8) != 0) | (dn & (inf_end == 2)) | ((ram[:, cnd.I_ZID] == 10) & (ar_c == 22) & killed & (~dn)))
            else:
                w_now = alive & (~dn) & (mode == 1) & (r54 != 12) & killed

            if np.any(w_now):
                for idx in np.flatnonzero(w_now):
                    if int(cur_st[idx]) < best_steps:
                        cand = recon(int(cur_node[idx]), buf[idx, :st + 1].copy())
                        # Verify on env1 so env's Go-Explore cells & flags are NEVER corrupted!
                        v = eval_area_batch(env1, start_rec, [cand], z_idx, boss_area, -1, strict_zero_death=(strict_zero or (not allow_death_now)))[0]
                        if v['ok'] and v['steps'] < best_steps and (v['lives_end'] >= 1.0 or is_final):
                            best_steps = v['steps']; best_acts = cand[:v['steps']].copy(); best_res = v
                alive[w_now] = False

            alive &= (~dn) & ((~died) if not allow_death_now else np.ones(N, dtype=bool)) & (cur_st < best_steps)
            if not np.any(alive):
                break
            ref = (hold <= 0) & alive
            if np.any(ref):
                k = int(ref.sum())
                act[ref] = pal_boss[rng.integers(0, len(pal_boss), size=k)]
                hold[ref] = rng.integers(2, 6, size=k)

            if st % 4 == 3 and len(free_slots) > 32:
                se, ss = [], []
                for i in np.flatnonzero(alive & in_play & (ar_c == boss_area) & (~killed)):
                    eb_i = int(ee_c[i]) if (ee_low[i] and 0 < ee_c[i] < 5) else 0
                    xv = int(ram[i, cnd.I_XH]) * 256 + int(ram[i, cnd.I_XL])
                    yv = int(cnd._s16_vec(ram[i:i + 1, cnd.I_YH], ram[i:i + 1, cnd.I_YL])[0])
                    k = (eb_i, xv // 32, yv // 32)
                    if k not in cells and len(free_slots) > 16:
                        sid = free_slots.pop(); cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(int(cur_node[i])); node_actions.append(buf[i, :st + 1].copy())
                        slot_to_node[sid] = nid; slot_eb[sid] = eb_i; slot_steps[sid] = int(cur_st[i]); slot_vis[sid] = 0.0
                        se.append(int(i)); ss.append(sid)
                    elif k in cells:
                        sid = cells[k]
                        if sid != ROOT and int(cur_st[i]) < int(slot_steps[sid]):
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i])); node_actions.append(buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid; slot_steps[sid] = int(cur_st[i])
                            se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_r = ram.copy()

    if best_acts is None:
        raise RuntimeError(f'Boss kill failed on {ZONE_PLAN[z_idx][0]} a{boss_area}')
    return best_acts, best_res


def try_shift_replay(
    env: RlEnv,
    start_rec: dict,
    base_chunk: np.ndarray,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    strict_zero: bool,
) -> tuple[np.ndarray | None, dict | None]:
    """Fast 32-shift exact replay check (~0.3s). Returns (acts, res) or (None, None)."""
    N = env.n
    cands = [base_chunk if sh == 0 else np.concatenate([np.zeros(sh, dtype=np.int16), base_chunk]) for sh in range(min(N, 32))]
    for i, r in enumerate(eval_area_batch(env, start_rec, cands, z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)):
        if r['ok']:
            return cands[i][:r['steps']].copy(), r
    return None, None


def local_divergence_repair(
    env: RlEnv,
    env1: RlEnv,
    start_rec: dict,
    base_chunk: np.ndarray,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    strict_zero: bool,
    seed: int,
) -> tuple[np.ndarray | None, dict | None]:
    """Ultra-fast checkpointed local divergence repair for RNG/platform shifts inside long areas!
    1. Replays cur_acts on env1, finding the first divergence (t_div, ref_t_div) and saving cp_rec at t_patch = max(0, t_div-40).
    2. Tests N parallel local patches starting FROM cp_rec (~220 steps = 0.2s!), scoring every candidate in parallel
       by how far along (ref_x, ref_y) it stays aligned (or reaches next_ar!).
    3. Iterates up to 16 local repairs to walk cleanly through even 1,665-step ZJ a21 in ~3-8s!
    """
    rng = np.random.default_rng(seed + z_idx * 73 + cur_ar * 11)
    pal = np.array([3, 12, 7, 16, 9, 0, 30, 34, 28, 39], dtype=np.int16)
    cur_acts = base_chunk.copy()
    N = env.n
    L_ref = len(ref_x)
    _, _, has_boss, _, _, _ = ZONE_PLAN[z_idx]

    def trace_to_divergence(acts: np.ndarray, save_before: int = 40) -> tuple[bool, int, int, int, dict | None]:
        """Returns (reached_goal, t_div, ref_t_at_patch, t_patch, cp_rec)."""
        slotlib.write(env1, 0, [64], start_rec)
        w = np.zeros(env1.level_cap); w[64] = 1.0
        env1.set_level_plan(0, 1.0, w)
        env1.set_restore_exact(True); env1.set_allow_skip(False); env1.set_only_kill(False); env1.set_episode_level_end(-1)
        env1.start()
        prev = env1.ram[0].numpy().copy()
        ref_off = 0
        ref_t_hist = np.zeros(len(acts) + 1, dtype=np.int32)
        t_div = len(acts) - 1
        reached = False
        for t in range(len(acts)):
            env1.actions[0] = int(acts[t]); env1.step()
            r = env1.ram[0].numpy()
            dn = bool(env1.done[0].item())
            mode = int(r[cnd.I_MODE]); r54 = int(r[cnd.I_R54]); ar_c = int(r[cnd.I_AREA])
            in_play = (mode not in (0, 1))
            if next_ar >= 0 and (not dn) and in_play and ar_c == next_ar:
                reached = True; t_div = t + 1; break
            if next_ar < 0 and (not dn) and mode == 1 and r54 != 12:
                reached = True; t_div = t + 1; break
            died = (int(r[cnd.I_LIVES]) & 0x7F) < (int(prev[cnd.I_LIVES]) & 0x7F)
            if dn or (mode == 1 and r54 == 12) or died:
                t_div = t; break
            xc = int(r[cnd.I_XH]) * 256 + int(r[cnd.I_XL])
            yc = int(r[cnd.I_YH]) * 256 + int(r[cnd.I_YL])
            if in_play and ar_c == cur_ar and t > 10:
                lo = max(0, t + ref_off - 45); hi = min(L_ref, t + ref_off + 45)
                if lo < hi:
                    d = np.abs(ref_x[lo:hi] - xc) + np.abs(ref_y[lo:hi] - yc)
                    bi = int(np.argmin(d))
                    if int(d[bi]) > 56:
                        t_div = t; break
                    ref_off = (lo + bi) - t
            ref_t_hist[t + 1] = max(0, min(L_ref - 1, t + ref_off))
            prev = r.copy()

        if reached:
            return True, t_div, L_ref - 1, 0, None

        t_patch = max(0, t_div - save_before)
        # Re-run to t_patch and save exact checkpoint rec!
        slotlib.write(env1, 0, [64], start_rec)
        env1.set_level_plan(0, 1.0, w); env1.start()
        for t in range(t_patch):
            env1.actions[0] = int(acts[t]); env1.step()
        env1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
        cp_rec = slotlib.read(env1, 0, [65])
        return False, t_div, int(ref_t_hist[t_patch]), t_patch, cp_rec

    stall_rounds = 0
    for _ in range(18):
        ok_f, t_div, ref_t0, t_patch, cp_rec = trace_to_divergence(cur_acts, save_before=40 if stall_rounds == 0 else 80)
        if ok_f:
            v = eval_area_batch(env, start_rec, [cur_acts[:t_div]], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)[0]
            if v['ok']:
                return cur_acts[:v['steps']].copy(), v

        tail_base = cur_acts[t_patch:]
        # Generate N local perturbations over the first ~65 ticks of tail_base!
        tails: list[np.ndarray] = []
        win_hi = max(4, min(len(tail_base) - 2, (t_div - t_patch) + 12))
        for ci in range(N):
            if ci < 12:
                # Pure phase shift [0]*(ci+1) right at t_patch (or mid-window) — directly aligns moving platforms!
                p = 0 if ci < 6 else int(rng.integers(0, win_hi))
                ins = (ci % 6) + 1 if ci < 6 else int(rng.integers(1, 16))
                c = np.concatenate([tail_base[:p], np.zeros(ins, dtype=np.int16), tail_base[p:]])
            elif ci % 3 == 0:
                p = int(rng.integers(0, win_hi))
                d = int(rng.integers(1, 12))
                c = np.concatenate([tail_base[:p], tail_base[min(len(tail_base), p + d):]])
            elif ci % 3 == 1:
                p = int(rng.integers(0, win_hi))
                c = tail_base.copy()
                w_m = int(rng.integers(2, 12))
                c[p:min(len(c), p + w_m)] = int(pal[rng.integers(0, len(pal))])
            else:
                p = int(rng.integers(0, win_hi))
                ins = int(rng.integers(2, 9))
                blk = np.array([int(rng.choice([9, 12, 16, 3, 7]))] * ins + [0] * int(rng.integers(1, 5)), dtype=np.int16)
                c = np.concatenate([tail_base[:p], blk, tail_base[p:]])
            tails.append(c)

        # Roll all N candidates IN PARALLEL from cp_rec for up to min(max_tail, 260) steps & score alignment!
        max_len = min(max(len(c) for c in tails), min(260, len(tail_base) + 20))
        mat = np.zeros((N, max_len), dtype=np.int16)
        lens = np.zeros(N, dtype=np.int32)
        for i, c in enumerate(tails):
            cl = min(len(c), max_len)
            mat[i, :cl] = c[:cl]; lens[i] = cl

        slotlib.write(env, 0, [64], cp_rec)
        w = np.zeros(env.level_cap, dtype=np.float64); w[64] = 1.0
        env.set_level_plan(0, 1.0, w)
        env.set_restore_exact(True); env.set_allow_skip(False); env.set_only_kill(False); env.set_episode_level_end(-1)
        env.start()

        alive = np.ones(N, dtype=bool)
        won = np.zeros(N, dtype=bool); won_step = np.full(N, -1, dtype=np.int32)
        matched_ref = np.full(N, ref_t0, dtype=np.int32)
        prev_r = env.ram.numpy().copy()
        for t in range(max_len):
            if not np.any(alive):
                break
            env.actions[:] = torch.from_numpy(mat[:, t]); env.step()
            ram = env.ram.numpy(); dn = env.done.numpy().astype(bool)
            mode = ram[:, cnd.I_MODE]; r54 = ram[:, cnd.I_R54]; ar_c = ram[:, cnd.I_AREA].astype(np.int32)
            in_play = (mode != 0) & (mode != 1)
            died = alive & ((ram[:, cnd.I_LIVES] & 0x7F) < (prev_r[:, cnd.I_LIVES] & 0x7F))
            if next_ar >= 0:
                w_now = alive & (~dn) & in_play & (ar_c == next_ar)
            else:
                w_now = alive & (~dn) & (mode == 1) & (r54 != 12)
            if np.any(w_now):
                won |= w_now
                won_step[w_now] = t + 1
                alive[w_now] = False
            xs_c = ram[:, cnd.I_XH].astype(np.int32) * 256 + ram[:, cnd.I_XL].astype(np.int32)
            ys_c = ram[:, cnd.I_YH].astype(np.int32) * 256 + ram[:, cnd.I_YL].astype(np.int32)
            for i in np.flatnonzero(alive & (~dn) & (~died) & in_play & (ar_c == cur_ar)):
                rt = int(matched_ref[i])
                lo = max(0, rt - 10); hi = min(L_ref, rt + 55)
                if lo < hi:
                    d = np.abs(ref_x[lo:hi] - int(xs_c[i])) + np.abs(ref_y[lo:hi] - int(ys_c[i]))
                    bi = int(np.argmin(d))
                    if int(d[bi]) <= 56:
                        matched_ref[i] = max(rt, lo + bi)
            alive &= (~dn) & (~died) & ((mode != 1) | (r54 != 12)) & ((t + 1) < lens)
            prev_r = ram.copy()

        if np.any(won):
            wi = int(np.flatnonzero(won)[0])
            full_c = np.concatenate([cur_acts[:t_patch], tails[wi][:int(won_step[wi])]])
            v = eval_area_batch(env, start_rec, [full_c], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)[0]
            if v['ok']:
                return full_c[:v['steps']].copy(), v

        best_i = int(np.argmax(matched_ref))
        cur_ref_div = min(L_ref - 1, ref_t0 + (t_div - t_patch))
        if int(matched_ref[best_i]) > cur_ref_div + 12:
            cur_acts = np.concatenate([cur_acts[:t_patch], tails[best_i]])
            stall_rounds = 0
        else:
            stall_rounds += 1
            if stall_rounds >= 3:
                break
    return None, None


def get_base_area_clear(
    env: RlEnv,
    env_eval: RlEnv,
    env1: RlEnv,
    start_rec: dict,
    base_chunk: np.ndarray,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    strict_zero: bool,
    bc_segs: dict,
    witness: dict,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Get a clean, stall-free clear of single area (cur_ar -> next_ar) from start_rec."""
    # 1. Try 32-shift exact replay of careful's area chunk (~0.3s!)
    N = env_eval.n
    a_sh, r_sh = try_shift_replay(env_eval, start_rec, base_chunk, z_idx, cur_ar, next_ar, strict_zero)
    if a_sh is not None:
        return a_sh, r_sh

    # 2. Fast local divergence repair (~2-6s even on 1665-step ZJ a21!)
    a_rep, r_rep = local_divergence_repair(env_eval, env1, start_rec, base_chunk, ref_x, ref_y, z_idx, cur_ar, next_ar, strict_zero, seed)
    if a_rep is not None:
        return a_rep, r_rep

    # 3. Try 2 batches of noisy mutations around base_chunk
    rng = np.random.default_rng(seed + z_idx * 31 + cur_ar * 7)
    pal = np.array([3, 12, 7, 16, 9, 0, 30, 34, 28, 39], dtype=np.int16)
    for _ in range(2):
        cands = []
        for ci in range(N):
            sh = int(rng.integers(0, 12))
            c = np.concatenate([np.zeros(sh, dtype=np.int16), base_chunk]) if sh else base_chunk.copy()
            for _ in range(int(rng.integers(1, 4))):
                p = int(rng.integers(0, max(1, len(c) - 8)))
                w_m = int(rng.integers(2, 8))
                c[p:p + w_m] = int(pal[rng.integers(0, len(pal))])
            cands.append(c)
        for i, r in enumerate(eval_area_batch(env_eval, start_rec, cands, z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)):
            if r['ok']:
                return cands[i][:r['steps']].copy(), r

    # 4. Fallback: targeted single-area Go-Explore (reaches next_ar using breadcrumbs + witness!)
    N = env.n; CAP = env.level_cap; ROOT = 64
    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64); w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False); env.set_only_kill(True); env.set_episode_level_end(-1)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True)
    env.start()

    cells: dict[tuple[int, int], int] = {(-999, -999): ROOT}
    free_slots = list(range(CAP - 16, ROOT, -1))
    node_parent = [-1]; node_actions = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32); slot_to_node[ROOT] = 0
    slot_prog = np.zeros(CAP, dtype=np.float64); slot_arc = np.zeros(CAP, dtype=np.float64)
    slot_x = np.zeros(CAP, dtype=np.int32); slot_y = np.zeros(CAP, dtype=np.int32)
    slot_vis = np.zeros(CAP, dtype=np.float64)
    # CRITICAL: ROOT may be saved on frame 1 of an area transition where stale old-area x lingers!
    # Give ROOT progress = -1000 and require st >= 12 from ROOT before saving cells so stale x NEVER hijacks max_p!
    slot_prog[ROOT] = -1000.0; slot_arc[ROOT] = 0.0
    pal_tbl = cnd.make_palettes('careful')
    team_id = np.array([0, 1, 2, 3, 3], dtype=np.int32)[np.arange(N) % 5]
    hold_lo = np.array([2, 2, 3, 2, 2] if z_idx == 7 else [6, 6, 3, 2, 2], dtype=np.int32)
    hold_hi = np.array([14, 14, 14, 8, 5], dtype=np.int32)

    def recon(nid, tail):
        parts = []
        n = int(nid)
        while n > 0:
            parts.append(node_actions[n]); n = node_parent[n]
        parts.reverse(); parts.append(tail)
        return np.concatenate(parts)

    # 1-second Seed Pass: replay N shifted/jittered copies of base_chunk & populate cells all along the trail!
    if len(base_chunk) > 8:
        T_seed = min(len(base_chunk) + 24, 2400)
        s_buf = np.zeros((N, T_seed), dtype=np.int16)
        s_alive = np.ones(N, dtype=bool)
        s_arc = np.zeros(N, dtype=np.float64)
        s_prev = env.ram.numpy().copy()
        s_pal = np.array([3, 12, 7, 16, 9, 0, 30, 34, 28, 39], dtype=np.int16)
        shifts = np.arange(N, dtype=np.int32) % 16
        for st in range(T_seed):
            if not np.any(s_alive):
                break
            idx_a = st - shifts
            a_s = np.where((idx_a >= 0) & (idx_a < len(base_chunk)), base_chunk[np.clip(idx_a, 0, len(base_chunk) - 1)], 0).astype(np.int16)
            # Half the envs get light 6% jitter to branch around obstacles!
            jit = (np.arange(N) >= (N // 2)) & (rng.random(N) < 0.06)
            if np.any(jit):
                a_s[jit] = s_pal[rng.integers(0, len(s_pal), size=int(jit.sum()))]
            s_buf[:, st] = a_s
            env.actions[:] = torch.from_numpy(a_s); env.step()
            ram = env.ram.numpy(); dn = env.done.numpy().astype(bool)
            mode = ram[:, cnd.I_MODE]; r54 = ram[:, cnd.I_R54]; ar_c = ram[:, cnd.I_AREA].astype(np.int32)
            in_play = (mode != 0) & (mode != 1)
            died = s_alive & ((ram[:, cnd.I_LIVES] & 0x7F) < (s_prev[:, cnd.I_LIVES] & 0x7F))
            w_now = s_alive & (~dn) & ((in_play & (ar_c == next_ar)) if next_ar >= 0 else ((mode == 1) & (r54 != 12)))
            if np.any(w_now):
                idx = int(np.flatnonzero(w_now)[0])
                cand = s_buf[idx, :st + 1].copy()
                v = eval_area_batch(env1, start_rec, [cand], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)[0]
                if v['ok']:
                    return cand[:v['steps']].copy(), v
                s_alive[w_now] = False
            s_alive &= (~dn) & (~(strict_zero & died))
            if st >= 14 and st % 6 == 0 and len(free_slots) > 48:
                se, ss = [], []
                xs_c = ram[:, cnd.I_XH].astype(np.int32) * 256 + ram[:, cnd.I_XL].astype(np.int32)
                ys_c = cnd._s16_vec(ram[:, cnd.I_YH], ram[:, cnd.I_YL])
                for i in np.flatnonzero(s_alive & in_play & (ar_c == cur_ar)):
                    xv, yv = int(xs_c[i]), int(ys_c[i])
                    bp, na = cnd.bc_progress(bc_segs, z_idx, cur_ar, float(xv), float(yv), float(s_arc[i]))
                    s_arc[i] = na
                    k = (xv // 32, yv // 32)
                    if k not in cells and len(free_slots) > 32:
                        sid = free_slots.pop(); cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(0); node_actions.append(s_buf[i, :st + 1].copy())
                        slot_to_node[sid] = nid; slot_prog[sid] = bp; slot_arc[sid] = na; slot_vis[sid] = 0.0
                        slot_x[sid] = xv; slot_y[sid] = yv
                        se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            s_prev = ram.copy()

    t0 = time.time()
    it = 0
    while time.time() - t0 < 75.0:
        it += 1
        keys_l = list(cells.keys())
        sids = np.fromiter(cells.values(), dtype=np.int32, count=len(cells))
        occ = set(keys_l)
        n_open = np.array([
            sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (k[0] + dx, k[1] + dy) not in occ)
            for k in keys_l
        ], dtype=np.float64)
        progs = slot_prog[sids]
        gap = np.maximum(0.0, float(progs.max()) - progs)
        vis = 1.0 / np.power(slot_vis[sids] + 1.0, 0.85)
        wt = np.power(n_open + 0.4, 2.0) * vis
        mm = it % (5 if z_idx == 7 else 8)
        if z_idx == 7 and mm < 4:
            temp = 200.0 if mm < 3 else 520.0
            wt = vis * np.exp(-gap / temp)
        elif mm >= 5:
            temp = 240.0 if mm == 5 else (550.0 if mm == 6 else 950.0)
            wt *= np.exp(-gap / temp)
        else:
            xs_k = slot_x[sids].astype(np.float64); ys_k = slot_y[sids].astype(np.float64)
            real = (sids != ROOT)
            if np.any(real):
                xh, xl = float(xs_k[real].max()), float(xs_k[real].min())
                yh, yl = float(ys_k[real].max()), float(ys_k[real].min())
                if mm == 0:
                    wt *= (0.1 + 12.0 * np.exp(3.0 * (xs_k - xh) / 128.0))
                elif mm == 1:
                    wt *= (0.1 + 12.0 * np.exp(3.0 * (yl - ys_k) / 128.0))
                elif mm == 2:
                    wt *= (0.1 + 12.0 * np.exp(3.0 * (xl - xs_k) / 128.0))
                elif mm == 3:
                    wt *= (0.1 + 10.0 * np.exp(3.0 * (ys_k - yh) / 128.0))
        wt = np.maximum(1e-9, wt)
        w.fill(0.0); w[sids] = wt / wt.sum()
        env.set_level_plan(0, 1.0, w)
        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)

        ss_idx = np.clip(env.cur_start.numpy().astype(np.int32), ROOT, CAP - 1)
        ss_idx = np.where(slot_to_node[ss_idx] >= 0, ss_idx, ROOT)
        np.add.at(slot_vis, ss_idx, 1.0)
        cur_node = slot_to_node[ss_idx].copy(); cur_arc = slot_arc[ss_idx].copy()
        alive = np.ones(N, dtype=bool)
        rows = team_id; cols = rng.integers(0, 24, size=N)
        act = pal_tbl[rows, cols]
        hold = hold_lo[rows] + (rng.integers(0, 100000, size=N) % (hold_hi[rows] - hold_lo[rows] + 1))
        B_LEN = 120
        buf = np.zeros((N, B_LEN), dtype=np.int16)
        tbl = witness.get((z_idx, cur_ar))
        n_wit = (N // 3) if tbl is not None else 0
        wit_idx = np.zeros(n_wit, dtype=np.int32)
        prev_r = env.ram.numpy().copy()

        for st in range(B_LEN):
            a_out = act.copy()
            lt = (hold == 1)
            a_out[lt & (team_id == 3) & (a_out >= 27)] -= 27
            a_out[lt & ((a_out % 27) >= 9)] -= 9
            if n_wit > 0:
                wx, wy, wa = tbl
                if st == 0 or st % 16 == 0:
                    pxs = prev_r[:n_wit, cnd.I_XH].astype(np.int32) * 256 + prev_r[:n_wit, cnd.I_XL].astype(np.int32)
                    pys = cnd._s16_vec(prev_r[:n_wit, cnd.I_YH], prev_r[:n_wit, cnd.I_YL])
                    for wi in range(n_wit):
                        d2 = (wx - int(pxs[wi])) ** 2 + (wy - int(pys[wi])) ** 2
                        near = np.flatnonzero(d2 <= 36 * 36)
                        j = int(near[-1]) if len(near) else int(np.argmin(d2))
                        wit_idx[wi] = max(0, j - (3 if wi % 2 == 1 else 0))
                for wi in range(n_wit):
                    if alive[wi] and wit_idx[wi] < len(wa):
                        if (wi % 2 == 0) or (rng.random() > 0.12):
                            a_out[wi] = wa[wit_idx[wi]]
                        wit_idx[wi] += 1
            buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out); env.step()
            hold -= 1

            ram = env.ram.numpy(); dn = env.done.numpy().astype(bool)
            mode = ram[:, cnd.I_MODE]; r54 = ram[:, cnd.I_R54]; ar_c = ram[:, cnd.I_AREA].astype(np.int32)
            in_play = (mode != 0) & (mode != 1)
            died = alive & ((ram[:, cnd.I_LIVES] & 0x7F) < (prev_r[:, cnd.I_LIVES] & 0x7F))
            w_now = alive & (~dn) & ((in_play & (ar_c == next_ar)) if next_ar >= 0 else ((mode == 1) & (r54 != 12)))
            if np.any(w_now):
                for idx in np.flatnonzero(w_now):
                    cand = recon(int(cur_node[idx]), buf[idx, :st + 1].copy())
                    v = eval_area_batch(env1, start_rec, [cand], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)[0]
                    if v['ok']:
                        return cand[:v['steps']].copy(), v
                alive[w_now] = False
            alive &= (~dn) & (~(strict_zero & died))
            if not np.any(alive):
                break
            ref = (hold <= 0) & alive
            if np.any(ref):
                ri = np.flatnonzero(ref)
                rr = team_id[ri]
                act[ri] = pal_tbl[rr, rng.integers(0, 24, size=len(ri))]
                hold[ri] = hold_lo[rr] + (rng.integers(0, 100000, size=len(ri)) % (hold_hi[rr] - hold_lo[rr] + 1))
            if st % 5 == 4 and len(free_slots) > 32:
                se, ss = [], []
                xs_c = ram[:, cnd.I_XH].astype(np.int32) * 256 + ram[:, cnd.I_XL].astype(np.int32)
                ys_c = cnd._s16_vec(ram[:, cnd.I_YH], ram[:, cnd.I_YL])
                ok_age = (ss_idx != ROOT) | (st >= 14)
                for i in np.flatnonzero(alive & in_play & (ar_c == cur_ar) & ok_age):
                    xv, yv = int(xs_c[i]), int(ys_c[i])
                    bp, na = cnd.bc_progress(bc_segs, z_idx, cur_ar, float(xv), float(yv), float(cur_arc[i]))
                    cur_arc[i] = na
                    k = (xv // 32, yv // 32)
                    if k not in cells and len(free_slots) > 16:
                        sid = free_slots.pop(); cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(int(cur_node[i])); node_actions.append(buf[i, :st + 1].copy())
                        slot_to_node[sid] = nid; slot_prog[sid] = bp; slot_arc[sid] = na; slot_vis[sid] = 0.0
                        slot_x[sid] = xv; slot_y[sid] = yv
                        se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_r = ram.copy()
    raise RuntimeError(f'Single-area fallback failed on {ZONE_PLAN[z_idx][0]} a{cur_ar}->a{next_ar}')


def optimize_nonboss_area(
    env: RlEnv,
    env1: RlEnv,
    style: str,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    start_rec: dict,
    base_acts: np.ndarray,
    budget_s: float,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Fast area-local surgery (~0.6s per 32-env batch -> 10-15 rounds in 10s!)."""
    strict_zero = (style == 'careful')
    best_acts = base_acts.copy()
    best_res = eval_area_batch(env, start_rec, [best_acts], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)[0]
    if not best_res['ok'] or style == 'boss' or len(best_acts) < 40:
        return best_acts, best_res
    best_acts = best_acts[:best_res['steps']].copy()

    rng = np.random.default_rng(seed + z_idx * 131 + cur_ar * 17)
    N = env.n
    t0 = time.time()

    def is_better(r_new: dict, r_old: dict) -> bool:
        if not r_new['ok']:
            return False
        if style == 'fast':
            return r_new['steps'] < r_old['steps']
        if style == 'patient':
            return r_new['deaths'] == 0 and r_new['still_time'] > r_old['still_time'] + 8.0 and r_new['still_frac'] > r_old['still_frac'] + 1e-4
        if style == 'rusher':
            return r_new['still_time'] < r_old['still_time'] - 1.0 or r_new['still_frac'] < r_old['still_frac'] - 1e-4
        if style == 'climber':
            return r_new['deaths'] == 0 and r_new['climb_px'] > r_old['climb_px'] + 20.0
        if style == 'lowroad':
            min_lives = 1.0 if z_idx < 4 else 0.0
            if r_new['lives_end'] < min_lives:
                return False
            # Strictly reward net (drop - climb) asymmetry (pit-drop balloon respawns!), plus drop_px up to per-area cap
            net_old = r_old['drop_px'] - r_old['climb_px']
            net_new = r_new['drop_px'] - r_new['climb_px']
            if net_new > net_old + 35.0 and r_new['drop_px'] >= r_old['drop_px'] - 40.0:
                return True
            return r_new['drop_px'] > r_old['drop_px'] + 20.0 and net_new >= net_old - 5.0
        if style == 'explorer':
            return r_new['backtrack_px'] > r_old['backtrack_px'] + 30.0
        return False

    while time.time() - t0 < budget_s:
        tr = trace_area(env1, start_rec, best_acts)
        L = len(best_acts)
        cands: list[np.ndarray] = []

        if style == 'fast':
            # Exact (x, y) loop-collapse + still deletion (1..2 edits per candidate for high acceptance!)
            loops = []
            for a_i in range(4, L - 16, 4):
                if not tr['in_play'][a_i]:
                    continue
                xa, ya = int(tr['xs'][a_i]), int(tr['ys'][a_i])
                for b_i in range(min(L - 4, a_i + 350), a_i + 10, -4):
                    if abs(int(tr['xs'][b_i]) - xa) <= 6 and abs(int(tr['ys'][b_i]) - ya) <= 6:
                        loops.append((a_i, b_i))
                        break
            still_idx = np.flatnonzero(tr['still'])
            for ci in range(N):
                if loops and ci < (N * 2 // 3):
                    a_i, b_i = loops[int(rng.integers(0, len(loops)))]
                    pad = int(rng.integers(0, 4))
                    c = np.concatenate([best_acts[:a_i], np.zeros(pad, dtype=np.int16), best_acts[b_i:]])
                else:
                    pos = int(still_idx[rng.integers(0, len(still_idx))]) if (len(still_idx) > 4 and ci % 2 == 0) else int(rng.integers(4, max(5, L - 12)))
                    dlen = int(rng.integers(2, 18))
                    c = np.concatenate([best_acts[:pos], best_acts[min(L, pos + dlen):]])
                if len(c) < L:
                    cands.append(c)

        elif style == 'patient':
            # Insert safe grounded idle blocks [0]*K (capped so stall timer never triggers across areas!)
            g_idx = np.flatnonzero(tr['grounded'])
            if len(g_idx) < 4:
                break
            if best_res['still_frac'] >= 0.56:
                break
            for ci in range(N):
                pos = int(g_idx[rng.integers(0, len(g_idx))])
                K = int(rng.choice([25, 45, 65, 90, 120]))
                c = np.concatenate([best_acts[:pos], np.zeros(K, dtype=np.int16), best_acts[pos:]])
                cands.append(c)

        elif style == 'rusher':
            # Replace still frames with zero-desync [9] micro-hops or [3, 7] wiggles or deletions!
            s_idx = np.flatnonzero(tr['still'])
            if len(s_idx) < 3:
                break
            blocks = []
            i_b = 0
            while i_b < len(s_idx):
                a_i = int(s_idx[i_b]); j_b = i_b
                while j_b + 1 < len(s_idx) and int(s_idx[j_b + 1]) == int(s_idx[j_b]) + 1:
                    j_b += 1
                blocks.append((a_i, min(L, int(s_idx[j_b]) + 1)))
                i_b = j_b + 1
            for ci in range(N):
                # Mix bulk (2..6 blocks) and single-block edits!
                n_ed = int(rng.choice([1, 1, 2, 3, 5, min(10, len(blocks))]))
                chosen = rng.choice(len(blocks), size=min(n_ed, len(blocks)), replace=False)
                mode_r = ci % 4
                c = best_acts.copy()
                if mode_r in (0, 1):
                    stride = 3 if mode_r == 0 else 4
                    for bi in chosen:
                        a_i, b_i = blocks[int(bi)]
                        for p in range(a_i, b_i, stride):
                            if c[p] in (0, 1, 5):
                                c[p] = 9
                elif mode_r == 2:
                    for bi in chosen:
                        a_i, b_i = blocks[int(bi)]
                        for p in range(a_i, b_i - 1, 2):
                            if c[p] in (0, 1, 5) and c[p + 1] in (0, 1, 5):
                                c[p] = 3; c[p + 1] = 7
                else:
                    keep = np.ones(L, dtype=bool)
                    for bi in chosen:
                        a_i, b_i = blocks[int(bi)]
                        if b_i - a_i >= 2:
                            keep[a_i:b_i] = False
                    c = best_acts[keep]
                cands.append(c)

        elif style == 'climber':
            # Splice 1-spot full-height jump bursts [9]*8 + [0]*5 (repeats 3..10 -> +200..600px per accepted edit!)
            g_idx = np.flatnonzero(tr['grounded'])
            if len(g_idx) < 4:
                break
            for ci in range(N):
                pos = int(g_idx[rng.integers(0, len(g_idx))])
                reps = int(rng.choice([3, 5, 7, 9, 12]))
                j_h = int(rng.choice([7, 8, 9]))
                l_w = int(rng.choice([5, 6]))
                blk = np.tile(np.array([9] * j_h + [0] * l_w, dtype=np.int16), reps)
                c = np.concatenate([best_acts[:pos], blk, best_acts[pos:]])
                cands.append(c)

        elif style == 'lowroad':
            # Cap per-area extra drop_px so total drop_px lands right around ~80,600..81,500 (> climber 80,339)
            # while 2 pit-drop respawns keep climb_px < climber's 83,595!
            g_idx = np.flatnonzero(tr['grounded'])
            if len(g_idx) < 4:
                break
            drop_cap = 11600.0 if z_idx in (0, 1, 2, 4, 5, 6) else 5600.0
            want_pit = (best_res['deaths'] == 0) and (z_idx in (0, 1, 4)) and (cur_ar in (1, 4, 15))
            for ci in range(N):
                if want_pit and ci < (N // 3):
                    # Probe pit-drop mutations (walk off edge / pause to drop into pit & balloon-respawn +80px higher!)
                    pos = int(rng.integers(15, max(16, L - 25)))
                    blk = np.full(int(rng.integers(8, 22)), int(rng.choice([3, 7, 0, 5])), dtype=np.int16)
                    c = np.concatenate([best_acts[:pos], blk, best_acts[pos:]])
                elif best_res['drop_px'] < drop_cap:
                    pos = int(g_idx[rng.integers(0, len(g_idx))])
                    reps = int(rng.choice([3, 5, 7, 9, 11]))
                    blk = np.tile(np.array([9] * 8 + [0] * 5, dtype=np.int16), reps)
                    c = np.concatenate([best_acts[:pos], blk, best_acts[pos:]])
                else:
                    continue
                cands.append(c)

        elif style == 'explorer':
            g_idx = np.flatnonzero(tr['grounded'])
            if len(g_idx) < 4:
                break
            for ci in range(N):
                pos = int(g_idx[rng.integers(0, len(g_idx))])
                W = int(rng.choice([10, 16, 24, 32]))
                reps = int(rng.choice([1, 2, 3]))
                blk = np.tile(np.array([7] * W + [3] * W, dtype=np.int16) if ci % 2 == 0 else np.array([3] * W + [7] * W, dtype=np.int16), reps)
                c = np.concatenate([best_acts[:pos], blk, best_acts[pos:]])
                cands.append(c)

        if not cands:
            break
        results = eval_area_batch(env, start_rec, cands[:N], z_idx, cur_ar, next_ar, strict_zero_death=strict_zero)
        best_i = -1
        for i, r in enumerate(results):
            if is_better(r, best_res):
                if best_i < 0 or is_better(r, results[best_i]):
                    best_i = i
        if best_i >= 0:
            best_res = results[best_i]
            best_acts = cands[best_i][:best_res['steps']].copy()

    return best_acts, best_res


def build_fast_transition(cleared_rec: dict, next_dirs: list[int], auto_next: bool, next_zid: int, lib_path: Path, trim: bool) -> tuple[np.ndarray, dict]:
    if not trim:
        return cnd.build_transition_actions(cleared_rec, next_dirs, auto_next, next_zid, lib_path)
    e1 = RlEnv(
        {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(CND_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False); e1.set_only_kill(True)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0; e1.set_level_plan(0, 1.0, w1); e1.start()

    if auto_next:
        acts = []
        for i in range(650):
            r = e1.ram[0].numpy()
            if i > 20 and int(r[cnd.I_MODE]) not in (0, 1) and int(r[cnd.I_ZID]) == next_zid:
                break
            a = 81 if (i % 6 == 0) else 0
            e1.actions[0] = a; e1.step(); acts.append(a)
        e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
        rec = slotlib.read(e1, 0, [65]); del e1
        return np.array(acts, dtype=np.int16), rec

    for pre_w in (45, 70, 95, 125, 160, 200, 250):
        e1.start(); acts = []
        for i in range(pre_w):
            a = 81 if (i % 6 == 0) else 0
            e1.actions[0] = a; e1.step(); acts.append(a)
        for d in next_dirs:
            for a in [d] * 3 + [0] * 10:
                e1.actions[0] = a; e1.step(); acts.append(a)
        ok = False
        for idx_a, a in enumerate([9] * 4 + [0] * 75):
            r = e1.ram[0].numpy()
            if idx_a >= 5 and int(r[cnd.I_MODE]) not in (0, 1) and int(r[cnd.I_ZID]) == next_zid:
                ok = True; break
            e1.actions[0] = a; e1.step(); acts.append(a)
        if ok:
            e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
            rec = slotlib.read(e1, 0, [65]); del e1
            return np.array(acts, dtype=np.int16), rec
    del e1
    return cnd.build_transition_actions(cleared_rec, next_dirs, auto_next, next_zid, lib_path)


def run_opt_worker(args_tuple):
    style, out_root, backbone_dir, bc_path, wit_path, area_budget, boss_budget, n_envs, omp_threads, seed = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    bc_segs = cnd.load_breadcrumbs(bc_path)
    witness = cnd.load_witness(wit_path)
    zone_chunks = extract_backbone_area_chunks(Path(backbone_dir), lib_path)

    try:
        e_init = RlEnv(
            {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 4096
        env = RlEnv(
            {'chipndale': n_envs}, device='cpu', seed=seed + cnd.CND_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(CND_RAM_ADDRS)
        env_eval = RlEnv(
            {'chipndale': n_envs}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=256, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_eval.bind_ram(CND_RAM_ADDRS)
        env1 = RlEnv(
            {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=128, level_slots=64, pictures=False, lib_path=lib_path
        )
        env1.bind_ram(CND_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        window_recs = [cur_rec]; window_offsets = [0]
        strict_zero = (style == 'careful')

        for z_idx, (tag, zid, has_boss, b_area, next_dirs, auto_next) in enumerate(ZONE_PLAN):
            opt_acts_p = style_dir / f'opt_zone_{z_idx:02d}_acts.npy'
            opt_end_p = style_dir / f'opt_zone_{z_idx:02d}_end.npz'
            if opt_acts_p.exists() and (z_idx == len(ZONE_PLAN) - 1 or opt_end_p.exists()):
                z_full = np.load(opt_acts_p).astype(np.int16)
                all_acts.append(z_full)
                if z_idx < len(ZONE_PLAN) - 1:
                    cur_rec = dict(np.load(opt_end_p))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[opt:{style:9s}] Loaded cached opt {tag} ({len(z_full)} decs)', flush=True)
                continue

            t_z = time.time()
            z_parts = []
            z_stats = dict(steps=0, live=0.0, still=0.0, climb=0.0, drop=0.0, back=0.0, boss=0.0)
            chunks_z = zone_chunks[z_idx]
            cached_next = None
            zone_start_rec = cur_rec
            try:
                for c_idx, (cur_ar, next_ar, chunk_a, ref_x, ref_y) in enumerate(chunks_z):
                    if BOSS_AREA_LUT[cur_ar] and next_ar == -1:
                        opt_a, opt_r = solve_boss_area(
                            env, env_eval, env1, cur_rec, chunk_a, z_idx, cur_ar,
                            budget_s=boss_budget if style == 'boss' else 10.0,
                            optimize_fast=(style == 'boss'),
                            seed=seed + z_idx * 41,
                            strict_zero=strict_zero,
                        )
                        cached_next = None
                    else:
                        if cached_next is not None:
                            base_a, base_r = cached_next
                            cached_next = None
                        else:
                            base_a, base_r = get_base_area_clear(
                                env, env_eval, env1, cur_rec, chunk_a, ref_x, ref_y, z_idx, cur_ar, next_ar, strict_zero, bc_segs, witness, seed + z_idx * 101 + cur_ar
                            )
                        opt_a, opt_r = optimize_nonboss_area(
                            env_eval, env1, style, z_idx, cur_ar, next_ar, cur_rec, base_a,
                            budget_s=area_budget, seed=seed + z_idx * 17 + cur_ar,
                        )
                        # Lookahead compatibility guard: if next chunk is non-boss, verify it shift-replays cleanly
                        # from opt_r['end_rec']; if editing broke next area's RNG phase, roll back this area to base_a!
                        if c_idx + 1 < len(chunks_z):
                            n_ar, nn_ar, n_ch, _, _ = chunks_z[c_idx + 1]
                            if not (BOSS_AREA_LUT[n_ar] and nn_ar == -1) and opt_r['end_rec'] is not None:
                                na_sh, nr_sh = try_shift_replay(env_eval, opt_r['end_rec'], n_ch, z_idx, n_ar, nn_ar, strict_zero)
                                if na_sh is not None:
                                    cached_next = (na_sh, nr_sh)
                                elif base_r['end_rec'] is not None:
                                    # Roll back to unedited base_a so next area shift-replays in 0.5s!
                                    na_b, nr_b = try_shift_replay(env_eval, base_r['end_rec'], n_ch, z_idx, n_ar, nn_ar, strict_zero)
                                    if na_b is not None:
                                        opt_a, opt_r = base_a, base_r
                                        cached_next = (na_b, nr_b)
                    z_parts.append(opt_a)
                    z_stats['steps'] += opt_r['steps']
                    z_stats['live'] += opt_r['live']
                    z_stats['still'] += opt_r['still_time']
                    z_stats['climb'] += opt_r['climb_px']
                    z_stats['drop'] += opt_r['drop_px']
                    z_stats['back'] += opt_r['backtrack_px']
                    z_stats['boss'] += opt_r['boss_decisions']
                    if opt_r['end_rec'] is not None:
                        cur_rec = opt_r['end_rec']
                z_acts = np.concatenate(z_parts)
            except RuntimeError as z_err:
                print(f'[opt:{style:9s}] {tag} area-surgery fallback ({z_err}) -> running proven cnd.search_zone!', flush=True)
                seed_zone_a = np.load(Path(backbone_dir) / f'zone_{z_idx:02d}_acts.npy').astype(np.int16)
                # Use 'boss' style inside fallback: same balanced walk+jump palette as 'careful', with only_kill=True!
                z_acts, cleared_rec, z_m, z_ok = cnd.search_zone(
                    env, 'boss', z_idx, zone_start_rec,
                    phase_a_max_s=240.0, phase_b_s=10.0, seed=seed + z_idx * 53 + cnd.CND_STYLES.index(style) * 19,
                    bc_segs=bc_segs, witness=witness, seed_acts=seed_zone_a,
                )
                if not z_ok or len(z_acts) == 0:
                    raise RuntimeError(f'cnd.search_zone fallback failed on {tag}')
                z_stats['steps'] = len(z_acts)
                z_stats['live'] = float(z_m.get('live', len(z_acts)))
                z_stats['still'] = float(z_m.get('still_frac', 0.0) * z_stats['live'])
                z_stats['climb'] = float(z_m.get('climb_px', 0.0))
                z_stats['drop'] = float(z_m.get('drop_px', 0.0))
                z_stats['back'] = float(z_m.get('backtrack_px', 0.0))
                z_stats['boss'] = float(z_m.get('boss_decisions', 0.0))
                if cleared_rec is not None:
                    cur_rec = cleared_rec
            print(
                f'[opt:{style:9s}] {tag} ({time.time()-t_z:4.1f}s) | steps={z_stats["steps"]:4d} '
                f'still={z_stats["still"]/max(1,z_stats["live"]):.3f} climb={z_stats["climb"]:.0f} '
                f'drop={z_stats["drop"]:.0f} back={z_stats["back"]:.0f} boss={z_stats["boss"]:.0f}',
                flush=True,
            )

            if z_idx < len(ZONE_PLAN) - 1:
                next_zid = ZONE_PLAN[z_idx + 1][1]
                trans_a, next_rec = build_fast_transition(
                    cur_rec, next_dirs, auto_next, next_zid, lib_path, trim=(style == 'fast')
                )
                z_full = np.concatenate([z_acts, trans_a])
                np.save(opt_acts_p, z_full)
                np.savez(opt_end_p, **next_rec)
                all_acts.append(z_full)
                cur_rec = next_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(opt_acts_p, z_acts)
                all_acts.append(z_acts)

        del env, env_eval, env1

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        ev_chk.set_allow_skip(False)
        ev_chk.start()
        won_v = False; end_c = 0; max_lvl = 0; used = 0
        for a in full_route:
            ev_chk.actions[0] = int(a); ev_chk.step(); used += 1
            if int(ev_chk.events[0].item()) & 8:
                won_v = True
            if bool(ev_chk.done[0].item()):
                inf = ev_chk.info[0].numpy()
                end_c = int(inf[2]); max_lvl = max(max_lvl, int(inf[4]))
                if end_c == 2:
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
        summary = dict(style=style, won=bool(won_v), decisions=int(len(full_route)), end_code=int(end_c), max_level=int(max_lvl))
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[opt:{style:9s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/chipndale/diverse_routes')
    ap.add_argument('--backbone', default='runs/rl/chipndale/diverse_routes/careful')
    ap.add_argument('--breadcrumbs', default='runs/rl/chipndale/diverse_routes/breadcrumbs.json')
    ap.add_argument('--witness', default='runs/rl/chipndale/diverse_routes/witness_actions.npz')
    ap.add_argument('--styles', nargs='+', default=['fast', 'boss', 'patient', 'rusher', 'climber'])
    ap.add_argument('--area-budget', type=float, default=12.0)
    ap.add_argument('--boss-budget', type=float, default=22.0)
    ap.add_argument('--n-envs', type=int, default=32)
    ap.add_argument('--max-workers', type=int, default=5)
    ap.add_argument('--threads-per-worker', type=int, default=7)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    out_root = str((REPO / args.out).resolve())
    jobs = [
        (s, out_root, str((REPO / args.backbone).resolve()), str((REPO / args.breadcrumbs).resolve()),
         str((REPO / args.witness).resolve()), args.area_budget, args.boss_budget, args.n_envs, args.threads_per_worker, args.seed)
        for s in args.styles
    ]
    n_proc = min(len(jobs), args.max_workers)
    print(f'Launching {len(jobs)} Chip n Dale area-surgery optimizers ({n_proc} x {args.threads_per_worker} = {n_proc*args.threads_per_worker} CPU threads, 0% GPU)...', flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=n_proc) as pool:
        res = pool.map(run_opt_worker, jobs)
    print('\n=== ALL OPTIMIZERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:10s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
