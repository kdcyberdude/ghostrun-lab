#!/usr/bin/env python3
"""Tiny Toon Adventures (NES, Full Game Areas 0..23 -> Montana Max -> mode 16 Ending)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Boundary-Cell + Progress Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast          : Speedrunner (minimum total decisions across all 24 areas)
  1. collector     : Carrot hoarder (maximizes carrots picked up, $07E1)
  2. attacker      : Stomp hunter (maximizes enemy stomps, in-play score increases)
  3. low-attacker  : Pacifist jumper (minimizes enemy stomps — jumps over enemies!)
  4. sprinter      : Full-throttle B-runner (maximizes run_frac, |$0064| >= 36)
  5. jumper        : Relentless acrobat (maximizes air_frac, $0070 != 0)
  6. helper        : Star-ball partner specialist (maximizes helper_frac, $002B == 1)
  7. explorer      : Backtracking sweeper (maximizes backward_pixels across every stage)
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

from game_styles import GAME_STYLES  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

TT_STYLES = GAME_STYLES['tinytoon']
N_AREAS = 23
BOSS_AREAS = {4, 9, 14, 19, 22}
CLIMB_AREAS = {3, 6, 8, 11, 13, 17}
ELMYRA_AREAS = set()

TT_RAM_ADDRS = [
    0x2B, 0x4C, 0x4D, 0x53, 0x61, 0x64, 0x69, 0x6A, 0x70, 0x82,
    0x88, 0x89, 0xFC, 0xFD, 0x5A0, 0x63A, 0x7E0, 0x7E1, 0x7E2, 0x7F5, 0x7F6, 0x7F7,
]
R_IDX = {a: i for i, a in enumerate(TT_RAM_ADDRS)}
(
    I_HELPER, I_MODE, I_PAUSE, I_AREA, I_PX, I_SPD, I_PY, I_YPAGE, I_AIR, I_PAGE,
    I_RM0, I_RM1, I_YCAM, I_XCAM, I_DODO, I_RMID, I_LIVES, I_CARROT, I_KEY, I_S0, I_S1, I_S2,
) = [R_IDX[a] for a in TT_RAM_ADDRS]

M_LIVE, M_JUMPS, M_AIR, M_CARROTS, M_STOMPS, M_RUN, M_BACK, M_HELPER, M_LIVES = range(9)
N_M = 9


def _bcd3(r: np.ndarray) -> np.ndarray:
    s2 = r[:, I_S2].astype(np.int32)
    s1 = r[:, I_S1].astype(np.int32)
    s0 = r[:, I_S0].astype(np.int32)
    return (((s2 >> 4) * 10 + (s2 & 15)) * 10000
            + ((s1 >> 4) * 10 + (s1 & 15)) * 100
            + ((s0 >> 4) * 10 + (s0 & 15)))


def make_palettes(style: str):
    """4 specialist palettes (4 x 24): 0=fwd_sprint, 1=fwd_walk/ctrl, 2=explore/left, 3=boss."""
    # NES action encoding: dir 0..8 (0=none,1=U,3=R,5=D,7=L), +9=A (jump), +27=B (run/action)
    # 3=R, 7=L, 9=A, 12=R+A, 16=L+A, 30=R+B, 34=L+B, 39=R+A+B, 43=L+A+B
    pal_boss = np.array([
        3, 7, 12, 12, 16, 16, 9, 9, 30, 34, 39, 39, 43, 43, 12, 16, 39, 43, 9, 1, 1, 30, 34, 0,
    ], dtype=np.int16)

    if style == 'fast':
        p0 = np.array([30, 30, 30, 30, 39, 39, 39, 39, 39, 30, 30, 39, 3, 12, 30, 39, 11, 38, 30, 39, 12, 3, 1, 30], dtype=np.int16)
        p1 = np.array([30, 30, 39, 39, 11, 38, 10, 12, 12, 9, 30, 39, 34, 43, 7, 16, 17, 11, 38, 3, 1, 0, 5, 5], dtype=np.int16)
        p2 = np.array([30, 39, 34, 43, 11, 38, 10, 17, 9, 1, 1, 1, 1, 5, 5, 12, 16, 11, 38, 10, 43, 3, 7, 0], dtype=np.int16)
    elif style == 'sprinter':
        p0 = np.array([30, 30, 30, 30, 30, 30, 39, 39, 39, 30, 30, 30, 30, 39, 38, 30, 30, 34, 30, 30, 39, 30, 1, 30], dtype=np.int16)
        p1 = np.array([30, 30, 30, 39, 38, 34, 34, 43, 30, 30, 39, 34, 11, 10, 39, 30, 34, 30, 39, 43, 1, 1, 34, 38], dtype=np.int16)
        p2 = np.array([30, 30, 34, 34, 39, 43, 11, 38, 1, 1, 1, 1, 10, 17, 30, 30, 34, 39, 30, 34, 30, 39, 34, 30], dtype=np.int16)
        pal_boss = np.array([30, 34, 39, 43, 30, 34, 39, 43, 30, 34, 39, 43, 30, 34, 39, 43, 39, 43, 30, 34, 1, 1, 30, 34], dtype=np.int16)
    elif style == 'jumper':
        p0 = np.array([12, 12, 12, 39, 39, 39, 9, 9, 12, 39, 11, 38, 16, 43, 9, 12, 39, 12, 39, 9, 10, 39, 1, 30], dtype=np.int16)
        p1 = np.array([12, 12, 39, 39, 11, 38, 10, 17, 9, 9, 9, 12, 39, 16, 43, 9, 12, 39, 11, 16, 1, 1, 43, 12], dtype=np.int16)
        p2 = np.array([12, 16, 39, 43, 11, 38, 10, 17, 1, 1, 1, 1, 39, 16, 43, 9, 3, 7, 12, 16, 39, 43, 9, 12], dtype=np.int16)
        pal_boss = np.array([12, 16, 39, 43, 9, 9, 12, 16, 39, 43, 9, 12, 16, 39, 43, 9, 12, 16, 39, 43, 1, 1, 16, 9], dtype=np.int16)
    elif style == 'explorer':
        p0 = np.array([3, 3, 12, 12, 7, 7, 16, 16, 11, 10, 7, 16, 9, 3, 7, 12, 16, 3, 7, 12, 17, 9, 1, 5], dtype=np.int16)
        p1 = np.array([7, 7, 7, 16, 16, 17, 3, 3, 12, 11, 10, 7, 16, 7, 16, 3, 12, 7, 16, 3, 1, 1, 0, 5], dtype=np.int16)
        p2 = np.array([7, 7, 7, 17, 16, 16, 11, 38, 10, 12, 12, 9, 7, 7, 16, 16, 3, 12, 1, 1, 1, 1, 5, 9], dtype=np.int16)
    elif style == 'low-attacker':
        p0 = np.array([30, 30, 39, 39, 39, 39, 12, 12, 11, 38, 39, 39, 3, 12, 39, 30, 39, 10, 9, 30, 39, 12, 1, 30], dtype=np.int16)
        p1 = np.array([3, 3, 12, 12, 11, 38, 10, 17, 39, 9, 9, 7, 16, 43, 30, 39, 12, 3, 9, 12, 1, 1, 30, 0], dtype=np.int16)
        p2 = np.array([3, 12, 30, 39, 11, 38, 10, 17, 9, 9, 12, 39, 16, 43, 3, 7, 12, 16, 1, 1, 1, 1, 5, 9], dtype=np.int16)
    else:  # collector, attacker, helper
        p0 = np.array([3, 3, 30, 30, 12, 12, 39, 39, 11, 38, 12, 30, 39, 10, 3, 12, 30, 39, 7, 16, 3, 12, 1, 39], dtype=np.int16)
        p1 = np.array([3, 3, 12, 12, 11, 38, 10, 17, 30, 39, 34, 43, 9, 9, 3, 12, 7, 16, 30, 39, 1, 1, 5, 9], dtype=np.int16)
        p2 = np.array([7, 7, 16, 16, 11, 38, 10, 17, 9, 9, 30, 39, 34, 43, 7, 16, 3, 12, 1, 1, 1, 1, 5, 16], dtype=np.int16)
    pal_left = np.array([
        34, 34, 34, 34, 43, 43, 43, 43, 17, 44, 34, 43, 7, 16, 34, 43, 10, 7, 16, 9, 1, 1, 5, 34,
    ], dtype=np.int16)
    pal_low = np.array([
        30, 30, 30, 30, 30, 30, 3, 3, 3, 5, 5, 5, 0, 0, 1, 1, 34, 7, 12, 39, 30, 30, 5, 0,
    ], dtype=np.int16)
    return np.stack([p0, p1, p2, pal_boss, pal_left, pal_low], axis=0)


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    jumps = float(M[M_JUMPS])
    air = float(M[M_AIR])
    air_f = air / live
    carrots = float(M[M_CARROTS])
    stomps = float(M[M_STOMPS])
    run_s = float(M[M_RUN])
    run_f = run_s / live
    back = float(M[M_BACK])
    helper_s = float(M[M_HELPER])
    helper_f = helper_s / live
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) - 100.0 * air_f + 30.0 * min(lives_end, 3.0)
    if style == 'collector':
        return 140.0 * carrots - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'attacker':
        return 180.0 * stomps - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'low-attacker':
        return -500.0 * stomps - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'sprinter':
        return 12000.0 * run_f + 2.0 * run_s - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'jumper':
        return 12000.0 * air_f + 2.0 * air + 5.0 * jumps - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'helper':
        return 15000.0 * helper_f + 4.0 * helper_s - 0.08 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'explorer':
        return 3.0 * back - 1.0 * run_s - 0.10 * float(steps) + 30.0 * min(lives_end, 3.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_area: int, style: str, lib_path: Path) -> tuple[np.ndarray, dict]:
    """Step through Stage Clear (12) -> Map (1) / Partner Pick (2) -> next_area play (mode 8)."""
    e1 = RlEnv(
        {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(TT_RAM_ADDRS)
    e1.set_restore_exact(True)
    e1.set_allow_skip(False)
    e1.set_attempts(1 << 30, kill=True)
    e1.set_attempt_through(True)
    e1.set_only_kill(True)
    e1.set_episode_level_end(-1)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.start()

    acts: list[int] = []
    mode2_seen = 0
    for i in range(1200):
        r = e1.ram[0].numpy()
        m, ar, pause = int(r[I_MODE]), int(r[I_AREA]), int(r[I_PAUSE])
        if m == 8 and pause == 0 and ar == next_area:
            break
        if m == 2:
            mode2_seen += 1
            # Partner pick: Plucky Duck (press A) for all styles so backbone checkpoints stay 100% compatible!
            a = 9 if (mode2_seen >= 8 and mode2_seen % 6 == 0) else 0
        else:
            a = 0
        e1.actions[0] = a
        e1.step()
        acts.append(a)

    r = e1.ram[0].numpy()
    if int(r[I_MODE]) != 8 or int(r[I_AREA]) != next_area:
        raise RuntimeError(f'Transition failed: got mode={int(r[I_MODE])} area={int(r[I_AREA])}, expected area={next_area}')
    e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
    out_rec = slotlib.read(e1, 0, [65])
    del e1
    return np.array(acts, dtype=np.int16), out_rec


def search_area(
    env: RlEnv,
    style: str,
    target_area: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
    target_rm_exit: int | None = None,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    is_final = (target_area == N_AREAS - 1)
    is_boss = (target_area in BOSS_AREAS)
    is_climb = (target_area in CLIMB_AREAS)
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64

    pal_tbl = make_palettes(style)
    if is_boss:
        team_id = np.full(n_envs, 3, dtype=np.int32)
    elif target_area == 21:
        # Montana Max's Mansion: include pal_low (team 5) for crushing-ceiling hallway 0x2b + climbs for shafts 0x2c/0x2e!
        team_map = np.array([0, 5, 5, 1, 2, 4], dtype=np.int32)
        team_id = team_map[np.arange(n_envs) % 6]
    else:
        team_map = np.array([0, 0, 1, 2, 4], dtype=np.int32)
        team_id = team_map[np.arange(n_envs) % 5]
    hold_lo = np.array([2, 2, 2, 2, 2, 3], dtype=np.int32)
    hold_hi = np.array([14, 10, 10, 7, 12, 12], dtype=np.int32)
    rng = np.random.default_rng(seed + target_area * 313 + TT_STYLES.index(style) * 1009)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_only_kill(True)
    env.set_allow_skip(False)
    env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    x0 = int(r0[I_PAGE]) * 256 + int(r0[I_XCAM]) + int(r0[I_PX])
    y0_u = int(r0[I_YPAGE]) * 256 + int(r0[I_PY])
    y0 = y0_u - 65536 if y0_u >= 32768 else y0_u
    py0 = int(r0[I_PY])
    h0 = 1 if int(r0[I_HELPER]) == 1 else 0
    rm0 = int(r0[I_RMID])
    key0 = int(r0[I_KEY])
    dodo0 = int(r0[I_DODO]) & 0x1F
    room_order: dict[int, int] = {rm0: 0}
    room_y0: dict[int, int] = {0: y0}
    start_lives = int(r0[I_LIVES])
    root_sc = int(_bcd3(r0[None, :])[0])
    single_screen = is_boss
    max_x_seen = x0
    min_y_seen = y0
    max_y_seen = y0

    def cell_key(xv: int, wyv: int, pyv: int, hv: int, scv: int, stp: int = 0, ridx: int = 0, fast_b: int = 0, kv: int = 0, dv: int = 0) -> tuple[int, int, int, int]:
        if single_screen:
            # Track fine (x, py), cumulative score (uncapped mod 120), and survival time bucket for boss/Elmyra rooms!
            return (xv // 24, pyv // 24, min(scv // 10, 120), min(stp // 35, 20))
        if target_area == 21:
            # Montana Max's Mansion has crushing ceilings (0x2b) & falling hazards (0x2d): preserve 4 timing phases per (x,y) cell!
            return (xv // 32, wyv // 32, hv * 8 + fast_b * 4 + ((stp // 18) & 3), ridx)
        # Universal 16-bit world (x, wy) + sprint-momentum bit + exact NES room-ID ($063A), Wackyland 5-Dodo mask ($05A0), & key counter ($07E2)!
        return (xv // 32, wyv // 32, hv * 2 + fast_b, (ridx * 32 + (dv & 0x1F)) * 8 + min(kv, 7))

    def prog_val(xv: int, wyv: int, scv: int, stp: int = 0, ridx: int = 0, kv: int = 0, dv: int = 0) -> float:
        if single_screen:
            return float(scv) * 60.0 + float(stp) * 1.5
        d_bits = (dv & 0x1F).bit_count()
        ry0 = room_y0.get(ridx, y0)
        # Per-room vertical climb (room_y0[ridx] - wyv) ensures A21 vertical shafts 0x2c (y=880->64) & 0x2e (y=592->64) extend deadline & climb fast!
        return float(d_bits) * 15000.0 + float(ridx) * 4000.0 + float(xv) + float(max(0, ry0 - wyv)) * 4.0

    cells: dict[tuple[int, int, int, int], int] = {cell_key(x0, y0, py0, h0, 0, 0, 0, 0, key0, dodo0): ROOT}
    free_slots: list[int] = list(range(CAP - 16, ROOT, -1))

    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_prog = np.zeros(CAP, dtype=np.float64)
    slot_x = np.zeros(CAP, dtype=np.float64)
    slot_y = np.zeros(CAP, dtype=np.float64)
    slot_sub = np.zeros(CAP, dtype=np.int32)
    slot_dodo = np.zeros(CAP, dtype=np.int32)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.float64)
    slot_tries = np.zeros(CAP, dtype=np.int32)
    slot_surv20 = np.zeros(CAP, dtype=np.int32)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_score = np.full(CAP, -1e12, dtype=np.float64)

    slot_prog[ROOT] = prog_val(x0, y0, 0, 0, 0, key0, dodo0)
    slot_dodo[ROOT] = (dodo0 & 0x1F).bit_count()
    max_dodo_bits = int(slot_dodo[ROOT])
    slot_x[ROOT] = float(x0)
    slot_y[ROOT] = float(y0)
    slot_M[ROOT, M_LIVES] = float(start_lives)
    slot_score[ROOT] = style_score(style, 0, slot_M[ROOT])

    best_sol = None
    t0 = time.time()
    deadline = t0 + phase_a_max_s
    t_first_sol = None
    last_hb = t0
    ep_iter = 0
    best_prog_seen = slot_prog[ROOT]

    def reconstruct(nid: int, tail: np.ndarray | None = None) -> np.ndarray:
        parts = []
        n = int(nid)
        while n > 0:
            parts.append(node_actions[n])
            n = node_parent[n]
        parts.reverse()
        if tail is not None and len(tail) > 0:
            parts.append(tail)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def sample_vec(sel_idx: np.ndarray):
        rows = team_id[sel_idx]
        cols = rng.integers(0, 24, size=len(sel_idx))
        acts = pal_tbl[rows, cols]
        lo = hold_lo[rows]
        hi = hold_hi[rows]
        hs = lo + (rng.integers(0, 100000, size=len(sel_idx)) % (hi - lo + 1))
        return acts, hs.astype(np.int32)

    while True:
        now = time.time()
        if best_sol is not None:
            if (now - t_first_sol) >= phase_b_s:
                break
        elif now >= deadline:
            break

        ep_iter += 1
        keys = list(cells.keys())
        sids_k = np.fromiter(cells.values(), dtype=np.int32, count=len(cells))
        progs = slot_prog[sids_k]
        xs_k = slot_x[sids_k]
        ys_cam = slot_y[sids_k]
        rm_k = slot_sub[sids_k]
        idles = slot_idle[sids_k].astype(np.float64)
        in_b = best_sol is not None

        if (now - last_hb) >= 40.0:
            last_hb = now
            print(
                f'[tt:{style:12s}] A{target_area:02d} hb {now-t0:4.0f}s | cells={len(cells):4d} '
                f'rms={len(room_order)} max_x={float(xs_k.max()):5.0f} max_p={float(progs.max()):6.0f} sol={"YES" if best_sol else "no"}',
                flush=True,
            )

        occ = set(keys)
        n_open = np.array([
            sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (k[0] + dx, k[1] + dy, k[2], k[3]) not in occ)
            for k in keys
        ], dtype=np.float64)

        idle_pen = np.where(idles > 800.0, np.square(np.clip(1.0 - (idles - 800.0) / 800.0, 0.05, 1.0)), 1.0)
        vis_pen = 1.0 / np.power(slot_visits[sids_k] + 1.0, 0.85)
        wt = np.power(n_open + 0.4, 2.0) * vis_pen * idle_pen

        if (not single_screen) and ep_iter == 8 and max_x_seen <= 264 and (max_y_seen - min_y_seen) <= 180:
            # Auto-detect single-screen boss / Elmyra room on ANY area (never misclassify 10-screen vertical climbs like A18!)
            single_screen = True
            team_id = np.full(n_envs, 3, dtype=np.int32)
            print(f'[tt:{style:12s}] A{target_area:02d} auto-detected single-screen boss/Elmyra room!', flush=True)

        if not in_b:
            max_p = float(progs.max())
            gap = np.maximum(0.0, max_p - progs)
            if single_screen:
                # Cycle score frontier, high-elevation attack (e.g. A19 King Kong on upper platform!), and pure novelty
                # so infinite minion/barrel score farming NEVER traps boss rooms!
                bm = ep_iter % 4
                if bm in (0, 1):
                    wt *= np.exp(-gap / 300.0)
                elif bm == 2:
                    pys_k = np.array([k[1] for k in keys], dtype=np.float64)
                    wt *= np.exp(-np.maximum(0.0, pys_k - float(pys_k.min())) / 2.5)
                # bm == 3: pure open-boundary novelty!
            else:
                n_rms = max(1, len(room_order))
                dodo_k = slot_dodo[sids_k]
                if max_dodo_bits > 0:
                    # In Wackyland (5-Gogo-Dodo hunt), cycle ALL rooms at the highest Dodo-count layer (and focus on newest room once 5/5 opens Room 4!)
                    top_d = (dodo_k >= max_dodo_bits)
                    top_rms = np.unique(rm_k[top_d]) if np.any(top_d) else np.array([0], dtype=np.int32)
                    cyc = ep_iter % (6 * len(top_rms))
                    target_rm = int(top_rms[-1]) if (max_dodo_bits >= 5 and len(top_rms) > 1) else int(top_rms[cyc // 6])
                    in_rm = top_d & (rm_k == target_rm)
                    rm_boost = np.where(in_rm, 1.0, np.where(top_d, 0.15, 0.005))
                else:
                    # Round-robin across ALL discovered NES sub-rooms with strong focus on newest room so deep rooms (Mansion 0x1d->0x2b->0x2c->0x2d->0x2e) finish fast!
                    cyc = ep_iter % (6 * (n_rms + n_rms))
                    rm_slot = cyc // 6
                    target_rm = (n_rms - 1) if rm_slot >= n_rms else rm_slot
                    in_rm = (rm_k == target_rm)
                    rm_boost = np.where(in_rm, 1.0, 0.02)
                mm = cyc % 6
                if mm in (0, 3):
                    # Push RIGHT in target room across ALL heights (2x frequency for long scrolling / pit-jump rooms!)
                    mx = float(xs_k[in_rm].max()) if np.any(in_rm) else float(xs_k.max())
                    wt *= rm_boost * np.exp(-np.maximum(0.0, mx - xs_k) / 220.0)
                elif mm == 1:
                    # Push LEFT or UPPER-LEFT in target room (Pirate Ship cabin & cave S-curves!)
                    if ep_iter % 12 < 6 and np.any(in_rm):
                        ul_v = xs_k + ys_cam * 2.5
                        mn = float(ul_v[in_rm].min())
                        wt *= rm_boost * np.exp(-np.maximum(0.0, ul_v - mn) / 220.0)
                    else:
                        mn = float(xs_k[in_rm].min()) if np.any(in_rm) else float(xs_k.min())
                        wt *= rm_boost * np.exp(-np.maximum(0.0, xs_k - mn) / 220.0)
                elif mm == 2:
                    # Pure open-boundary novelty inside target room (swims under cave rock walls & explores all tunnels!)
                    wt *= rm_boost
                elif mm == 4:
                    # Push up/down extremes in target room (vertical shafts, climbs & underwater dives!)
                    ys_k = np.array([k[1] for k in keys], dtype=np.float64)
                    yr = ys_k[in_rm] if np.any(in_rm) else ys_k
                    wt *= rm_boost * ((0.1 + 10.0 * np.exp(-np.abs(ys_k - float(yr.min())) / 3.0)) if (ep_iter % 12 < 6) else (0.1 + 10.0 * np.exp(-np.abs(float(yr.max()) - ys_k) / 3.0)))
                # mm == 5: push highest overall prog_val (crucial for Wackyland 5-Dodo bitmask $05A0 & Mansion keys $07E2!)
                if mm == 5:
                    wt *= np.exp(-gap / 600.0)
        else:
            sc_k = slot_score[sids_k]
            sc_norm = (sc_k - sc_k.max()) / max(100.0, float(np.std(sc_k)) + 1.0)
            wt *= np.exp(np.clip(2.0 * sc_norm, -8.0, 0.0))

        wt = np.maximum(1e-9, wt)
        w.fill(0.0)
        w[sids_k] = wt / wt.sum()
        env.set_level_plan(0, 1.0, w)

        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)

        start_sids = env.cur_start.numpy().astype(np.int32).copy()
        valid_s = (start_sids >= ROOT) & (start_sids < CAP) & (slot_to_node[np.clip(start_sids, 0, CAP - 1)] >= 0)
        start_sids = np.where(valid_s, start_sids, ROOT)
        np.add.at(slot_visits, start_sids, 1.0)
        np.add.at(slot_tries, start_sids, 1)

        cur_node = slot_to_node[start_sids].copy()
        cur_steps = slot_steps[start_sids].copy()
        cur_idle = slot_idle[start_sids].copy()
        cur_sub = slot_sub[start_sids].copy()
        cur_M = slot_M[start_sids].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()
        init_sc = _bcd3(prev_ram)

        cur_act, hold = sample_vec(np.arange(n_envs, dtype=np.int32))
        B_LEN = 260 if is_boss else 180
        act_buf = np.zeros((n_envs, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            a_out = cur_act.copy()
            last_t = (hold == 1)
            # Release A on last tick of hold so Buster can jump repeatedly (critical for stomping & climbing!)
            a_out[last_t & ((a_out % 27) >= 9)] -= 9
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()
            mode = ram[:, I_MODE]
            pause = ram[:, I_PAUSE]
            ar_c = ram[:, I_AREA].astype(np.int32)
            lives_c = ram[:, I_LIVES].astype(np.int32)
            in_play = (mode == 8) & (pause == 0)

            x_c = ram[:, I_PAGE].astype(np.int32) * 256 + ram[:, I_XCAM].astype(np.int32) + ram[:, I_PX].astype(np.int32)
            y_u = ram[:, I_YPAGE].astype(np.int32) * 256 + ram[:, I_PY].astype(np.int32)
            y_c = np.where(y_u >= 32768, y_u - 65536, y_u)
            py_c = ram[:, I_PY].astype(np.int32)
            sc_c = _bcd3(ram)

            m0_r = prev_ram[:, I_MODE]
            p0_r = prev_ram[:, I_PAUSE]
            live0 = (m0_r == 8) & (p0_r == 0)
            just_reentered = cur_alive & (m0_r != 8) & (mode == 8) & (ar_c == target_area)
            a0_r = prev_ram[:, I_AREA].astype(np.int32)
            same = cur_alive & (~done_np) & live0 & in_play & (a0_r == ar_c)

            air0 = (prev_ram[:, I_AIR] != 0)
            air1 = (ram[:, I_AIR] != 0)
            carrots_d = np.clip(ram[:, I_CARROT].astype(np.int32) - prev_ram[:, I_CARROT].astype(np.int32), 0, 10)
            sc0 = _bcd3(prev_ram)
            stomps_d = (sc_c > sc0)
            spd_u = ram[:, I_SPD].astype(np.int32)
            spd_s = np.abs(np.where(spd_u > 127, spd_u - 256, spd_u))
            x0_r = prev_ram[:, I_PAGE].astype(np.int32) * 256 + prev_ram[:, I_XCAM].astype(np.int32) + prev_ram[:, I_PX].astype(np.int32)
            dx_b = x0_r - x_c

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((np.abs(x_c - x0_r) > 2) | (np.abs(y_c - prev_ram[:, I_YCAM].astype(np.int32)) > 2) | (sc_c > sc0) | (~in_play), 0, cur_idle + 1)

            cur_M[:, M_LIVE] += (cur_alive & in_play).astype(np.float32)
            cur_M[:, M_JUMPS] += (same & air1 & (~air0)).astype(np.float32)
            cur_M[:, M_AIR] += (cur_alive & in_play & air1).astype(np.float32)
            cur_M[:, M_CARROTS] += np.where(same, carrots_d, 0).astype(np.float32)
            cur_M[:, M_STOMPS] += (same & stomps_d).astype(np.float32)
            cur_M[:, M_RUN] += (cur_alive & in_play & (spd_s >= 36)).astype(np.float32)
            cur_M[:, M_BACK] += np.where(same & (dx_b > 0) & (dx_b < 64), dx_b, 0).astype(np.float32)
            cur_M[:, M_HELPER] += (cur_alive & in_play & (ram[:, I_HELPER] == 1)).astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, lives_c.astype(np.float32), cur_M[:, M_LIVES])

            died_step = cur_alive & ((mode == 10) | (mode == 15) | (lives_c < prev_ram[:, I_LIVES].astype(np.int32)))
            bad_now = cur_alive & (
                (mode == 15)
                | (lives_c <= 0)
                | (cur_idle >= 1500)
                | (ar_c < target_area)  # Elmyra catch or boss death reset!
                | (is_boss & died_step)
                | (is_boss & (mode == 4))
            )
            if target_rm_exit is not None:
                rm_c = ram[:, I_RMID].astype(np.int32)
                # In room-by-room chain mode, never treat death-respawn back to an earlier room (e.g. 0x1d) as progress!
                bad_now |= cur_alive & (mode == 8) & (rm_c != rm0) & (rm_c != target_rm_exit)
                bad_now |= died_step

            if target_rm_exit is not None and target_rm_exit > 0:
                won_now = cur_alive & (~bad_now) & (ram[:, I_RMID].astype(np.int32) == target_rm_exit)
            elif is_final:
                won_now = cur_alive & (~bad_now) & ((mode == 16) | ((ev_np & 8) != 0))
            else:
                won_now = cur_alive & (~bad_now) & ((mode == 12) | (ar_c > target_area))

            if np.any(won_now):
                for idx in np.flatnonzero(won_now):
                    sc_val = style_score(style, int(cur_steps[idx]), cur_M[idx])
                    if best_sol is None or sc_val > best_sol[0]:
                        full_a = reconstruct(int(cur_node[idx]), act_buf[idx, :st + 1].copy())
                        end_rec = None
                        if not is_final:
                            env.place_save(0, torch.tensor([int(idx)], dtype=torch.int32), torch.tensor([CAP - 2], dtype=torch.int32))
                            end_rec = slotlib.read(env, 0, [CAP - 2])
                        best_sol = (sc_val, full_a, cur_M[idx].copy(), end_rec, is_final)
                        if t_first_sol is None:
                            t_first_sol = time.time()
                            live_v = max(1.0, cur_M[idx, M_LIVE])
                            print(
                                f'[tt:{style:12s}] *** A{target_area:02d} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} car={cur_M[idx,M_CARROTS]:.0f} stmp={cur_M[idx,M_STOMPS]:.0f} '
                                f'run={cur_M[idx,M_RUN]/live_v:.2f} air={cur_M[idx,M_AIR]/live_v:.2f} '
                                f'hlp={cur_M[idx,M_HELPER]/live_v:.2f} back={cur_M[idx,M_BACK]:.0f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(cur_alive):
                break

            if st == 20:
                np.add.at(slot_surv20, start_sids[cur_alive], 1)

            ref = (hold <= 0) & cur_alive
            if np.any(ref):
                r_idx = np.flatnonzero(ref).astype(np.int32)
                c_new, h_new = sample_vec(r_idx)
                cur_act[r_idx] = c_new
                hold[r_idx] = h_new

            if (st % 5 == 4 or np.any(just_reentered)) and len(free_slots) > 32:
                se, ss = [], []
                alive_idx = np.flatnonzero(cur_alive & in_play & (ar_c == target_area))
                for i in alive_idx:
                    xv, yv, pyv = int(x_c[i]), int(y_c[i]), int(py_c[i])
                    rm_ptr = int(ram[i, I_RMID])
                    kv_i = int(ram[i, I_KEY])
                    dv_i = int(ram[i, I_DODO]) & 0x1F
                    # A20 Wackyland: enforce exact per-room Dodo collection (0x1b:0x01, 0x2f:0x02|0x04, 0x30:0x08|0x10)
                    if target_area == 20:
                        if rm_ptr == 0x2F and (dv_i & 0x01) != 0x01:
                            continue
                        if rm_ptr == 0x30 and (dv_i & 0x07) != 0x07:
                            continue
                    fast_b = 1 if int(spd_s[i]) >= 36 else 0
                    sub_i = room_order.get(rm_ptr)
                    if sub_i is None:
                        sub_i = len(room_order)
                        room_order[rm_ptr] = sub_i
                        room_y0[sub_i] = yv
                        print(f'[tt:{style:12s}] A{target_area:02d} *** NEW ROOM #{sub_i} (rm=0x{rm_ptr:02x}, x={xv}, y={yv}) ***', flush=True)
                        deadline = max(deadline, time.time() + 180.0)
                    if xv > max_x_seen:
                        max_x_seen = xv
                    if yv < min_y_seen:
                        min_y_seen = yv
                    if yv > max_y_seen:
                        max_y_seen = yv
                    hv = 1 if int(ram[i, I_HELPER]) == 1 else 0
                    sc_gain = max(0, int(sc_c[i] - root_sc))
                    stp_i = int(cur_steps[i])
                    pv = prog_val(xv, yv, sc_gain, stp_i, sub_i, kv_i, dv_i)
                    if pv > best_prog_seen + 64.0:
                        best_prog_seen = pv
                        deadline = max(deadline, time.time() + 120.0)
                    k = cell_key(xv, yv, pyv, hv, sc_gain, stp_i, sub_i, fast_b, kv_i, dv_i)
                    sc_i = style_score(style, int(cur_steps[i]), cur_M[i])
                    if k not in cells:
                        if len(free_slots) > 16:
                            sid = free_slots.pop()
                            cells[k] = sid
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_prog[sid] = pv
                            slot_x[sid] = float(xv)
                            slot_y[sid] = float(yv)
                            slot_sub[sid] = sub_i
                            d_bits_i = (dv_i & 0x1F).bit_count()
                            slot_dodo[sid] = d_bits_i
                            if d_bits_i > max_dodo_bits:
                                max_dodo_bits = d_bits_i
                                print(f'[tt:{style:12s}] A{target_area:02d} *** NEW GOGO DODO COUNT = {max_dodo_bits}/5 (mask=0x{dv_i:02x}, rm=0x{rm_ptr:02x}, x={xv}) ***', flush=True)
                                deadline = max(deadline, time.time() + 180.0)
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_visits[sid] = 0.0
                            slot_tries[sid] = 0
                            slot_surv20[sid] = 0
                            se.append(int(i))
                            ss.append(sid)
                    else:
                        sid = cells[k]
                        if in_b and sid != ROOT and sc_i > slot_score[sid] and (int(cur_idle[i]) <= int(slot_idle[sid]) + 250):
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_prog[sid] = max(slot_prog[sid], pv)
                            slot_x[sid] = float(xv)
                            slot_y[sid] = float(yv)
                            slot_sub[sid] = sub_i
                            d_bits_i = (dv_i & 0x1F).bit_count()
                            slot_dodo[sid] = d_bits_i
                            if d_bits_i > max_dodo_bits:
                                max_dodo_bits = d_bits_i
                                print(f'[tt:{style:12s}] A{target_area:02d} *** NEW GOGO DODO COUNT = {max_dodo_bits}/5 (mask=0x{dv_i:02x}, rm=0x{rm_ptr:02x}, x={xv}) ***', flush=True)
                                deadline = max(deadline, time.time() + 180.0)
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_tries[sid] = 0
                            slot_surv20[sid] = 0
                            se.append(int(i))
                            ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_ram = ram.copy()

        # Self-healing dead-slot eviction (non-boss only) + auto-prune obsolete low-Dodo layers so CAP never fills!
        if not is_boss:
            if max_dodo_bits > 0 and len(free_slots) < 1024:
                cut = max_dodo_bits if len(free_slots) < 512 else max(1, max_dodo_bits - 1)
                for k, sid in list(cells.items()):
                    if sid != ROOT and slot_dodo[sid] < cut:
                        del cells[k]
                        free_slots.append(sid)
            if target_area == 21 and len(room_order) >= 2 and len(free_slots) < 768:
                rcut = len(room_order) - 1
                for k, sid in list(cells.items()):
                    if sid != ROOT and slot_sub[sid] < rcut:
                        del cells[k]
                        free_slots.append(sid)
            for k, sid in list(cells.items()):
                if sid != ROOT and slot_tries[sid] >= 6 and slot_surv20[sid] == 0:
                    del cells[k]
                    free_slots.append(sid)

    if best_sol is None:
        return np.zeros(0, dtype=np.int16), None, {}, False

    sc_val, full_a, M_end, end_rec, won_flag = best_sol
    live_v = max(1.0, float(M_end[M_LIVE]))
    info = dict(
        area=int(target_area), steps=int(len(full_a)), score=float(sc_val),
        live=live_v, carrots=float(M_end[M_CARROTS]), stomps=float(M_end[M_STOMPS]),
        run_frac=float(M_end[M_RUN] / live_v), air_frac=float(M_end[M_AIR] / live_v),
        helper_frac=float(M_end[M_HELPER] / live_v), backward_pixels=float(M_end[M_BACK]),
        lives_end=float(M_end[M_LIVES]), won=bool(won_flag),
    )
    return full_a, end_rec, info, True


def run_style_worker(args_tuple):
    style, out_root, phase_a_s, phase_b_s, seed, n_envs, omp_threads = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)

    try:
        e_init = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 6144
        env = RlEnv(
            {'tinytoon': n_envs}, device='cpu', seed=seed + TT_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(TT_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        area_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for area in range(N_AREAS):
            ckpt_end = style_dir / f'area_{area:02d}_end.npz'
            ckpt_acts = style_dir / f'area_{area:02d}_acts.npy'
            ckpt_meta = style_dir / f'area_{area:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (area == N_AREAS - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                area_summaries.append(z_info)
                if area < N_AREAS - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[tt:{style:12s}] Loaded cached A{area:02d} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            for attempt in range(3):
                z_acts, end_rec, z_info, ok = search_area(
                    env, style, area, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                )
                if ok:
                    break
                print(f'[tt:{style:12s}] A{area:02d} retry {attempt+1}/3...', flush=True)

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear A{area:02d} after 3 attempts')

            if area < N_AREAS - 1:
                trans_acts, next_start_rec = build_transition_actions(end_rec, area + 1, style, lib_path)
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

        del env

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        ev_chk.bind_ram([0x4C, 0x53])
        ev_chk.set_allow_skip(False)
        ev_chk.start()
        won_v = False
        end_c = 0
        max_lvl = 0
        used = 0
        for a in full_route:
            ev_chk.actions[0] = int(a)
            ev_chk.step()
            used += 1
            rm_chk = ev_chk.ram[0].numpy()
            if int(rm_chk[0]) == 16:
                won_v = True
                max_lvl = max(max_lvl, int(rm_chk[1]))
                break
            if int(ev_chk.events[0].item()) & 8:
                won_v = True
            if bool(ev_chk.done[0].item()):
                inf = ev_chk.info[0].numpy()
                end_c = int(inf[2])
                max_lvl = max(max_lvl, int(inf[4]))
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
        summary = dict(
            style=style, won=bool(won_v), decisions=int(len(full_route)),
            end_code=int(end_c), max_level=int(max_lvl), areas=area_summaries,
        )
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[tt:{style:12s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/tinytoon/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(TT_STYLES))
    ap.add_argument('--phase-a', type=float, default=180.0)
    ap.add_argument('--phase-b', type=float, default=20.0)
    ap.add_argument('--n-envs', type=int, default=64)
    ap.add_argument('--max-workers', type=int, default=8)
    ap.add_argument('--threads-per-worker', type=int, default=5)
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()

    out_root = str((REPO / args.out).resolve())
    jobs = [(s, out_root, args.phase_a, args.phase_b, args.seed, args.n_envs, args.threads_per_worker) for s in args.styles]
    print(
        f'Launching {len(jobs)} Tiny Toon styles ({min(len(jobs), args.max_workers)} concurrent workers x '
        f'{args.threads_per_worker} OMP threads = {min(len(jobs), args.max_workers)*args.threads_per_worker} CPU threads, 0% GPU)...',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(len(jobs), args.max_workers)) as pool:
        res = pool.map(run_style_worker, jobs)
    print('\n=== ALL WORKERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:12s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
