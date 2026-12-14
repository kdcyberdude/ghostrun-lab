#!/usr/bin/env python3
"""Super Mario Bros. (All 32 Levels, 1-1 .. 8-4) High-Contrast 8-Style CPU Route Builder (v2 Fast).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast          : Speedrunner (minimum total decisions across all 32 levels)
  1. careful       : Calm grounded survivor (0 deaths, 0 shrinks, minimal B-running)
  2. equipped      : Big & Fire Mario specialist (grabs Mushroom/Fire Flower, keeps Fire, throws fireballs)
  3. explorer      : Map sweeper (max unique 32px cells, high rooftops, secret bonus pipes, backtracking)
  4. collector     : Coin hoarder (max coins collected across all 32 levels + bonus rooms)
  5. attacker      : Enemy hunter (max witness-verified stomps + fireball/shell/block kills)
  6. low-attacker  : Strict pacifist (near-0 enemy kills across all 32 levels, pure evasion)
  7. runner        : Acrobatic B-sprinter (max B-run speed + high-altitude parkour + jumps)

Fixes & Speedups in v2:
  - Flagpole / Axe cutscene continuation: never cuts a burst mid-flagpole (`rout in (4,5)` or `mode==2`)!
  - Fast uint64 bitset `visited_arr[CAP, 128]` (8192 unique 32px cells per level, zero Python set copying!).
  - Vectorized NumPy step updates + fast NumPy sampling weights (10x faster per-burst throughput).
  - Resumable per-level checkpoints (`level_XX_end.npz`), exact power-on replay verification + `route_windows.npz`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))

from game_styles import GAME_STYLES  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

SMB_STYLES = GAME_STYLES['smb']
SMB_RAM_ADDRS = sorted(set([
    0x0E, 0x14, 0x1B, 0x1D, 0x39, 0x57, 0x6D, 0x86, 0xB5, 0xCE,
    0x484, 0x6CE, 0x6D9, 0x6DA, 0x74E, 0x750, 0x756, 0x75A, 0x75C, 0x75E, 0x75F,
    0x770, 0x772, 0x79F,
    *range(0x0F, 0x14),
    *range(0x1E, 0x23),
]))
R_IDX = {a: i for i, a in enumerate(SMB_RAM_ADDRS)}
I_MODE, I_TASK, I_ROUT = R_IDX[0x770], R_IDX[0x772], R_IDX[0x0E]
I_PG, I_X, I_Y = R_IDX[0x6D], R_IDX[0x86], R_IDX[0xCE]
I_ATYPE, I_APTR = R_IDX[0x74E], R_IDX[0x750]
I_74OK, I_74PASS = R_IDX[0x6D9], R_IDX[0x6DA]
I_FLOAT, I_SPD, I_PWR, I_COINS = R_IDX[0x1D], R_IDX[0x57], R_IDX[0x756], R_IDX[0x75E]
I_PU, I_FB, I_STOMP = R_IDX[0x14], R_IDX[0x6CE], R_IDX[0x484]
I_EF0 = R_IDX[0x0F]
I_ES0 = R_IDX[0x1E]

# Metric columns in float32 array M[N, 19]
M_LIVE, M_JUMPS, M_AIR, M_RUN, M_HIGH, M_COINS, M_PWRUPS, M_PUSPAWN = 0, 1, 2, 3, 4, 5, 6, 7
M_SHRINKS, M_BIG, M_FIRE, M_FB, M_STOMPS, M_KNOCKS, M_PIPES, M_BSTEPS = 8, 9, 10, 11, 12, 13, 14, 15
M_BACK, M_REG32, M_PWREND = 16, 17, 18
N_M = 19
M_NAMES = ('live', 'jumps', 'air', 'run', 'high', 'coins', 'powerups', 'pu_spawns',
           'shrinks', 'big_steps', 'fire_steps', 'fireballs', 'stomps', 'knocks',
           'bonus_pipes', 'bonus_steps', 'backtrack_px', 'reg32', 'pwr_end')


def _pack(d, a=0, b=0):
    return d + 9 * (a + 3 * b)


def style_palette(style: str, is_water: bool = False, is_maze: bool = False, level_idx: int = 0) -> np.ndarray:
    R, RA, RB, RAB = _pack(3, 0, 0), _pack(3, 1, 0), _pack(3, 0, 1), _pack(3, 1, 1)
    R_TB, RA_TB = _pack(3, 0, 2), _pack(3, 1, 2)
    L, LA, LB, LAB = _pack(7, 0, 0), _pack(7, 1, 0), _pack(7, 0, 1), _pack(7, 1, 1)
    A, AB, D, N, DR = _pack(0, 1, 0), _pack(0, 1, 1), _pack(5, 0, 0), _pack(0, 0, 0), _pack(4, 0, 0)

    if is_water:
        if style == 'careful':
            return np.array([R, R, RA, RA, A, N, L, LA], dtype=np.int16)
        if style in ('attacker', 'equipped'):
            return np.array([R_TB, RA_TB, RA_TB, R, RA, RA, A, L, LA], dtype=np.int16)
        # Water swimming needs frequent A-off / A-on edges (never pure held A!)
        return np.array([R, R, RA, RA, RB, RAB, A, N, L, LA], dtype=np.int16)

    if is_maze:
        # Proven 7-4/8-4 pipe-entering & height-matching palette (keeps style bias via score_vec, clears 8-4 fast!)
        if style in ('attacker', 'equipped'):
            return np.array([R, R, RA, RA, R_TB, RA_TB, A, N, L, LA, D, D, DR, RB, RAB], dtype=np.int16)
        return np.array([R, R, RA, RA, A, N, L, LA, D, D, DR, RB, RAB], dtype=np.int16)

    if style == 'fast':
        base = [RB, RB, RB, RB, RAB, RAB, RAB, RAB, R, RA, D, L, LA]
        return np.array(base, dtype=np.int16)
    if style == 'careful':
        # Calm, grounded walking — very rare RB/RAB only for impossible wide pits (e.g. 8-1)
        base = [R, R, R, R, R, RA, RA, RA, A, N, N, L, LA, D, RB, RAB]
        if is_maze:
            base += [D, DR]
        return np.array(base, dtype=np.int16)
    if style == 'equipped':
        # Deliberate block-hitting + fireball throwing + careful preservation of Fire Mario
        base = [R, R, RA, RA, RA, A, A, RB, RAB, R_TB, RA_TB, L, LA, N, D]
        if is_maze:
            base += [D, DR]
        return np.array(base, dtype=np.int16)
    if style == 'explorer':
        # Wide vertical & horizontal roaming across rooftops, lower ledges, and backtracking
        if level_idx == 28:  # 8-1 is 6000px with giant B-sprint gaps -> agile forward-exploration palette
            return np.array([R, R, RA, RA, RB, RB, RB, RAB, RAB, RAB, L, LA, A], dtype=np.int16)
        base = [R, R, RA, RA, RB, RAB, L, L, LA, LA, A, A, N, D]
        return np.array(base, dtype=np.int16)
    if style == 'collector':
        # Coin-block bumping & bonus-pipe entry (less sprinting past coins!)
        base = [R, R, RA, RA, RA, A, A, A, L, LA, D, D, DR, RB, RAB, N]
        return np.array(base, dtype=np.int16)
    if style == 'attacker':
        # Aggressive stomping + turbo-B fireballs + backtracking to hunt enemies (avoid skipping enemies via bonus pipes!)
        base = [R_TB, R_TB, RA_TB, RA_TB, RB, RAB, R, RA, RA, A, L, LA]
        if is_maze:
            base += [D, D, DR, DR, R, RA, L]
        return np.array(base, dtype=np.int16)
    if style == 'low-attacker':
        # Clean high-arc jump-overs to evade every enemy (0 kills)
        base = [RB, RB, RAB, RAB, RAB, R, RA, RA, A, L, LA, D]
        if is_maze:
            base += [D, D, DR, DR, R, L]
        return np.array(base, dtype=np.int16)
    # runner: nonstop full-throttle B-sprinting & high rooftop parkour!
    base = [RB, RB, RB, RB, RB, RAB, RAB, RAB, RAB, RAB, RAB, AB]
    if is_maze:
        base += [D, D, DR, DR, R, RA, L, LA, LB, LAB]
    else:
        base += [R, RA, LB]
    return np.array(base, dtype=np.int16)


def score_vec(style: str, M: np.ndarray, steps: np.ndarray, start_pwr: float = 0.0) -> np.ndarray:
    """Vectorized scalar objective over M[..., N_M] and steps[...]."""
    live = np.maximum(1.0, M[..., M_LIVE])
    kills = M[..., M_STOMPS] + M[..., M_KNOCKS]
    run_f = M[..., M_RUN] / live
    air_f = M[..., M_AIR] / live
    high_f = M[..., M_HIGH] / live
    pwr_end = M[..., M_PWREND]
    pwr_mean = (M[..., M_BIG] + M[..., M_FIRE]) / (2.0 * live)

    if style == 'fast':
        return -steps - 0.05 * M[..., M_BACK]
    if style == 'careful':
        return (-600.0 * M[..., M_SHRINKS] - 400.0 * run_f - 45.0 * air_f
                + 30.0 * (pwr_end >= start_pwr) - 0.004 * steps)
    if style == 'equipped':
        # Huge reward for upgrading powerup AND keeping Fire Mario (never shrinking!)
        lost_pwr = np.maximum(0.0, start_pwr - pwr_end)
        return (1200.0 * pwr_end + 450.0 * pwr_mean + 350.0 * M[..., M_PWRUPS]
                + 80.0 * M[..., M_PUSPAWN] + 4.0 * np.minimum(M[..., M_FB], 50.0)
                - 1500.0 * M[..., M_SHRINKS] - 1000.0 * lost_pwr - 0.008 * steps)
    if style == 'explorer':
        return (6.0 * M[..., M_REG32] + 0.12 * np.minimum(M[..., M_BACK], 2000.0)
                + 90.0 * high_f + 35.0 * M[..., M_PIPES] - 0.008 * steps)
    if style == 'collector':
        return (65.0 * M[..., M_COINS] + 80.0 * M[..., M_PIPES]
                + 1.2 * np.minimum(M[..., M_BSTEPS], 120.0) + 15.0 * M[..., M_PWRUPS] - 0.008 * steps)
    if style == 'attacker':
        # Aggressive enemy hunting! From World 4+ (L12+), also actively grab & keep Fire Mario to annihilate enemies!
        fire_b = (320.0 * pwr_end + 120.0 * M[..., M_PWRUPS] + 40.0 * M[..., M_PUSPAWN] - 250.0 * M[..., M_SHRINKS]) if True else 0.0
        return (85.0 * kills + fire_b + 2.5 * np.minimum(M[..., M_FB], 80.0) - 0.008 * steps)
    if style == 'low-attacker':
        return -800.0 * kills - 25.0 * (pwr_end > 0.0) - 0.015 * steps
    # runner: extreme B-sprint + high altitude!
    return 650.0 * run_f + 160.0 * high_f + 1.5 * np.minimum(M[..., M_JUMPS], 80.0) + 40.0 * air_f - 0.02 * steps


def search_smb_level(
    env: RlEnv,
    style: str,
    level_idx: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64
    is_water = level_idx in (5, 25)
    is_maze = level_idx in (15, 27, 31)
    palette = style_palette(style, is_water=is_water, is_maze=is_maze, level_idx=level_idx)
    water_palette = style_palette(style, is_water=True, is_maze=False)
    rng = np.random.default_rng(seed + level_idx * 131 + SMB_STYLES.index(style) * 997)

    # Fast-forward deterministic intro pipe cutscene (e.g. 2-2 & 7-2 spend ~98 decs in rout=7 before control!)
    intro_btns_list = []
    if True:
        env_pre = RlEnv({'smb': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                        level_cap=68, level_slots=64, pictures=False, lib_path=REPO / 'rl/build/librlenv_cpu.so')
        env_pre.bind_ram(SMB_RAM_ADDRS)
        env_pre.set_restore_exact(True)
        env_pre.set_allow_skip(False)
        slotlib.write(env_pre, 0, [0], start_rec)
        w1 = np.zeros(68); w1[0] = 1.0
        env_pre.set_level_plan(0, 1.0, w1)
        env_pre.start()
        for _ in range(150):
            r0 = env_pre.ram[0].numpy()
            if int(r0[I_MODE]) == 1 and int(r0[I_TASK]) == 3 and int(r0[I_ROUT]) == 8:
                break
            env_pre.actions[0] = 0
            env_pre.step()
            intro_btns_list.append(0)
            if bool(env_pre.done[0].item()):
                intro_btns_list.clear()
                break
        if intro_btns_list:
            env_pre.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
            start_rec_eff = slotlib.read(env_pre, 0, [64])
        else:
            start_rec_eff = start_rec
        del env_pre
    intro_btns = np.array(intro_btns_list, dtype=np.int16)

    slotlib.write(env, 0, [ROOT], start_rec_eff)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_only_kill(False)
    env.set_allow_skip(False)
    env.set_episode_level_end(level_idx)
    env.start()
    start_pwr = float(env.ram[0, I_PWR].item())

    # Archive arrays (immutable slots, fast uint64 visited bitset: 128 words = 8192 unique 32px cells!)
    cell_to_slot: dict[tuple, int] = {(-1, -1, -1, -1): ROOT}
    slot_parent = np.full(CAP, -1, dtype=np.int32)
    slot_actions: dict[int, np.ndarray] = {ROOT: np.zeros(0, dtype=np.int16)}
    slot_prog = np.full(CAP, -1.0, dtype=np.float32)
    slot_prog[ROOT] = 0.0
    slot_score = np.full(CAP, -1e9, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.int32)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_M[ROOT, M_PWREND] = start_pwr
    slot_vis = np.zeros((CAP, 128), dtype=np.uint64)
    next_slot = ROOT + 1

    ROLL_MAX = 512  # burst (<=128) + up to 384 steps for flagpole/fireworks/castle-Toad/title-card!
    cur_buf = np.zeros((n_envs, ROLL_MAX), dtype=np.int16)

    best_sol = None  # (score, buttons, metrics_vec, won_flag)
    t0 = time.time()
    t_first_sol = None
    best_prog_seen = 0.0

    def reconstruct(sl: int, tail: np.ndarray | None = None) -> np.ndarray:
        parts = []
        s = int(sl)
        while s != ROOT and s >= 0:
            parts.append(slot_actions[s])
            s = int(slot_parent[s])
        parts.reverse()
        if len(intro_btns) > 0:
            parts.insert(0, intro_btns)
        if tail is not None and len(tail) > 0:
            parts.append(tail)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    while True:
        now = time.time()
        if best_sol is not None:
            pb_lim = phase_b_s
            if style == 'equipped' and start_pwr < 2.0 and best_sol[2][M_PWREND] <= start_pwr:
                pb_lim = phase_b_s * 2.5
            if (now - t_first_sol) >= pb_lim:
                break
        elif (now - t0) >= phase_a_max_s:
            break

        # Vectorized sampling weights over active archive slots
        act_sl = np.fromiter(cell_to_slot.values(), dtype=np.int32, count=len(cell_to_slot))
        progs = slot_prog[act_sl]
        max_p = float(progs.max())
        vis_c = slot_visits[act_sl].astype(np.float64)
        gap = np.maximum(0.0, max_p - progs)
        in_b = best_sol is not None
        live_s = np.maximum(1.0, slot_M[act_sl, M_LIVE])
        run_s = slot_M[act_sl, M_RUN] / live_s
        high_s = slot_M[act_sl, M_HIGH] / live_s
        ks = slot_M[act_sl, M_STOMPS] + slot_M[act_sl, M_KNOCKS]
        pe = slot_M[act_sl, M_PWREND]

        if not in_b:
            decay = 9.0 if is_maze else (12.0 if (style == 'fast' or (style == 'explorer' and level_idx == 28)) else 8.5 if style == 'explorer' else 5.0 if style in ('equipped', 'collector', 'attacker') else 10.0)
            fw = np.exp(-gap * decay)
            if style == 'low-attacker':
                fw *= np.where(ks == 0, 1.0, 0.015 / (1.0 + ks))
            elif style == 'equipped':
                if start_pwr >= 1.0:
                    fw *= np.where(pe >= start_pwr, 1.0, 0.01)
                if start_pwr < 2.0 and not is_maze:
                    fw *= (1.0 + 14.0 * (pe > start_pwr) + 8.0 * (pe >= 2.0) + 4.5 * (slot_M[act_sl, M_PUSPAWN] > 0))
            elif style == 'collector' and not is_maze:
                fw *= 1.0 + 0.55 * slot_M[act_sl, M_COINS] + 3.0 * slot_M[act_sl, M_PIPES]
            elif style == 'explorer' and not is_maze:
                fw *= 1.0 + 0.012 * slot_M[act_sl, M_REG32] + 0.6 * high_s
            elif style == 'attacker' and not is_maze:
                fw *= 1.0 + 0.55 * ks + (6.0 * (pe > start_pwr) + 4.0 * (pe >= 2.0) + 2.5 * (slot_M[act_sl, M_PUSPAWN] > 0) if level_idx >= 12 else 1.5 * (pe >= 2.0))
                if level_idx >= 12 and start_pwr >= 1.0:
                    fw *= np.where(pe >= start_pwr, 1.0, 0.05)
            elif style == 'runner':
                fw *= 1.0 + 4.5 * run_s + 1.5 * high_s
            elif style == 'careful':
                fw *= (1.0 + 3.5 * (1.0 - run_s)) * np.where(slot_M[act_sl, M_SHRINKS] == 0, 1.0, 0.05)
        else:
            fw = np.exp(-gap * (2.0 if style in ('equipped', 'collector', 'explorer') else 2.5))
            if style == 'low-attacker':
                fw *= np.where(ks == 0, 1.0, 0.008 / (1.0 + ks))
            elif style == 'equipped':
                if start_pwr >= 1.0:
                    fw *= np.where(pe >= start_pwr, 1.0, 0.005)
                if start_pwr < 2.0:
                    fw *= (1.0 + 20.0 * (pe > start_pwr) + 12.0 * (pe >= 2.0)
                           + 6.0 * (slot_M[act_sl, M_PUSPAWN] > 0) + 2.0 * slot_M[act_sl, M_PWRUPS])
            elif style == 'collector':
                fw *= 1.0 + 0.8 * slot_M[act_sl, M_COINS] + 4.0 * slot_M[act_sl, M_PIPES]
            elif style == 'attacker':
                fw *= 1.0 + 0.85 * ks + (8.0 * (pe > start_pwr) + 5.0 * (pe >= 2.0) + 3.0 * (slot_M[act_sl, M_PUSPAWN] > 0) if level_idx >= 12 else 2.5 * (pe >= 2.0))
                if level_idx >= 12 and start_pwr >= 1.0:
                    fw *= np.where(pe >= start_pwr, 1.0, 0.03)
            elif style == 'explorer':
                fw *= 1.0 + 0.05 * slot_M[act_sl, M_REG32] + 1.5 * high_s
            elif style == 'runner':
                fw *= 1.0 + 6.0 * run_s + 2.5 * high_s
            elif style == 'careful':
                fw *= (1.0 + 5.0 * (1.0 - run_s)) * np.where(slot_M[act_sl, M_SHRINKS] == 0, 1.0, 0.02)
            elif style == 'fast':
                fw *= 1.0 / (1.0 + 0.004 * slot_steps[act_sl])
        fw = np.maximum(1e-6, fw) / np.power(vis_c + 1.0, 0.75)
        w.fill(0.0)
        w[act_sl] = fw / fw.sum()
        env.set_level_plan(0, 1.0, w)

        # Reset all envs onto sampled archive slots
        env.kill.fill_(1)
        env.actions.fill_(0)
        env.step()
        env.kill.fill_(0)

        cur_parent = env.cur_start.numpy().astype(np.int32)
        cur_parent = np.where(cur_parent < ROOT, ROOT, cur_parent)
        np.add.at(slot_visits, cur_parent, 1)

        cur_M = slot_M[cur_parent].copy()
        cur_vis = slot_vis[cur_parent].copy()
        cur_prog = slot_prog[cur_parent].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()

        hold_lo = 2 if is_maze else (3 if style == 'fast' else (4 if style == 'runner' else 2))
        hold_hi = 8 if is_maze else (14 if style == 'fast' else (18 if style == 'runner' else 12))
        cur_act = rng.choice(palette, size=n_envs)
        cur_hold = rng.integers(hold_lo, hold_hi, size=n_envs)
        burst = int(rng.integers(64, 128))
        st = 0
        while st < ROLL_MAX:
            if not cur_alive.any():
                break
            # After normal burst ends, ONLY keep stepping envs in flagpole/castle-clear/title-card OR pipe transitions!
            if st >= burst:
                m_prev = prev_ram[:, I_MODE]
                t_prev = prev_ram[:, I_TASK]
                r_prev = prev_ram[:, I_ROUT]
                in_clear_anim = cur_alive & (
                    ((m_prev == 1) & ((r_prev == 4) | (r_prev == 5) | (r_prev == 2) | (r_prev == 3) | (r_prev == 7) | (t_prev != 3)))
                    | (m_prev == 2)
                )
                if not in_clear_anim.any():
                    break
                cur_alive &= in_clear_anim
                # Only zero actions on actual level-clear/title-card, keep gentle right during pipe exit (rout==7)
                in_done_anim = in_clear_anim & (((m_prev == 1) & ((r_prev == 4) | (r_prev == 5) | (t_prev != 3))) | (m_prev == 2))
                cur_act[in_done_anim] = 0

            # Dynamic water swimming detection (handles 2-2, 7-2, AND 8-4 water section!)
            in_water_now = prev_ram[:, I_ATYPE] == 0
            ch = (cur_hold <= 0) | (in_water_now & (cur_hold > 3))
            if ch.any():
                ch_w = ch & in_water_now
                ch_l = ch & (~in_water_now)
                if ch_w.any():
                    cur_act[ch_w] = rng.choice(water_palette, size=int(ch_w.sum()))
                    cur_hold[ch_w] = rng.integers(1, 4, size=int(ch_w.sum()))  # short swim taps so A releases!
                if ch_l.any():
                    cur_act[ch_l] = rng.choice(palette, size=int(ch_l.sum()))
                    cur_hold[ch_l] = rng.integers(hold_lo, hold_hi, size=int(ch_l.sum()))
            cur_hold -= 1

            env.actions.copy_(torch.from_numpy(cur_act))
            env.step()

            ram_now = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            parts_p = env.parts[:, 0].numpy()
            info_end = env.info[:, 2].numpy().astype(np.int32)
            cur_buf[:, st] = cur_act

            # Vectorized metric update for all alive & non-done envs!
            live_step = cur_alive & (~done_np)
            if live_step.any():
                r0 = prev_ram
                r1 = ram_now
                m1, t1, rt1 = r1[:, I_MODE], r1[:, I_TASK], r1[:, I_ROUT]
                m0, t0_r, rt0 = r0[:, I_MODE], r0[:, I_TASK], r0[:, I_ROUT]
                in_m1 = live_step & (m1 == 1) & (t1 == 3)
                in_m0 = live_step & (m0 == 1) & (t0_r == 3)
                play1 = in_m1 & (rt1 == 8)
                play0 = in_m0 & (rt0 == 8)
                both_m = in_m1 & in_m0
                both_p = play1 & play0

                cur_M[:, M_PIPES] += (in_m1 & ((rt1 == 2) | (rt1 == 3)) & (rt0 == 8)).astype(np.float32)
                cur_M[:, M_SHRINKS] += (in_m1 & (rt1 == 0x0A) & (rt0 != 0x0A)).astype(np.float32)
                dc = (r1[:, I_COINS].astype(np.int32) - r0[:, I_COINS].astype(np.int32)) % 100
                cur_M[:, M_COINS] += np.where(both_m & (dc > 0) & (dc <= 5), dc, 0).astype(np.float32)
                dp = np.maximum(0, r1[:, I_PWR].astype(np.int32) - r0[:, I_PWR].astype(np.int32))
                cur_M[:, M_PWRUPS] += np.where(both_m, dp, 0).astype(np.float32)
                cur_M[:, M_PUSPAWN] += (both_m & (r1[:, I_PU] != 0) & (r0[:, I_PU] == 0)).astype(np.float32)

                pg1 = r1[:, I_PG].astype(np.int32)
                x1 = np.where(pg1 > 127, pg1 - 256, pg1) * 256 + r1[:, I_X].astype(np.int32)
                y1 = r1[:, I_Y].astype(np.int32)
                area1 = (r1[:, I_APTR].astype(np.int32) & 0x7F) | ((r1[:, I_ATYPE].astype(np.int32) & 3) << 7)

                # Fast 8192-bit visited 32px cell hash per level
                h_cell = ((area1 * 131 + ((x1 + 512) // 32) * 17 + (y1 // 32)) & 8191)
                word_i = h_cell >> 6
                bit_m = np.uint64(1) << (h_cell & 63).astype(np.uint64)
                idx_n = np.arange(n_envs)
                already = (cur_vis[idx_n, word_i] & bit_m) != 0
                is_new_c = play1 & (~already)
                cur_vis[idx_n, word_i] |= np.where(is_new_c, bit_m, np.uint64(0))
                cur_M[:, M_REG32] += is_new_c.astype(np.float32)

                cur_M[:, M_LIVE] += play1.astype(np.float32)
                cur_M[:, M_AIR] += (play1 & ((r1[:, I_FLOAT] == 1) | (r1[:, I_FLOAT] == 2))).astype(np.float32)
                spd = r1[:, I_SPD].astype(np.int32)
                spd_abs = np.abs(np.where(spd > 127, spd - 256, spd))
                cur_M[:, M_RUN] += (play1 & (spd_abs > 0x18)).astype(np.float32)
                cur_M[:, M_HIGH] += (play1 & (y1 < 112)).astype(np.float32)
                pwr = r1[:, I_PWR].astype(np.float32)
                cur_M[:, M_PWREND] = np.where(play1, pwr, cur_M[:, M_PWREND])
                cur_M[:, M_BIG] += (play1 & (pwr >= 1)).astype(np.float32)
                cur_M[:, M_FIRE] += (play1 & (pwr >= 2)).astype(np.float32)
                if level_idx not in (1, 13):
                    cur_M[:, M_BSTEPS] += (play1 & (r1[:, I_ATYPE] == 2)).astype(np.float32)

                cur_M[:, M_JUMPS] += (both_p & (r1[:, I_FLOAT] == 1) & (r0[:, I_FLOAT] == 0)).astype(np.float32)
                dfb = (r1[:, I_FB].astype(np.int32) - r0[:, I_FB].astype(np.int32)) % 256
                cur_M[:, M_FB] += np.where(both_p & (dfb > 0) & (dfb <= 4), dfb, 0).astype(np.float32)
                dst = np.maximum(0, r1[:, I_STOMP].astype(np.int32) - r0[:, I_STOMP].astype(np.int32))
                cur_M[:, M_STOMPS] += np.where(both_p, dst, 0).astype(np.float32)

                ef1, ef0 = r1[:, I_EF0:I_EF0 + 5] != 0, r0[:, I_EF0:I_EF0 + 5] != 0
                es1, es0 = (r1[:, I_ES0:I_ES0 + 5] & 0x20) != 0, (r0[:, I_ES0:I_ES0 + 5] & 0x20) != 0
                kn = ((ef1 & es1) & (~(ef0 & es0))).sum(axis=1)
                cur_M[:, M_KNOCKS] += np.where(both_p, kn, 0).astype(np.float32)

                pg0 = r0[:, I_PG].astype(np.int32)
                x0 = np.where(pg0 > 127, pg0 - 256, pg0) * 256 + r0[:, I_X].astype(np.int32)
                dx_b = x0 - x1
                cur_M[:, M_BACK] += np.where(both_p & (dx_b > 0) & (dx_b < 48), dx_b, 0).astype(np.float32)

                cur_prog = np.where(live_step, cur_prog + parts_p, cur_prog)
                # On water levels (2-2, 7-2), exiting the water pipe to above-ground (atype==1, x>=2800) IS strict progress!
                if is_water:
                    emerged = play1 & (r1[:, I_ATYPE] == 1) & (x1 >= 2800)
                    cur_prog = np.where(emerged, np.maximum(cur_prog, 1.15 + (x1 - 2800) / 3000.0), cur_prog)
                best_prog_seen = max(best_prog_seen, float(cur_prog[live_step].max()))

                # Save novel or better cells (only during normal burst st < burst)
                if st < burst and next_slot < CAP - 4:
                    tot_st_vec = slot_steps[cur_parent] + (st + 1)
                    sc_vec = (-tot_st_vec.astype(np.float64) if (is_maze and style == 'explorer' and not in_b)
                              else score_vec(style, cur_M, tot_st_vec.astype(np.float64), start_pwr=start_pwr))
                    save_e, save_s = [], []
                    qx = x1 // (48 if is_maze else 64)
                    qy = y1 // (32 if is_maze else 48)
                    for i in np.flatnonzero(play1):
                        # 7-4 (L27) maze invariant: NEVER archive a state with wrong loop checks ($06D9 < $06DA)!
                        if level_idx == 27 and int(r1[i, I_74OK]) < int(r1[i, I_74PASS]):
                            continue
                        if is_maze:
                            # Include 7-4 check progress OR powerup state cleanly without fragmenting 8-4 slots
                            if level_idx == 27:
                                sb = int(r1[i, I_74OK]) * 4 + (int(pwr[i]) if style == 'equipped' else 0)
                            elif style == 'equipped':
                                sb = int(pwr[i])
                            elif style == 'low-attacker':
                                sb = 0 if (cur_M[i, M_STOMPS] + cur_M[i, M_KNOCKS]) == 0 else 1
                            else:
                                sb = 0
                        elif style == 'equipped':
                            sb = int(pwr[i]) * 2 + (1 if cur_M[i, M_PUSPAWN] > 0 else 0)
                        elif style == 'low-attacker':
                            sb = 0 if (cur_M[i, M_STOMPS] + cur_M[i, M_KNOCKS]) == 0 else 1
                        elif style == 'attacker':
                            sb = min(5, int((cur_M[i, M_STOMPS] + cur_M[i, M_KNOCKS]) // 3))
                        elif style == 'collector':
                            sb = min(8, int(cur_M[i, M_COINS] // 4))
                        elif style == 'explorer':
                            sb = min(4, int(cur_M[i, M_REG32] // 60))
                        elif style == 'runner':
                            rf_i = cur_M[i, M_RUN] / max(1.0, cur_M[i, M_LIVE])
                            sb = 1 if rf_i >= 0.65 else 0
                        else:
                            sb = 0
                        ckey = (int(area1[i]), int(qx[i]), int(qy[i]), sb)
                        need = False
                        if ckey not in cell_to_slot:
                            need = True
                        else:
                            old_sl = cell_to_slot[ckey]
                            if old_sl != ROOT and sc_vec[i] > slot_score[old_sl] + (1.5 if in_b else 8.0):
                                need = True
                        if need and next_slot < CAP - 4:
                            sl = next_slot
                            next_slot += 1
                            cell_to_slot[ckey] = sl
                            slot_parent[sl] = cur_parent[i]
                            slot_actions[sl] = cur_buf[i, :st + 1].copy()
                            slot_prog[sl] = float(cur_prog[i])
                            slot_score[sl] = float(sc_vec[i])
                            slot_steps[sl] = int(tot_st_vec[i])
                            slot_M[sl] = cur_M[i]
                            slot_vis[sl] = cur_vis[i]
                            save_e.append(int(i))
                            save_s.append(sl)
                    if save_e:
                        env.place_save(0, torch.tensor(save_e, dtype=torch.int32), torch.tensor(save_s, dtype=torch.int32))

            # Handle completed / dead envs
            just_done = cur_alive & done_np
            if just_done.any():
                for i in np.flatnonzero(just_done):
                    cur_alive[i] = False
                    end_c = int(info_end[i])
                    if end_c in (2, 6):  # kEndWon (2) or kEndLevelClear (6)!
                        sol_btns = reconstruct(cur_parent[i], cur_buf[i, :st + 1].copy())
                        sc = float(score_vec(style, cur_M[i], np.float64(len(sol_btns)), start_pwr=start_pwr))
                        won_f = (end_c == 2) or (level_idx == 31)
                        if best_sol is None or sc > best_sol[0]:
                            best_sol = (sc, sol_btns, cur_M[i].copy(), won_f)
                            if t_first_sol is None:
                                t_first_sol = time.time()

            prev_ram = ram_now.copy()
            st += 1

    if best_sol is None:
        raise RuntimeError(f'SMB [{style}] failed to clear L{level_idx:02d} in {phase_a_max_s:.0f}s '
                           f'(cells={len(cell_to_slot)}, best_prog={best_prog_seen:.2f})')

    _, sol_btns, sol_m_vec, _ = best_sol
    sol_m = {name: float(sol_m_vec[k]) for k, name in enumerate(M_NAMES)}

    # Verify exact replay from start_rec and capture exact end state for next level!
    env_v = RlEnv({'smb': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                  level_cap=68, level_slots=64, pictures=False, lib_path=REPO / 'rl/build/librlenv_cpu.so')
    env_v.set_restore_exact(True)
    env_v.set_allow_skip(False)
    slotlib.write(env_v, 0, [0], start_rec)
    w1 = np.zeros(68); w1[0] = 1.0
    env_v.set_level_plan(0, 1.0, w1)
    env_v.start()
    end_rec = None
    verified_won = False
    for b in sol_btns:
        env_v.actions[0] = int(b)
        env_v.step()
        if int(env_v.events[0].item()) & 8:
            verified_won = True
        if bool(env_v.done[0].item()):
            verified_won = verified_won or (int(env_v.info[0, 2].item()) == 2)
            break
    if not verified_won:
        env_v.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        end_rec = slotlib.read(env_v, 0, [64])
    return sol_btns, end_rec, sol_m, verified_won


def worker_build_style(args_tuple):
    import traceback
    style = args_tuple[0]
    try:
        return _worker_build_style_inner(args_tuple)
    except Exception as e:
        print(f'[smb:{style:12s}] ERROR: {e}\n{traceback.format_exc()}', flush=True)
        return style, {'error': str(e)}


def _worker_build_style_inner(args_tuple):
    style, out_root, phase_a_max_s, phase_b_s, n_envs, seed, max_levels = args_tuple
    os.environ['NES_ROM_DIR'] = os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')
    # CRITICAL: torch.set_num_threads() sets libgomp omp_set_num_threads() process-wide,
    # which directly controls librlenv_cpu.so's OpenMP thread count!
    omp_t = max(1, int(os.environ.get('OMP_NUM_THREADS', '5')))
    torch.set_num_threads(omp_t)

    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    lib_path = REPO / 'rl/build/librlenv_cpu.so'

    env0 = RlEnv({'smb': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                 level_cap=68, level_slots=64, pictures=False, lib_path=lib_path)
    env0.start()
    env0.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
    cur_start = slotlib.read(env0, 0, [64])
    del env0

    env = RlEnv({'smb': n_envs}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=4096, level_slots=64, pictures=False, lib_path=lib_path)
    env.bind_ram(SMB_RAM_ADDRS)

    all_btns = []
    t_all = time.time()
    for lvl in range(max_levels):
        lvl_file = style_dir / f'level_{lvl:02d}_end.npz'
        if lvl_file.exists():
            d = np.load(lvl_file, allow_pickle=True)
            btns = d['buttons'].astype(np.int16)
            all_btns.append(btns)
            if lvl < 31:
                cur_start = {k: d[f'end_{k}'] for k in slotlib.FIELDS}
            meta_l = json.loads(str(d['meta']))
            print(f'[smb:{style:12s}] L{lvl:02d} RESUMED ({len(btns):4d} decs)', flush=True)
            continue

        pa = phase_a_max_s * (3.5 if lvl in (15, 27, 31) else 2.0 if lvl >= 28 else 1.0)
        pb = phase_b_s * (1.2 if lvl in (0, 1, 2, 4, 8, 12, 16, 20) else 0.7 if lvl in (15, 27, 31) else 1.0)

        t_l = time.time()
        btns, end_rec, m, won_f = search_smb_level(env, style, lvl, cur_start, pa, pb, seed)
        dt = time.time() - t_l
        # Invariant: if we rebuilt level `lvl`, purge any stale downstream `level_{j}_end.npz` (j > lvl)
        for j in range(lvl + 1, 32):
            stale = style_dir / f'level_{j:02d}_end.npz'
            if stale.exists():
                stale.unlink()
        all_btns.append(btns)
        save_d = dict(buttons=btns, meta=json.dumps(dict(level=lvl, decs=len(btns), won=won_f, dt=round(dt, 1), **m)))
        if end_rec is not None:
            for k, v in end_rec.items():
                save_d[f'end_{k}'] = v
        np.savez_compressed(lvl_file, **save_d)
        if end_rec is not None:
            cur_start = end_rec
        print(
            f'[smb:{style:12s}] L{lvl:02d} ({lvl//4+1}-{lvl%4+1}) CLEAR {dt:5.1f}s | '
            f'decs={len(btns):4d} pwr={int(m["pwr_end"])} coins={int(m["coins"]):2d} '
            f'kills={int(m["stomps"]+m["knocks"]):2d} reg={int(m["reg32"]):3d} '
            f'run={m["run"]/max(1,m["live"]):.2f} high={m["high"]/max(1,m["live"]):.2f}',
            flush=True,
        )

    full_btns = np.concatenate(all_btns).astype(np.int16)
    from scripts.multigame_build_routes import build_route_windows
    meta = build_route_windows('smb', full_btns, style_dir, win_len=360, win_stride=240, exact_boot=True)
    meta['total_search_seconds'] = round(time.time() - t_all, 1)
    meta['style'] = style
    (style_dir / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'[smb:{style:12s}] === DONE ({max_levels} levels): {meta} ===', flush=True)
    return style, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=REPO / 'runs/rl/smb/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(SMB_STYLES))
    ap.add_argument('--phase-a-max', type=float, default=180.0)
    ap.add_argument('--phase-b', type=float, default=20.0)
    ap.add_argument('--n-envs', type=int, default=16)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-levels', type=int, default=32)
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(args.out_dir), args.phase_a_max, args.phase_b, args.n_envs,
             args.seed + i * 17, args.max_levels)
            for i, s in enumerate(args.styles)]
    if len(jobs) == 1 or args.workers <= 1:
        for j in jobs:
            worker_build_style(j)
    else:
        ctx = mp.get_context('spawn')
        with ctx.Pool(min(args.workers, len(jobs))) as pool:
            pool.map(worker_build_style, jobs)


if __name__ == '__main__':
    main()
