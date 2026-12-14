#!/usr/bin/env python3
"""Hudson's Adventure Island (NES, 32 Rounds 1-1 .. 8-4 -> Evil Witch Doctor Ending)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Half-Screen + Boss-Hit Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast         : Speedrunner (minimum total decisions across all 32 rounds)
  1. careful      : Vitality guardian (maximizes vitality_mean and minimizes deaths)
  2. collector    : Fruit hoarder (maximizes food_eaten across all 32 rounds)
  3. attacker     : Axe storm (maximizes axes_thrown across all 32 rounds)
  4. low-attacker : Minimalist thrower (minimizes axes_thrown — only throws on bosses!)
  5. jumper       : Sky acrobat (maximizes air_frac, $0079 != 0)
  6. grounded     : Low-profile runner (minimizes air_frac, $0079 == 0)
  7. explorer     : Screen sweeper (maximizes backtrack_px, $0584 decreasing)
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

AI_STYLES = GAME_STYLES['adventureisland']
N_ROUNDS = 32

AI_RAM_ADDRS = (
    [0x00, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3F, 0x40, 0x43, 0x44, 0x46, 0x6D, 0x76, 0x79, 0x7A, 0x91, 0x584, 0x5C4, 0x671]
    + [0x561, 0x562, 0x563, 0x571, 0x572, 0x573, 0x5E1, 0x5E2, 0x5E3]
)
R_IDX = {a: i for i, a in enumerate(AI_RAM_ADDRS)}
(
    I_SCR, I_AREA, I_ROUND, I_CKPT, I_PAGE, I_HALF, I_LIVES, I_D0, I_D1, I_BUSY, I_WIN,
    I_AXE, I_VIT, I_AIR, I_GOAL, I_BSTATE, I_X, I_Y, I_BHITS,
) = [R_IDX[a] for a in [0x00, 0x37, 0x38, 0x39, 0x3A, 0x3B, 0x3F, 0x40, 0x43, 0x44, 0x46, 0x6D, 0x76, 0x79, 0x7A, 0x91, 0x584, 0x5C4, 0x671]]
I_A56 = [R_IDX[0x561], R_IDX[0x562], R_IDX[0x563]]
I_A57 = [R_IDX[0x571], R_IDX[0x572], R_IDX[0x573]]
I_A5E = [R_IDX[0x5E1], R_IDX[0x5E2], R_IDX[0x5E3]]

M_LIVE, M_VIT, M_FOOD, M_AXES, M_AIR, M_JUMPS, M_BACK, M_DEATHS, M_LIVES = range(9)
N_M = 9


def make_palettes(style: str):
    """3 specialist palettes (3 x 24): 0=fwd, 1=style, 2=boss."""
    # 3 specialist palettes (4 x 24): 0=fwd, 1=style, 2=boss, 3=elevator/runway/platforming
    p_plat = np.array([0, 0, 0, 0, 7, 7, 34, 34, 30, 30, 30, 39, 39, 39, 39, 39, 12, 12, 3, 9, 36, 16, 43, 0], dtype=np.int16)
    p_boss = np.array([39, 39, 36, 36, 30, 30, 27, 27, 12, 9, 3, 7, 34, 43, 39, 36, 30, 27, 12, 16, 39, 36, 30, 0], dtype=np.int16)

    if style == 'fast':
        p0 = np.array([30, 30, 30, 30, 39, 39, 39, 39, 30, 30, 39, 39, 3, 12, 30, 39, 30, 30, 39, 39, 30, 39, 12, 3], dtype=np.int16)
        p1 = np.array([30, 30, 39, 39, 3, 12, 30, 39, 7, 7, 16, 0, 0, 30, 39, 9, 30, 39, 3, 12, 30, 39, 7, 0], dtype=np.int16)
    elif style == 'attacker':
        p0 = np.array([30, 30, 39, 39, 27, 36, 30, 39, 30, 39, 27, 36, 30, 39, 30, 39, 27, 36, 30, 39, 30, 39, 34, 43], dtype=np.int16)
        p1 = p0.copy()
    elif style == 'low-attacker':
        # Zero B button on normal rounds (never throws axes!)
        p0 = np.array([3, 3, 3, 3, 12, 12, 12, 12, 3, 3, 12, 12, 9, 9, 7, 16, 3, 12, 3, 12, 3, 12, 0, 9], dtype=np.int16)
        p1 = np.array([3, 3, 12, 12, 3, 12, 9, 7, 16, 3, 12, 3, 12, 9, 0, 3, 12, 3, 12, 7, 16, 3, 12, 3], dtype=np.int16)
    elif style == 'jumper':
        p0 = np.array([12, 12, 39, 39, 39, 12, 12, 39, 9, 9, 36, 12, 39, 12, 39, 16, 43, 9, 12, 39, 12, 39, 3, 30], dtype=np.int16)
        p1 = np.array([12, 39, 9, 36, 12, 39, 16, 43, 9, 12, 39, 12, 39, 9, 36, 12, 39, 16, 43, 12, 39, 9, 12, 39], dtype=np.int16)
    elif style == 'grounded':
        # Mostly grounded running/walking — jumps only rarely to clear pits!
        p0 = np.array([30, 30, 30, 30, 3, 3, 3, 3, 30, 30, 3, 3, 30, 3, 30, 3, 12, 39, 30, 3, 30, 3, 7, 0], dtype=np.int16)
        p1 = np.array([30, 30, 30, 3, 3, 3, 30, 3, 30, 3, 30, 3, 30, 3, 12, 39, 30, 3, 30, 3, 30, 3, 12, 39], dtype=np.int16)
    elif style == 'explorer':
        p0 = np.array([3, 3, 12, 12, 7, 7, 16, 16, 3, 12, 7, 16, 30, 39, 34, 43, 7, 7, 3, 12, 7, 16, 9, 0], dtype=np.int16)
        p1 = np.array([7, 7, 7, 16, 16, 3, 3, 12, 12, 7, 7, 16, 3, 12, 30, 39, 7, 16, 3, 12, 7, 16, 9, 3], dtype=np.int16)
    else:  # careful, collector
        p0 = np.array([3, 3, 30, 30, 12, 12, 39, 39, 3, 12, 30, 39, 9, 3, 12, 30, 39, 7, 16, 3, 12, 30, 39, 0], dtype=np.int16)
        p1 = np.array([3, 12, 30, 39, 3, 12, 30, 39, 9, 7, 16, 3, 12, 30, 39, 27, 36, 3, 12, 30, 39, 9, 3, 12], dtype=np.int16)
    return np.stack([p0, p1, p_boss, p_plat], axis=0)


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    vit_mean = float(M[M_VIT]) / live
    food = float(M[M_FOOD])
    axes = float(M[M_AXES])
    air_f = float(M[M_AIR]) / live
    jumps = float(M[M_JUMPS])
    back = float(M[M_BACK])
    deaths = float(M[M_DEATHS])
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) - 5.0 * food + 40.0 * min(lives_end, 4.0)
    if style == 'careful':
        return 12000.0 * vit_mean - 8000.0 * deaths + 60.0 * food - 0.08 * float(steps) + 50.0 * min(lives_end, 5.0)
    if style == 'collector':
        return 250.0 * food - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'attacker':
        return 120.0 * axes - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'low-attacker':
        return -300.0 * axes - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'jumper':
        return 14000.0 * air_f + 2.0 * float(M[M_AIR]) + 6.0 * jumps - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'grounded':
        return -14000.0 * air_f - 2.0 * float(M[M_AIR]) - 8.0 * jumps - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'explorer':
        return 4.0 * back + 20.0 * food - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_ord: int, lib_path: Path) -> tuple[np.ndarray, dict]:
    """Wait through ROUND BONUS screen until next round (area*4 + round == next_ord) is live."""
    e1 = RlEnv(
        {'adventureisland': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(AI_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False)
    e1.set_attempts(1 << 30, kill=True); e1.set_attempt_through(True); e1.set_only_kill(True); e1.set_episode_level_end(-1)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.start()

    acts: list[int] = []
    for _ in range(900):
        r = e1.ram[0].numpy()
        ord_c = int(r[I_AREA]) * 4 + int(r[I_ROUND])
        play = (int(r[I_PAGE]) >= 1) and ((int(r[I_D0]) | int(r[I_D1])) == 0) and (int(r[I_BUSY]) == 0)
        if ord_c == next_ord and play and int(r[I_GOAL]) == 0:
            break
        # After defeating a x-4 boss ($91 >= 4), walk right until the goal/exit trigger activates!
        a_t = 3 if (play and int(r[I_BSTATE]) >= 4 and int(r[I_GOAL]) == 0) else 0
        e1.actions[0] = a_t
        e1.step()
        acts.append(a_t)

    r = e1.ram[0].numpy()
    if int(r[I_AREA]) * 4 + int(r[I_ROUND]) != next_ord:
        raise RuntimeError(f'AI transition failed: got {int(r[I_AREA])}-{int(r[I_ROUND])}, expected ord {next_ord}')
    e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
    out_rec = slotlib.read(e1, 0, [65])
    del e1
    return np.array(acts, dtype=np.int16), out_rec


def search_round(
    env: RlEnv,
    style: str,
    round_ord: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
    seed_trajs: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    is_final = (round_ord == N_ROUNDS - 1)
    is_boss = ((round_ord % 4) == 3)
    area_i, round_i = round_ord // 4, round_ord % 4
    boss_need = 8 + 2 * area_i
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64

    pal_tbl = make_palettes(style)
    team_map = np.array([0, 0, 1, 3], dtype=np.int32)
    team_id = team_map[np.arange(n_envs) % 4]
    hold_lo = np.array([2, 1, 2, 2], dtype=np.int32)
    hold_hi_run = np.array([5, 5, 5, 14], dtype=np.int32)
    hold_hi_jmp = np.array([11, 14, 8, 19], dtype=np.int32)
    rng = np.random.default_rng(seed + round_ord * 313 + AI_STYLES.index(style) * 1009)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True)
    strict_zero_death = (style == 'careful')
    env.set_only_kill(not strict_zero_death)
    env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    h0 = int(r0[I_HALF])
    start_lives = int(r0[I_LIVES])

    # Fine 32px scroll cell key: (fine_x32, bv, axe, bstate, vit//4, air_or_boss_x) so pit lips & springboards never trap!
    f0 = h0 * 4 + ((int(r0[I_SCR]) & 0x7F) // 32)
    cells: dict[tuple[int, int, int, int, int, int], int] = {(f0, 0, int(r0[I_AXE] != 0), 0, int(r0[I_VIT]) // 4, 0): ROOT}
    free_slots: list[int] = list(range(CAP - 16, ROOT, -1))

    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_prog = np.zeros(CAP, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.float64)
    slot_tries = np.zeros(CAP, dtype=np.int32)
    slot_surv20 = np.zeros(CAP, dtype=np.int32)
    slot_b2 = np.zeros(CAP, dtype=bool)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_score = np.full(CAP, -1e12, dtype=np.float64)

    slot_prog[ROOT] = float(h0 * 128) + (4000.0 if (is_boss and int(r0[I_AXE]) != 0) else 0.0)
    slot_M[ROOT, M_LIVES] = float(start_lives)
    slot_score[ROOT] = style_score(style, 0, slot_M[ROOT])

    best_sol = None
    t0 = time.time()
    deadline = t0 + phase_a_max_s
    t_first_sol = None
    last_hb = t0
    ep_iter = 0
    best_p_seen = slot_prog[ROOT]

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

    def sample_vec(sel_idx: np.ndarray, in_boss_now: np.ndarray):
        rows = np.where(in_boss_now, 2, team_id[sel_idx])
        cols = rng.integers(0, 24, size=len(sel_idx))
        acts = pal_tbl[rows, cols]
        lo = hold_lo[rows]
        is_jmp = (acts % 27) >= 9
        hi = np.where(is_jmp, hold_hi_jmp[rows], hold_hi_run[rows])
        hs = lo + (rng.integers(0, 100000, size=len(sel_idx)) % (hi - lo + 1))
        return acts, hs.astype(np.int32)

    pulse_axe = (style == 'attacker')

    # Optional backbone archive pre-seeding: replay completed styles' round trajectories from ROOT
    # and populate `cells` with every surviving checkpoint along the way so Go-Explore starts near the frontier!
    if seed_trajs:
        s_list = [np.asarray(a, dtype=np.int16) for a in seed_trajs if a is not None and len(a) > 0][:n_envs]
        if s_list:
            n_s = len(s_list)
            max_s = max(len(a) for a in s_list)
            mat_s = np.zeros((n_envs, max_s), dtype=np.int16)
            lens_s = np.zeros(n_envs, dtype=np.int32)
            for idx_s, arr_s in enumerate(s_list):
                mat_s[idx_s, :len(arr_s)] = arr_s
                lens_s[idx_s] = len(arr_s)
            w.fill(0.0); w[ROOT] = 1.0
            env.set_level_plan(0, 1.0, w)
            env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)
            s_alive = np.zeros(n_envs, dtype=bool); s_alive[:n_s] = True
            s_steps = np.zeros(n_envs, dtype=np.int32)
            s_b2 = np.zeros(n_envs, dtype=bool)
            s_M = np.zeros((n_envs, N_M), dtype=np.float32)
            s_M[:n_s, M_LIVES] = float(start_lives)
            prev_r = env.ram.numpy().copy()
            for st in range(max_s):
                if not np.any(s_alive):
                    break
                env.actions[:] = torch.from_numpy(mat_s[:, st])
                env.step()
                ram = env.ram.numpy()
                done_np = env.done.numpy().astype(bool)
                ev_np = env.events.numpy()
                ord_c = ram[:, I_AREA].astype(np.int32) * 4 + ram[:, I_ROUND].astype(np.int32)
                half_c = ram[:, I_HALF].astype(np.int32)
                busy_c = ram[:, I_BUSY].astype(np.int32)
                lives_c = ram[:, I_LIVES].astype(np.int32)
                bh_c = ram[:, I_BHITS].astype(np.int32)
                live0 = (prev_r[:, I_PAGE] >= 1) & ((prev_r[:, I_D0] | prev_r[:, I_D1]) == 0) & (prev_r[:, I_BUSY] == 0)
                live1 = (ram[:, I_PAGE] >= 1) & ((ram[:, I_D0] | ram[:, I_D1]) == 0) & (busy_c == 0)
                same = s_alive & (~done_np) & live0 & live1 & (prev_r[:, I_LIVES] == ram[:, I_LIVES])
                air0, air1 = (prev_r[:, I_AIR] != 0), (ram[:, I_AIR] != 0)
                dx_b = prev_r[:, I_X].astype(np.int32) - ram[:, I_X].astype(np.int32)
                vit0, vit1 = prev_r[:, I_VIT].astype(np.int32), ram[:, I_VIT].astype(np.int32)
                food_d = same & ((vit1 - vit0) > 0) & ((vit1 - vit0) < 16)
                axes_d = np.zeros(n_envs, dtype=np.float32)
                for k_i in range(3):
                    act0 = (prev_r[:, I_A56[k_i]] != 0) & (prev_r[:, I_A57[k_i]] == 66)
                    act1 = (ram[:, I_A56[k_i]] != 0) & (ram[:, I_A57[k_i]] == 66)
                    axes_d += (same & act1 & ((~act0) | (ram[:, I_A5E[k_i]] <= prev_r[:, I_A5E[k_i]]))).astype(np.float32)
                died_step = s_alive & live0 & (busy_c == 1)
                s_steps += s_alive.astype(np.int32)
                s_M[:, M_LIVE] += (s_alive & live1).astype(np.float32)
                s_M[:, M_VIT] += (np.clip(vit1, 0, 16).astype(np.float32) / 16.0) * (s_alive & live1).astype(np.float32)
                s_M[:, M_FOOD] += food_d.astype(np.float32)
                s_M[:, M_AXES] += axes_d
                s_M[:, M_AIR] += (same & air1).astype(np.float32)
                s_M[:, M_JUMPS] += (same & air1 & (~air0)).astype(np.float32)
                s_M[:, M_BACK] += np.where(same & (dx_b > 0) & (dx_b < 40), dx_b, 0).astype(np.float32)
                s_M[:, M_DEATHS] += died_step.astype(np.float32)
                s_M[:, M_LIVES] = np.where(s_alive, lives_c.astype(np.float32), s_M[:, M_LIVES])
                game_over = (busy_c == 1) & (lives_c <= 1)
                bad_now = s_alive & (game_over | (strict_zero_death & died_step))
                if is_final:
                    won_now = s_alive & (~bad_now) & (((ev_np & 8) != 0) | (ram[:, I_WIN] != 0))
                else:
                    won_now = s_alive & (~bad_now) & ((ord_c > round_ord) | ((ram[:, I_GOAL] == 1) & (half_c >= 60)))
                if np.any(won_now):
                    for idx in np.flatnonzero(won_now):
                        sc_val = style_score(style, int(s_steps[idx]), s_M[idx])
                        if best_sol is None or sc_val > best_sol[0]:
                            end_rec = None
                            if not is_final:
                                env.place_save(0, torch.tensor([int(idx)], dtype=torch.int32), torch.tensor([CAP - 2], dtype=torch.int32))
                                end_rec = slotlib.read(env, 0, [CAP - 2])
                            best_sol = (sc_val, mat_s[idx, :st + 1].copy(), s_M[idx].copy(), end_rec, is_final)
                            if t_first_sol is None:
                                t_first_sol = time.time()
                    s_alive[won_now] = False
                s_alive &= (~bad_now) & (~done_np) & ((st + 1) < lens_s)
                s_b2 |= (is_boss & (half_c >= 64) & (ram[:, I_BSTATE] == 2))
                if st % 10 == 9 and len(free_slots) > 64:
                    se, ss = [], []
                    for i in np.flatnonzero(s_alive & live1 & (ord_c == round_ord)):
                        yi = int(ram[i, I_Y]); airi = int(ram[i, I_AIR]); hv = int(half_c[i]); vit_i = int(ram[i, I_VIT])
                        b2_i = bool(s_b2[i]); bs_i = int(ram[i, I_BSTATE]) if (is_boss and b2_i) else 0
                        if yi < 16 or yi > 206 or (airi != 0 and yi > 192) or (vit_i == 0 and hv < 62):
                            continue
                        scr_sub = int(ram[i, I_SCR]) & 0x7F
                        fx32 = hv * 4 + (scr_sub // 32)
                        axe_i = 1 if int(ram[i, I_AXE]) != 0 else 0
                        bv = 30 if (is_boss and b2_i and bs_i >= 3) else (int(bh_c[i]) if (is_boss and b2_i and bs_i == 2 and int(bh_c[i]) <= 32) else 0)
                        pv = (
                            float(hv * 256 + scr_sub) + float(int(ram[i, I_X]))
                            + (40.0 if airi == 0 else 0.0)
                            + (-350.0 if (vit_i <= 2 and (hv < 60 or (is_boss and bs_i <= 2))) else 0.0)
                            + (4000.0 if (is_boss and axe_i) else 0.0) + (5000.0 if (is_boss and b2_i) else 0.0)
                            + float(bv * 400 + bs_i * 800) + float(vit_i) * (48.0 if is_boss else 16.0)
                            + float(min(int(lives_c[i]), 3)) * 60.0
                        )
                        if pv > best_p_seen:
                            best_p_seen = pv
                        phase_i = (int(s_steps[i]) // 20) & 3
                        b_sub = (int(ram[i, I_X]) // 24) if (is_boss and (hv >= 63 or bs_i == 2)) else ((yi // 24) * 8 + (0 if airi == 0 else 4) + phase_i)
                        k = (fx32, bv, axe_i, bs_i, vit_i // 4, b_sub)
                        if k not in cells and len(free_slots) > 32:
                            sid = free_slots.pop()
                            cells[k] = sid
                            nid = len(node_parent)
                            node_parent.append(0)
                            node_actions.append(mat_s[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_prog[sid] = pv
                            slot_steps[sid] = int(s_steps[i])
                            slot_idle[sid] = 0
                            slot_b2[sid] = b2_i
                            slot_M[sid] = s_M[i]
                            slot_score[sid] = style_score(style, int(s_steps[i]), s_M[i])
                            se.append(int(i)); ss.append(sid)
                    if se:
                        env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
                prev_r = ram.copy()
            print(f'[ai:{style:12s}] {area_i+1}-{round_i+1} pre-seeded {len(cells)} cells (max_p={best_p_seen:.0f}) from {n_s} backbones', flush=True)

    while True:
        now = time.time()
        if best_sol is not None:
            if (now - t_first_sol) >= phase_b_s:
                break
        elif now >= deadline:
            break

        ep_iter += 1
        sids_k = np.fromiter(cells.values(), dtype=np.int32, count=len(cells))
        progs = slot_prog[sids_k]
        idles = slot_idle[sids_k].astype(np.float64)
        in_b = best_sol is not None

        if (now - last_hb) >= 40.0:
            last_hb = now
            print(
                f'[ai:{style:12s}] {area_i+1}-{round_i+1} hb {now-t0:4.0f}s | cells={len(cells):4d} '
                f'max_p={float(progs.max()):6.0f} sol={"YES" if best_sol else "no"}',
                flush=True,
            )

        vis_pen = 1.0 / np.power(slot_visits[sids_k] + 1.0, 0.85)
        idle_pen = np.where(idles > 600.0, 0.1, 1.0)
        if not in_b:
            max_p = float(progs.max())
            gap = np.maximum(0.0, max_p - progs)
            temp = 280.0 if (ep_iter % 3 != 2) else 950.0
            wt = vis_pen * idle_pen * np.exp(-gap / temp)
        else:
            sc_k = slot_score[sids_k]
            sc_norm = (sc_k - sc_k.max()) / max(100.0, float(np.std(sc_k)) + 1.0)
            wt = vis_pen * idle_pen * np.exp(np.clip(2.0 * sc_norm, -8.0, 0.0))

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
        cur_b2 = slot_b2[start_sids].copy()
        cur_M = slot_M[start_sids].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()

        in_boss_a = is_boss & (prev_ram[:, I_HALF] >= 62)
        cur_act, hold = sample_vec(np.arange(n_envs, dtype=np.int32), in_boss_a)
        B_LEN = 140
        act_buf = np.zeros((n_envs, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            a_out = cur_act.copy()
            # Pulse B every other tick on boss/attacker, and periodically on team 1 (throws axes at bats/cobras!)
            if st % 2 == 1:
                a_out[(in_boss_a | pulse_axe) & (a_out >= 27)] -= 27
            elif st % 6 == 4 and style != 'low-attacker':
                a_out[(team_id == 1) & (a_out >= 27)] -= 27
            a_out[(hold == 1) & ((a_out % 27) >= 9)] -= 9
            # Once ANY boss is dead (bs >= 3), hold still so lingering fireballs don't interrupt round clear ($91: 3->4/5/6)
            if is_boss:
                a_out[cur_b2 & (prev_ram[:, I_BSTATE] >= 3)] = 0
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()

            ord_c = ram[:, I_AREA].astype(np.int32) * 4 + ram[:, I_ROUND].astype(np.int32)
            half_c = ram[:, I_HALF].astype(np.int32)
            busy_c = ram[:, I_BUSY].astype(np.int32)
            lives_c = ram[:, I_LIVES].astype(np.int32)
            bh_c = ram[:, I_BHITS].astype(np.int32)

            live0 = (prev_ram[:, I_PAGE] >= 1) & ((prev_ram[:, I_D0] | prev_ram[:, I_D1]) == 0) & (prev_ram[:, I_BUSY] == 0)
            live1 = (ram[:, I_PAGE] >= 1) & ((ram[:, I_D0] | ram[:, I_D1]) == 0) & (busy_c == 0)
            same = cur_alive & (~done_np) & live0 & live1 & (prev_ram[:, I_LIVES] == ram[:, I_LIVES])

            air0 = (prev_ram[:, I_AIR] != 0)
            air1 = (ram[:, I_AIR] != 0)
            dx_b = prev_ram[:, I_X].astype(np.int32) - ram[:, I_X].astype(np.int32)
            vit0, vit1 = prev_ram[:, I_VIT].astype(np.int32), ram[:, I_VIT].astype(np.int32)
            food_d = same & ((vit1 - vit0) > 0) & ((vit1 - vit0) < 16)

            axes_d = np.zeros(n_envs, dtype=np.float32)
            for k_i in range(3):
                act0 = (prev_ram[:, I_A56[k_i]] != 0) & (prev_ram[:, I_A57[k_i]] == 66)
                act1 = (ram[:, I_A56[k_i]] != 0) & (ram[:, I_A57[k_i]] == 66)
                t0_i, t1_i = prev_ram[:, I_A5E[k_i]], ram[:, I_A5E[k_i]]
                axes_d += (same & act1 & ((~act0) | (t1_i <= t0_i))).astype(np.float32)

            died_step = cur_alive & live0 & (busy_c == 1)

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((half_c > prev_ram[:, I_HALF].astype(np.int32)) | (bh_c > prev_ram[:, I_BHITS].astype(np.int32)) | (~live1), 0, cur_idle + 1)

            cur_M[:, M_LIVE] += (cur_alive & live1).astype(np.float32)
            cur_M[:, M_VIT] += (np.clip(vit1, 0, 16).astype(np.float32) / 16.0) * (cur_alive & live1).astype(np.float32)
            cur_M[:, M_FOOD] += food_d.astype(np.float32)
            cur_M[:, M_AXES] += axes_d
            cur_M[:, M_AIR] += (same & air1).astype(np.float32)
            cur_M[:, M_JUMPS] += (same & air1 & (~air0)).astype(np.float32)
            cur_M[:, M_BACK] += np.where(same & (dx_b > 0) & (dx_b < 40), dx_b, 0).astype(np.float32)
            cur_M[:, M_DEATHS] += died_step.astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, lives_c.astype(np.float32), cur_M[:, M_LIVES])

            game_over = (busy_c == 1) & (lives_c <= 1)
            bad_now = cur_alive & (
                game_over
                | (cur_idle >= 900)
                | (strict_zero_death & died_step)
                | (in_boss_a & died_step)
            )

            if is_final:
                won_now = cur_alive & (~bad_now) & (((ev_np & 8) != 0) | (ram[:, I_WIN] != 0))
            else:
                # Wait for actual round-clear flag (I_GOAL==1 or ord_c > round_ord) so boss fireballs/low-vit never kill during transition!
                won_now = cur_alive & (~bad_now) & ((ord_c > round_ord) | ((ram[:, I_GOAL] == 1) & (half_c >= 60)))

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
                            lv = max(1.0, cur_M[idx, M_LIVE])
                            print(
                                f'[ai:{style:12s}] *** {area_i+1}-{round_i+1} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} vit={cur_M[idx,M_VIT]/lv:.2f} fd={cur_M[idx,M_FOOD]:.0f} '
                                f'ax={cur_M[idx,M_AXES]:.0f} air={cur_M[idx,M_AIR]/lv:.2f} bk={cur_M[idx,M_BACK]:.0f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(cur_alive):
                break
            if st == 16:
                np.add.at(slot_surv20, start_sids[cur_alive], 1)

            in_boss_a = is_boss & (half_c >= 64) & (ram[:, I_BSTATE] == 2)
            cur_b2 |= in_boss_a
            ref = (hold <= 0) & cur_alive
            if np.any(ref):
                r_idx = np.flatnonzero(ref).astype(np.int32)
                c_new, h_new = sample_vec(r_idx, in_boss_a[r_idx])
                cur_act[r_idx] = c_new
                hold[r_idx] = h_new

            if st % 5 == 4 and len(free_slots) > 32:
                se, ss = [], []
                alive_idx = np.flatnonzero(cur_alive & live1 & (ord_c == round_ord))
                for i in alive_idx:
                    yi = int(ram[i, I_Y])
                    airi = int(ram[i, I_AIR])
                    hv = int(half_c[i])
                    vit_i = int(ram[i, I_VIT])
                    b2_i = bool(cur_b2[i])
                    bs_i = int(ram[i, I_BSTATE]) if (is_boss and b2_i) else 0
                    # Never save off-screen/pit-falling suicide cells OR vit==0 starvation corpses (including during active boss fight!)
                    if yi < 16 or yi > 206 or (airi != 0 and yi > 192) or (vit_i == 0 and hv < 62):
                        continue
                    scr_sub = int(ram[i, I_SCR]) & 0x7F
                    fx32 = hv * 4 + (scr_sub // 32)
                    axe_i = 1 if int(ram[i, I_AXE]) != 0 else 0
                    bv = 30 if (is_boss and b2_i and bs_i >= 3) else (int(bh_c[i]) if (is_boss and b2_i and bs_i == 2 and int(bh_c[i]) <= 32) else 0)
                    gnd_bonus = 40.0 if (airi == 0) else 0.0
                    starve_pen = -350.0 if (vit_i <= 2 and (hv < 60 or (is_boss and bs_i <= 2))) else 0.0
                    pv = (
                        float(hv * 256 + scr_sub)
                        + float(int(ram[i, I_X]))
                        + gnd_bonus
                        + starve_pen
                        + (4000.0 if (is_boss and axe_i) else 0.0)
                        + (5000.0 if (is_boss and b2_i) else 0.0)
                        + float(bv * 400 + bs_i * 800)
                        + float(vit_i) * (48.0 if is_boss else 16.0)
                        + float(min(int(lives_c[i]), 3)) * 60.0
                    )
                    if pv > best_p_seen + 128.0:
                        best_p_seen = pv
                        deadline = max(deadline, time.time() + 100.0)
                    phase_i = (int(cur_steps[i]) // 20) & 3
                    b_sub = (int(ram[i, I_X]) // 24) if (is_boss and (hv >= 63 or bs_i == 2)) else ((yi // 24) * 8 + (0 if airi == 0 else 4) + phase_i)
                    k = (fx32, bv, axe_i, bs_i, int(ram[i, I_VIT]) // 4, b_sub)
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
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_b2[sid] = b2_i
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_visits[sid] = 0.0
                            slot_tries[sid] = 0
                            slot_surv20[sid] = 0
                            se.append(int(i))
                            ss.append(sid)
                    else:
                        sid = cells[k]
                        better_a = (not in_b) and sid != ROOT and (pv > slot_prog[sid] + 16.0 or int(cur_steps[i]) + 15 < int(slot_steps[sid]))
                        if sid != ROOT and ((in_b and sc_i > slot_score[sid]) or better_a):
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_prog[sid] = max(slot_prog[sid], pv)
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_b2[sid] = b2_i
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_tries[sid] = 0
                            slot_surv20[sid] = 0
                            se.append(int(i))
                            ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_ram = ram.copy()

        # Self-healing dead-slot eviction + behind-frontier auto-pruning (AI only scrolls right, so CAP never fills!)
        if len(free_slots) < 768 and len(cells) > 256:
            cut_p = float(progs.max()) - 1100.0
            for k_ev, sid_ev in list(cells.items()):
                if sid_ev != ROOT and slot_prog[sid_ev] < cut_p:
                    del cells[k_ev]
                    free_slots.append(sid_ev)
        for k_ev, sid_ev in list(cells.items()):
            if sid_ev != ROOT and slot_tries[sid_ev] >= 6 and slot_surv20[sid_ev] == 0:
                del cells[k_ev]
                free_slots.append(sid_ev)

    if best_sol is None:
        return np.zeros(0, dtype=np.int16), None, {}, False

    sc_val, full_a, M_end, end_rec, won_flag = best_sol
    lv = max(1.0, float(M_end[M_LIVE]))
    info = dict(
        round=f'{area_i+1}-{round_i+1}', steps=int(len(full_a)), score=float(sc_val),
        live=lv, vitality_mean=float(M_end[M_VIT] / lv), food_eaten=float(M_end[M_FOOD]),
        axes_thrown=float(M_end[M_AXES]), air_frac=float(M_end[M_AIR] / lv),
        backtrack_px=float(M_end[M_BACK]), deaths=float(M_end[M_DEATHS]),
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
            {'adventureisland': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 4096
        env = RlEnv(
            {'adventureisland': n_envs}, device='cpu', seed=seed + AI_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(AI_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        round_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for rd in range(N_ROUNDS):
            ckpt_end = style_dir / f'round_{rd:02d}_end.npz'
            ckpt_acts = style_dir / f'round_{rd:02d}_acts.npy'
            ckpt_meta = style_dir / f'round_{rd:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (rd == N_ROUNDS - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                round_summaries.append(z_info)
                if rd < N_ROUNDS - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[ai:{style:12s}] Loaded cached {rd//4+1}-{rd%4+1} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            for attempt in range(3):
                z_acts, end_rec, z_info, ok = search_round(
                    env, style, rd, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                )
                if ok:
                    break
                print(f'[ai:{style:12s}] {rd//4+1}-{rd%4+1} retry {attempt+1}/3...', flush=True)

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear {rd//4+1}-{rd%4+1} after 3 attempts')

            if rd < N_ROUNDS - 1:
                trans_acts, next_start_rec = build_transition_actions(end_rec, rd + 1, lib_path)
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                round_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                round_summaries.append(z_info)

        del env

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'adventureisland': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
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
            end_code=int(end_c), max_level=int(max_lvl), rounds=round_summaries,
        )
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[ai:{style:12s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/adventureisland/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(AI_STYLES))
    ap.add_argument('--phase-a', type=float, default=150.0)
    ap.add_argument('--phase-b', type=float, default=15.0)
    ap.add_argument('--n-envs', type=int, default=64)
    ap.add_argument('--max-workers', type=int, default=8)
    ap.add_argument('--threads-per-worker', type=int, default=5)
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()

    out_root = str((REPO / args.out).resolve())
    jobs = [(s, out_root, args.phase_a, args.phase_b, args.seed, args.n_envs, args.threads_per_worker) for s in args.styles]
    print(
        f'Launching {len(jobs)} Adventure Island styles ({min(len(jobs), args.max_workers)} concurrent workers x '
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
