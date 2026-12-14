#!/usr/bin/env python3
"""Super Tank / Battle City (NES, 35 Stages -> Stage 36 Loaded = Won)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Enemies-Cleared + Spatial Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast          : Speedrunner (minimum total decisions across all 35 stages)
  1. base-guard    : Eagle defender (maximizes near_base_frac, y >= 152)
  2. spawn-hunter  : Aggressive top-half camper (maximizes up_field_frac, y < 104)
  3. collector     : Power-up hunter (maximizes 500-pt bonus items collected)
  4. heavy-hunter  : Armor-tank killer (maximizes kills_strong, 200-400pt tanks)
  5. trigger-happy : Nonstop gunner (maximizes shots_fired)
  6. sniper        : Disciplined marksman (minimizes shots_per_kill = shots / kills)
  7. roamer        : High-mileage flanker (maximizes pixels_driven)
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

ST_STYLES = GAME_STYLES['supertank']
N_STAGES = 35

ST_RAM_ADDRS = (
    list(range(0x15, 0x1C))  # 7 score digits (0..6)
    + [0x51, 0x68, 0x6B, 0x73, 0x74, 0x75, 0x76, 0x80, 0x85, 0x90, 0x98, 0xA0, 0xCC]
)
R_IDX = {a: i for i, a in enumerate(ST_RAM_ADDRS)}
(
    I_LIVES, I_BASE, I_PAUSE, I_K0, I_K1, I_K2, I_K3, I_LEFT, I_STAGE, I_X, I_Y, I_ALIVE, I_BULLET,
) = [R_IDX[a] for a in [0x51, 0x68, 0x6B, 0x73, 0x74, 0x75, 0x76, 0x80, 0x85, 0x90, 0x98, 0xA0, 0xCC]]

M_LIVE, M_SHOTS, M_KBASIC, M_KSTRONG, M_ITEMS, M_DRIVEN, M_NEAR, M_UP, M_LIVES = range(9)
N_M = 9


def _score_vec(r: np.ndarray) -> np.ndarray:
    sc = np.zeros(r.shape[0], dtype=np.int64)
    for i in range(7):
        sc = sc * 10 + r[:, i].astype(np.int64)
    return sc


def make_palettes(style: str):
    """3 specialist palettes (3 x 24): 0=offense, 1=style-focused, 2=roam/dodge.
    Actions: 0=none, 1=U, 3=R, 5=D, 7=L, 9=A(fire), 10=U+A, 12=R+A, 14=D+A, 16=L+A.
    """
    p_base = np.array([10, 12, 14, 16, 10, 12, 16, 1, 3, 5, 7, 9, 10, 12, 14, 16, 1, 3, 7, 9, 10, 12, 16, 5], dtype=np.int16)
    if style == 'base-guard':
        # Strongly favors DOWN (5, 14) + lateral fire (12, 16, 10) near bottom!
        p0 = np.array([5, 5, 14, 14, 12, 12, 16, 16, 10, 10, 3, 7, 9, 9, 5, 14, 12, 16, 10, 3, 7, 5, 12, 16], dtype=np.int16)
        p1 = np.array([5, 5, 5, 14, 14, 3, 3, 7, 7, 12, 12, 16, 16, 10, 10, 9, 9, 5, 3, 7, 12, 16, 10, 0], dtype=np.int16)
        p2 = p_base.copy()
    elif style == 'spawn-hunter':
        # Strongly rushes UP (1, 10) + lateral fire at top spawns!
        p0 = np.array([1, 1, 10, 10, 10, 12, 12, 16, 16, 3, 7, 9, 1, 10, 12, 16, 1, 10, 3, 7, 12, 16, 14, 10], dtype=np.int16)
        p1 = np.array([1, 1, 1, 10, 10, 10, 3, 7, 12, 12, 16, 16, 1, 10, 12, 16, 3, 7, 1, 10, 9, 12, 16, 5], dtype=np.int16)
        p2 = p_base.copy()
    elif style == 'trigger-happy':
        # 100% fire-bearing actions (A pulsed on/off every other decision)!
        p0 = np.array([10, 12, 14, 16, 9, 9, 10, 12, 14, 16, 9, 10, 12, 14, 16, 9, 10, 12, 16, 14, 9, 10, 12, 16], dtype=np.int16)
        p1 = p0.copy()
        p2 = p0.copy()
    elif style == 'sniper':
        # Tight, disciplined firing cadence (minimizes shots_per_kill = shots / kills!)
        p0 = np.array([10, 12, 14, 16, 10, 12, 16, 10, 12, 14, 16, 9, 10, 12, 14, 16, 1, 3, 5, 7, 10, 12, 16, 9], dtype=np.int16)
        p1 = np.array([10, 12, 14, 16, 9, 10, 12, 14, 16, 9, 10, 12, 16, 14, 10, 12, 16, 1, 3, 7, 10, 12, 16, 9], dtype=np.int16)
        p2 = p0.copy()
    elif style == 'roamer':
        # Never idle: nonstop driving in all 4 directions!
        p0 = np.array([1, 3, 5, 7, 10, 12, 14, 16, 1, 3, 5, 7, 10, 12, 14, 16, 1, 3, 5, 7, 10, 12, 14, 16], dtype=np.int16)
        p1 = np.array([1, 3, 5, 7, 1, 3, 5, 7, 10, 12, 14, 16, 1, 3, 5, 7, 1, 3, 5, 7, 10, 12, 14, 16], dtype=np.int16)
        p2 = p0.copy()
    elif style == 'fast':
        # Tight all-offense palette matching fastest clearing cadence
        p0 = np.array([10, 12, 14, 16, 10, 12, 16, 10, 12, 14, 16, 9, 10, 12, 14, 16, 1, 3, 5, 7, 10, 12, 16, 9], dtype=np.int16)
        p1 = np.array([10, 12, 14, 16, 9, 10, 12, 14, 16, 9, 10, 12, 16, 14, 10, 12, 16, 1, 3, 7, 10, 12, 16, 9], dtype=np.int16)
        p2 = p0.copy()
    else:  # collector, heavy-hunter
        p0 = np.array([10, 10, 12, 12, 16, 16, 14, 1, 3, 7, 5, 9, 10, 12, 16, 14, 10, 12, 16, 1, 3, 7, 9, 10], dtype=np.int16)
        p1 = p_base.copy()
        p2 = np.array([1, 3, 5, 7, 10, 12, 14, 16, 1, 3, 7, 10, 12, 16, 9, 14, 1, 3, 5, 7, 10, 12, 16, 9], dtype=np.int16)
    return np.stack([p0, p1, p2], axis=0)


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    shots = float(M[M_SHOTS])
    kb = float(M[M_KBASIC])
    ks = float(M[M_KSTRONG])
    tot_k = max(1.0, kb + ks)
    items = float(M[M_ITEMS])
    driven = float(M[M_DRIVEN])
    near_f = float(M[M_NEAR]) / live
    up_f = float(M[M_UP]) / live
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) - 0.15 * driven + 30.0 * min(lives_end, 4.0)
    if style == 'base-guard':
        return 12000.0 * near_f - 4000.0 * up_f + 2.0 * float(M[M_NEAR]) - 0.08 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'spawn-hunter':
        return 12000.0 * up_f - 4000.0 * near_f + 2.0 * float(M[M_UP]) - 0.08 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'collector':
        return 1200.0 * items - 0.08 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'heavy-hunter':
        # Shoot every strong tank directly (avoid grenade items that wipe tanks without crediting $74-$76!)
        return 1200.0 * ks - 250.0 * items + 40.0 * kb - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'trigger-happy':
        return 120.0 * shots + 0.15 * driven + 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'sniper':
        return -500.0 * (shots / tot_k) - 8.0 * shots + 40.0 * tot_k - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'roamer':
        return 2.5 * driven - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_stage: int, lib_path: Path) -> tuple[np.ndarray, dict]:
    """Wait through Super Tank stage tally until next_stage loads ($85==next_stage, $80==20, $6B==0)."""
    e1 = RlEnv(
        {'supertank': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(ST_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False)
    e1.set_attempts(1 << 30, kill=True); e1.set_attempt_through(True); e1.set_only_kill(True); e1.set_episode_level_end(-1)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.start()

    acts: list[int] = []
    for _ in range(700):
        r = e1.ram[0].numpy()
        if int(r[I_STAGE]) == next_stage and int(r[I_LEFT]) == 20 and int(r[I_PAUSE]) == 0:
            break
        e1.actions[0] = 0
        e1.step()
        acts.append(0)

    r = e1.ram[0].numpy()
    if int(r[I_STAGE]) != next_stage:
        raise RuntimeError(f'Transition failed: stage={int(r[I_STAGE])} left={int(r[I_LEFT])}, expected {next_stage}')
    e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
    out_rec = slotlib.read(e1, 0, [65])
    del e1
    return np.array(acts, dtype=np.int16), out_rec


def search_stage(
    env: RlEnv,
    style: str,
    stage: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    is_final = (stage == N_STAGES)
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64

    pal_tbl = make_palettes(style)
    team_map = np.array([0, 0, 1, 2], dtype=np.int32)
    team_id = team_map[np.arange(n_envs) % 4]
    hold_lo = np.array([3, 3, 2], dtype=np.int32)
    hold_hi = np.array([10, 12, 9], dtype=np.int32)
    rng = np.random.default_rng(seed + stage * 313 + ST_STYLES.index(style) * 1009)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True); env.set_only_kill(True); env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    x0, y0 = int(r0[I_X]), int(r0[I_Y])
    left0 = int(r0[I_LEFT])
    start_lives = int(r0[I_LIVES])

    # Cell key: (enemies_killed 0..20, x//32, y//32)
    cells: dict[tuple[int, int, int], int] = {(max(0, 20 - left0), x0 // 32, y0 // 32): ROOT}
    free_slots: list[int] = list(range(CAP - 16, ROOT, -1))

    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_killed = np.zeros(CAP, dtype=np.int32)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.float64)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_score = np.full(CAP, -1e12, dtype=np.float64)

    slot_killed[ROOT] = max(0, 20 - left0)
    slot_M[ROOT, M_LIVES] = float(start_lives)
    slot_score[ROOT] = style_score(style, 0, slot_M[ROOT])

    best_sol = None
    t0 = time.time()
    deadline = t0 + phase_a_max_s
    t_first_sol = None
    last_hb = t0
    ep_iter = 0
    best_k_seen = slot_killed[ROOT]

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

    pulse_fire = True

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
        ks = slot_killed[sids_k].astype(np.float64)
        idles = slot_idle[sids_k].astype(np.float64)
        in_b = best_sol is not None

        if (now - last_hb) >= 40.0:
            last_hb = now
            print(
                f'[st:{style:13s}] S{stage:02d} hb {now-t0:4.0f}s | cells={len(cells):4d} '
                f'max_k={int(ks.max())}/20 sol={"YES" if best_sol else "no"}',
                flush=True,
            )

        vis_pen = 1.0 / np.power(slot_visits[sids_k] + 1.0, 0.85)
        idle_pen = np.where(idles > 600.0, 0.1, 1.0)
        if not in_b:
            max_k = float(ks.max())
            gap = np.maximum(0.0, max_k - ks)
            temp = 1.2 if (ep_iter % 3 != 2) else 3.5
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

        cur_node = slot_to_node[start_sids].copy()
        cur_steps = slot_steps[start_sids].copy()
        cur_idle = slot_idle[start_sids].copy()
        cur_M = slot_M[start_sids].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()

        cur_act, hold = sample_vec(np.arange(n_envs, dtype=np.int32))
        B_LEN = 180
        act_buf = np.zeros((n_envs, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            a_out = cur_act.copy()
            # Pulse A on/off: for trigger-happy use 4-tick cadence so $00CC resets 1->0->1 on every shot!
            if style == 'trigger-happy':
                if (st % 4) != 0:
                    a_out[a_out >= 9] -= 9
            elif pulse_fire and (st % 2 == 1):
                a_out[a_out >= 9] -= 9
            elif not pulse_fire:
                a_out[(hold == 1) & (a_out >= 9)] -= 9
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()
            st_c = ram[:, I_STAGE].astype(np.int32)
            left_c = ram[:, I_LEFT].astype(np.int32)
            pause_c = ram[:, I_PAUSE].astype(np.int32)
            base_c = ram[:, I_BASE].astype(np.int32)
            lives_c = ram[:, I_LIVES].astype(np.int32)

            live0 = (prev_ram[:, I_LEFT] <= 20) & (prev_ram[:, I_PAUSE] == 0)
            live1 = (left_c <= 20) & (pause_c == 0)
            same = cur_alive & (~done_np) & live0 & live1 & (prev_ram[:, I_STAGE].astype(np.int32) == st_c)

            shots_d = same & (ram[:, I_BULLET] != 0) & (prev_ram[:, I_BULLET] == 0)
            k0 = prev_ram[:, I_K0:I_K3 + 1].astype(np.int32)
            k1 = ram[:, I_K0:I_K3 + 1].astype(np.int32)
            vk = (k0 <= 20) & (k1 <= 20)
            dk = np.where(vk, np.maximum(0, k1 - k0), 0)
            kb_d = np.where(same, dk[:, 0], 0)
            ks_d = np.where(same, dk[:, 1:].sum(axis=1), 0)
            k_pts = dk[:, 0] * 100 + dk[:, 1] * 200 + dk[:, 2] * 300 + dk[:, 3] * 400

            sc0 = _score_vec(prev_ram)
            sc1 = _score_vec(ram)
            items_d = np.where(same, np.maximum(0, (sc1 - sc0) - k_pts) // 500, 0)

            al0 = (prev_ram[:, I_ALIVE] >= 0x80) & (prev_ram[:, I_ALIVE] < 0xE0)
            al1 = (ram[:, I_ALIVE] >= 0x80) & (ram[:, I_ALIVE] < 0xE0)
            x0, y0 = prev_ram[:, I_X].astype(np.int32), prev_ram[:, I_Y].astype(np.int32)
            x1, y1 = ram[:, I_X].astype(np.int32), ram[:, I_Y].astype(np.int32)
            dist = np.abs(x1 - x0) + np.abs(y1 - y0)
            drv_d = np.where(same & al0 & al1 & (dist <= 24), dist, 0)

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((left_c < prev_ram[:, I_LEFT].astype(np.int32)) | (~live1), 0, cur_idle + 1)

            cur_M[:, M_LIVE] += (cur_alive & live1 & al1).astype(np.float32)
            cur_M[:, M_SHOTS] += shots_d.astype(np.float32)
            cur_M[:, M_KBASIC] += kb_d.astype(np.float32)
            cur_M[:, M_KSTRONG] += ks_d.astype(np.float32)
            cur_M[:, M_ITEMS] += items_d.astype(np.float32)
            cur_M[:, M_DRIVEN] += drv_d.astype(np.float32)
            cur_M[:, M_NEAR] += (cur_alive & live1 & al1 & (y1 >= 152)).astype(np.float32)
            cur_M[:, M_UP] += (cur_alive & live1 & al1 & (y1 < 104)).astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, lives_c.astype(np.float32), cur_M[:, M_LIVES])

            base_dead = live1 & (base_c != 0x80) & (base_c != 0xFF)
            bad_now = cur_alive & (
                base_dead
                | (live1 & (lives_c == 0))
                | (cur_idle >= 1200)
            )

            if is_final:
                won_now = cur_alive & (~bad_now) & (((ev_np & 8) != 0) | ((st_c > N_STAGES) & live1))
            else:
                won_now = cur_alive & (~bad_now) & (~done_np) & (((left_c == 0) & (st_c == stage) & live1) | ((st_c == stage + 1) & (left_c == 20)))

            if np.any(won_now):
                for idx in np.flatnonzero(won_now):
                    sc_val = style_score(style, int(cur_steps[idx]), cur_M[idx])
                    if best_sol is None or sc_val > best_sol[0]:
                        full_a = reconstruct(int(cur_node[idx]), act_buf[idx, :st + 1].copy())
                        env.place_save(0, torch.tensor([int(idx)], dtype=torch.int32), torch.tensor([CAP - 2], dtype=torch.int32))
                        end_rec = slotlib.read(env, 0, [CAP - 2])
                        best_sol = (sc_val, full_a, cur_M[idx].copy(), end_rec, is_final)
                        if t_first_sol is None:
                            t_first_sol = time.time()
                            lv = max(1.0, cur_M[idx, M_LIVE])
                            print(
                                f'[st:{style:13s}] *** S{stage:02d} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} sh={cur_M[idx,M_SHOTS]:.0f} ks={cur_M[idx,M_KSTRONG]:.0f} '
                                f'it={cur_M[idx,M_ITEMS]:.0f} drv={cur_M[idx,M_DRIVEN]:.0f} '
                                f'base={cur_M[idx,M_NEAR]/lv:.2f} up={cur_M[idx,M_UP]/lv:.2f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(cur_alive):
                break

            ref = (hold <= 0) & cur_alive
            if np.any(ref):
                r_idx = np.flatnonzero(ref).astype(np.int32)
                c_new, h_new = sample_vec(r_idx)
                cur_act[r_idx] = c_new
                hold[r_idx] = h_new

            if st % 6 == 5 and len(free_slots) > 32:
                se, ss = [], []
                alive_idx = np.flatnonzero(cur_alive & live1 & al1 & (st_c == stage))
                for i in alive_idx:
                    kv = max(0, 20 - int(left_c[i]))
                    if kv > best_k_seen:
                        best_k_seen = kv
                        deadline = max(deadline, time.time() + 90.0)
                    k = (kv, int(x1[i]) // 32, int(y1[i]) // 32)
                    sc_i = style_score(style, int(cur_steps[i]), cur_M[i])
                    if k not in cells:
                        if len(free_slots) > 16:
                            sid = free_slots.pop()
                            cells[k] = sid
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_killed[sid] = kv
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_visits[sid] = 0.0
                            se.append(int(i))
                            ss.append(sid)
                    else:
                        sid = cells[k]
                        if in_b and sid != ROOT and sc_i > slot_score[sid]:
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_killed[sid] = kv
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            se.append(int(i))
                            ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_ram = ram.copy()

    if best_sol is None:
        return np.zeros(0, dtype=np.int16), None, {}, False

    sc_val, full_a, M_end, end_rec, won_flag = best_sol
    lv = max(1.0, float(M_end[M_LIVE]))
    info = dict(
        stage=int(stage), steps=int(len(full_a)), score=float(sc_val),
        live=lv, shots_fired=float(M_end[M_SHOTS]), kills_basic=float(M_end[M_KBASIC]),
        kills_strong=float(M_end[M_KSTRONG]), items_collected=float(M_end[M_ITEMS]),
        pixels_driven=float(M_end[M_DRIVEN]), near_base_frac=float(M_end[M_NEAR] / lv),
        up_field_frac=float(M_end[M_UP] / lv), lives_end=float(M_end[M_LIVES]), won=bool(won_flag),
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
            {'supertank': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 4096
        env = RlEnv(
            {'supertank': n_envs}, device='cpu', seed=seed + ST_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(ST_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        stage_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for stage in range(1, N_STAGES + 1):
            ckpt_end = style_dir / f'stage_{stage:02d}_end.npz'
            ckpt_acts = style_dir / f'stage_{stage:02d}_acts.npy'
            ckpt_meta = style_dir / f'stage_{stage:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (stage == N_STAGES or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                stage_summaries.append(z_info)
                if stage < N_STAGES:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[st:{style:13s}] Loaded cached S{stage:02d} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            trans_acts = np.zeros(0, dtype=np.int16)
            next_start_rec = None
            for attempt in range(5):
                z_acts, end_rec, z_info, ok_s = search_stage(
                    env, style, stage, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                )
                if not ok_s:
                    print(f'[st:{style:13s}] S{stage:02d} search retry {attempt+1}/5...', flush=True)
                    continue
                try:
                    if stage < N_STAGES:
                        trans_acts, next_start_rec = build_transition_actions(end_rec, stage + 1, lib_path)
                    else:
                        trans_acts, _ = build_transition_actions(end_rec, N_STAGES + 1, lib_path) if end_rec is not None else (np.zeros(0, dtype=np.int16), None)
                    ok = True
                    break
                except RuntimeError as te:
                    print(f'[st:{style:13s}] S{stage:02d} transition retry {attempt+1}/5 ({te})...', flush=True)

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear S{stage:02d} after 5 attempts')

            if stage < N_STAGES:
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                stage_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                stage_summaries.append(z_info)

        del env

        full_route = np.concatenate(all_acts + [np.zeros(200, dtype=np.int16)]).astype(np.int16)
        ev_chk = RlEnv(
            {'supertank': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
            end_code=int(end_c), max_level=int(max_lvl), stages=stage_summaries,
        )
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[st:{style:13s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/supertank/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(ST_STYLES))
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
        f'Launching {len(jobs)} Super Tank styles ({min(len(jobs), args.max_workers)} concurrent workers x '
        f'{args.threads_per_worker} OMP threads = {min(len(jobs), args.max_workers)*args.threads_per_worker} CPU threads, 0% GPU)...',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(len(jobs), args.max_workers)) as pool:
        res = pool.map(run_style_worker, jobs)
    print('\n=== ALL WORKERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:13s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
