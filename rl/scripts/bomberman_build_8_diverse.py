#!/usr/bin/env python3
"""Bomberman (NES, 50 Stages -> Stage 51 Ending)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Safe Bomb-Macro + Kill/Door Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast       : Speedrunner (minimum total decisions across all 50 stages)
  1. careful    : Distanced survivor (minimizes near_enemy_frac and deaths)
  2. demolition : Block breaker (maximizes soft_blocks_destroyed & bombs_placed)
  3. precision  : Minimalist bomber (minimizes bombs_placed & soft_blocks_destroyed)
  4. collector  : Power-up seeker (maximizes power_ups_collected, cell value 6)
  5. multikill  : Chain-blast tactician (maximizes multi_kills)
  6. brawler    : Close-quarters fighter (maximizes near_enemy_frac, <= 2 Manhattan tiles)
  7. explorer   : Maze roamer (maximizes tiles_walked across every stage)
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

BM_STYLES = GAME_STYLES['bomberman']
N_STAGES = 50
MAP_LEN = 416  # 13 rows x 32 cols

BM_RAM_ADDRS = (
    [0x0B, 0x28, 0x2A, 0x58, 0x5C, 0x5D, 0x60, 0x68, 0x77, 0x93]
    + list(range(0x200, 0x200 + MAP_LEN))
    + list(range(0x576, 0x580))  # 10 enemy types
    + list(range(0x580, 0x58A))  # 10 enemy X
    + list(range(0x594, 0x59E))  # 10 enemy Y
)
R_IDX = {a: i for i, a in enumerate(BM_RAM_ADDRS)}
I_CTRL, I_X, I_Y, I_STAGE, I_DY1, I_DY2, I_RUN, I_LIVES, I_REMOTE, I_TIMER = [
    R_IDX[a] for a in [0x0B, 0x28, 0x2A, 0x58, 0x5C, 0x5D, 0x60, 0x68, 0x77, 0x93]
]
SL_MAP = slice(R_IDX[0x200], R_IDX[0x200] + MAP_LEN)
SL_ES = slice(R_IDX[0x576], R_IDX[0x576] + 10)
SL_EX = slice(R_IDX[0x580], R_IDX[0x580] + 10)
SL_EY = slice(R_IDX[0x594], R_IDX[0x594] + 10)

M_LIVE, M_BOMBS, M_SOFT, M_KILLS, M_MULTI, M_PU, M_WALK, M_NEAR, M_DEATHS, M_LIVES = range(10)
N_M = 10

# 8 orthogonal safe bomb-and-retreat corner pairs: (d1, d2) using NES dirs 1=U, 3=R, 5=D, 7=L
BOMB_MACROS = [
    (7, 1), (7, 5), (3, 1), (3, 5),
    (1, 7), (1, 3), (5, 7), (5, 3),
]


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    bombs = float(M[M_BOMBS])
    soft = float(M[M_SOFT])
    kills = float(M[M_KILLS])
    multi = float(M[M_MULTI])
    pu = float(M[M_PU])
    walk = float(M[M_WALK])
    near_f = float(M[M_NEAR]) / live
    deaths = float(M[M_DEATHS])
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) - 0.5 * walk + 40.0 * min(lives_end, 4.0)
    if style == 'careful':
        return -15000.0 * near_f - 5000.0 * deaths - 0.08 * float(steps) + 50.0 * min(lives_end, 5.0)
    if style == 'demolition':
        return 120.0 * soft + 60.0 * bombs - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'precision':
        return -250.0 * bombs - 30.0 * soft + 40.0 * kills - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'collector':
        return 2500.0 * pu + 20.0 * soft - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'multikill':
        return 1500.0 * multi + 60.0 * kills - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'brawler':
        return 15000.0 * near_f + 3.0 * float(M[M_NEAR]) + 40.0 * kills - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    if style == 'explorer':
        return 18.0 * walk - 0.05 * float(steps) + 30.0 * min(lives_end, 4.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_stage: int, lib_path: Path) -> tuple[np.ndarray, dict]:
    """Wait through Bomberman stage card (and optional bonus stage!) until next_stage is under control."""
    e1 = RlEnv(
        {'bomberman': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(BM_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False)
    e1.set_attempts(1 << 30, kill=True); e1.set_attempt_through(True); e1.set_only_kill(True); e1.set_episode_level_end(-1)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.start()

    acts: list[int] = []
    # Bonus stages occur every 5 stages (~30s = ~450 decisions); hold safe movement/idle until real stage (hidden door cell==4 exists!)
    for _ in range(900):
        r = e1.ram[0].numpy()
        st = int(r[I_STAGE])
        ctrl = (int(r[I_RUN]) == 1) and (int(r[I_CTRL]) == 1) and (int(r[I_DY1]) == 0) and (int(r[I_DY2]) == 0)
        cells = r[SL_MAP]
        has_door = bool(np.any(cells == 4))
        en = int(np.sum(r[SL_ES] != 0))
        if st == next_stage and ctrl and has_door and en > 0:
            break
        e1.actions[0] = 0
        e1.step()
        acts.append(0)

    r = e1.ram[0].numpy()
    if int(r[I_STAGE]) != next_stage:
        raise RuntimeError(f'Bomberman transition failed: stage={int(r[I_STAGE])}, expected {next_stage}')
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

    rng = np.random.default_rng(seed + stage * 313 + BM_STYLES.index(style) * 1009)
    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True); env.set_only_kill(True); env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    cells0 = r0[SL_MAP]
    door_arr = np.flatnonzero(cells0 == 4)
    door_idx = int(door_arr[0]) if len(door_arr) else -1
    door_x = door_idx % 32 if door_idx >= 0 else 15
    door_y = door_idx // 32 if door_idx >= 0 else 6
    en0 = max(1, int(np.sum(r0[SL_ES] != 0)))
    soft0 = max(1, int(np.sum((cells0 == 2) | (cells0 == 4) | (cells0 == 5))))
    x0, y0 = int(r0[I_X]), int(r0[I_Y])
    start_lives = int(r0[I_LIVES])

    def stage_prog(r_row: np.ndarray) -> float:
        c = r_row[SL_MAP]
        en = int(np.sum(r_row[SL_ES] != 0))
        killed = max(0, en0 - en)
        soft = int(np.sum((c == 2) | (c == 4) | (c == 5)))
        p = 60.0 * killed / float(en0) + 5.0 * max(0, soft0 - soft) / float(soft0)
        if door_idx >= 0 and int(c[door_idx]) not in (2, 4, 5):
            p += 15.0
            if en == 0:
                dist = abs(int(r_row[I_X]) - door_x) + abs(int(r_row[I_Y]) - door_y)
                p += 20.0 * max(0.0, 1.0 - dist / 40.0)
        return p

    p0 = stage_prog(r0)
    cells: dict[tuple[int, int, int, int], int] = {(int(p0 // 4), x0 // 3, y0 // 3, 0): ROOT}
    free_slots: list[int] = list(range(CAP - 16, ROOT, -1))

    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_prog = np.zeros(CAP, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.float64)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_score = np.full(CAP, -1e12, dtype=np.float64)
    slot_since_k = np.full(CAP, 99, dtype=np.int32)

    slot_prog[ROOT] = p0
    slot_M[ROOT, M_LIVES] = float(start_lives)
    slot_score[ROOT] = style_score(style, 0, slot_M[ROOT])

    best_sol = None
    t0 = time.time()
    deadline = t0 + phase_a_max_s
    t_first_sol = None
    last_hb = t0
    ep_iter = 0
    best_p_seen = p0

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

    # Bomb probability by style
    p_bomb = 0.35 if style in ('demolition', 'collector') else (0.14 if style == 'precision' else 0.25)

    def gen_macro_seq(length: int) -> np.ndarray:
        """Generate a safe Bomberman action sequence of length `length` mixing walks + safe corner-retreat bomb macros."""
        seq = np.zeros((n_envs, length), dtype=np.int16)
        dirs = np.array([1, 3, 5, 7], dtype=np.int16)
        for i in range(n_envs):
            t = 0
            while t < length:
                if rng.random() < p_bomb and t + 44 <= length:
                    d1, d2 = BOMB_MACROS[int(rng.integers(0, len(BOMB_MACROS)))]
                    seq[i, t] = 9  # plant bomb (A)
                    seq[i, t + 1:t + 10] = d1
                    seq[i, t + 10:t + 19] = d2
                    # Wait or roam safely while bomb detonates (~40 decisions = 160 frames); tap B if remote!
                    seq[i, t + 19:t + 44] = 0
                    seq[i, t + 26] = 27  # safe remote trigger if remote power-up is held
                    t += 44
                else:
                    d = int(dirs[int(rng.integers(0, 4))])
                    h = int(rng.integers(4, 14))
                    seq[i, t:min(length, t + h)] = d
                    t += h
        return seq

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
                f'[bm:{style:10s}] S{stage:02d} hb {now-t0:4.0f}s | cells={len(cells):4d} '
                f'max_p={float(progs.max()):5.1f}% sol={"YES" if best_sol else "no"}',
                flush=True,
            )

        vis_pen = 1.0 / np.power(slot_visits[sids_k] + 1.0, 0.85)
        idle_pen = np.where(idles > 500.0, 0.1, 1.0)
        if not in_b:
            max_p = float(progs.max())
            gap = np.maximum(0.0, max_p - progs)
            temp = 8.0 if (ep_iter % 3 != 2) else 25.0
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
        cur_sk = slot_since_k[start_sids].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()

        B_LEN = 132
        act_buf = gen_macro_seq(B_LEN)

        for st in range(B_LEN):
            env.actions[:] = torch.from_numpy(act_buf[:, st])
            env.step()

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()

            st_c = ram[:, I_STAGE].astype(np.int32)
            dy0 = (prev_ram[:, I_DY1] == 1) | (prev_ram[:, I_DY2] == 1)
            dy1 = (ram[:, I_DY1] == 1) | (ram[:, I_DY2] == 1)
            ctrl0 = (prev_ram[:, I_RUN] == 1) & (prev_ram[:, I_CTRL] == 1) & (~dy0)
            ctrl1 = (ram[:, I_RUN] == 1) & (ram[:, I_CTRL] == 1) & (~dy1)
            same = cur_alive & (~done_np) & ctrl0 & ctrl1 & (prev_ram[:, I_STAGE].astype(np.int32) == st_c)

            c0 = prev_ram[:, SL_MAP]
            c1 = ram[:, SL_MAP]
            bombs_d = np.where(same, np.sum((c1 == 3) & (c0 != 3), axis=1), 0)
            ws0 = (c0 == 2) | (c0 == 4) | (c0 == 5)
            ws1 = (c1 == 2) | (c1 == 4) | (c1 == 5)
            soft_d = np.where(same, np.sum(ws0 & (~ws1), axis=1), 0)

            es0 = prev_ram[:, SL_ES]
            es1 = ram[:, SL_ES]
            ek = np.where(same, np.sum((es0 >= 1) & (es0 <= 8) & (es1 >= 9), axis=1), 0)
            cur_sk = np.where(done_np | (~ctrl1), 99, cur_sk + 1)
            multi = np.where((ek > 0) & ((cur_sk <= 4) | (ek >= 2)), ek, 0)
            cur_sk = np.where(ek > 0, 0, cur_sk)

            x0_r, y0_r = prev_ram[:, I_X].astype(np.int32), prev_ram[:, I_Y].astype(np.int32)
            x1_r, y1_r = ram[:, I_X].astype(np.int32), ram[:, I_Y].astype(np.int32)
            cidx = np.clip(y1_r, 0, 12) * 32 + np.clip(x1_r, 0, 31)
            pu_d = same & (c0[np.arange(n_envs), cidx] == 6) & (c1[np.arange(n_envs), cidx] != 6)
            walk_d = same & ((np.abs(x1_r - x0_r) + np.abs(y1_r - y0_r)) == 1)

            ex1 = ram[:, SL_EX].astype(np.int32)
            ey1 = ram[:, SL_EY].astype(np.int32)
            live_e = (es1 >= 1) & (es1 <= 8)
            near = ctrl1 & np.any(live_e & ((np.abs(ex1 - x1_r[:, None]) + np.abs(ey1 - y1_r[:, None])) <= 2), axis=1)
            died = cur_alive & ctrl0 & dy1
            lives_c = ram[:, I_LIVES].astype(np.int32)

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((ek > 0) | (soft_d > 0) | walk_d | (~ctrl1), 0, cur_idle + 1)

            cur_M[:, M_LIVE] += (cur_alive & ctrl1).astype(np.float32)
            cur_M[:, M_BOMBS] += bombs_d.astype(np.float32)
            cur_M[:, M_SOFT] += soft_d.astype(np.float32)
            cur_M[:, M_KILLS] += ek.astype(np.float32)
            cur_M[:, M_MULTI] += multi.astype(np.float32)
            cur_M[:, M_PU] += pu_d.astype(np.float32)
            cur_M[:, M_WALK] += walk_d.astype(np.float32)
            cur_M[:, M_NEAR] += (cur_alive & near).astype(np.float32)
            cur_M[:, M_DEATHS] += died.astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, lives_c.astype(np.float32), cur_M[:, M_LIVES])

            # Dying in Bomberman resets the entire stage's blocks/enemies; terminate deaths immediately!
            bad_now = cur_alive & (dy1 | (lives_c == 255) | (cur_idle >= 900) | (ram[:, I_TIMER] <= 2))

            if is_final:
                won_now = cur_alive & (~bad_now) & ((st_c > N_STAGES) | ((ev_np & 8) != 0))
            else:
                won_now = cur_alive & (~bad_now) & (st_c > stage)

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
                                f'[bm:{style:10s}] *** S{stage:02d} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} bmb={cur_M[idx,M_BOMBS]:.0f} sft={cur_M[idx,M_SOFT]:.0f} '
                                f'pu={cur_M[idx,M_PU]:.0f} mk={cur_M[idx,M_MULTI]:.0f} near={cur_M[idx,M_NEAR]/lv:.2f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(cur_alive):
                break

            if st % 11 == 10 and len(free_slots) > 32:
                se, ss = [], []
                # Only save safe states with NO active un-detonated bombs on map (so restored states don't instantly explode!)
                no_bomb = np.all(c1 != 3, axis=1)
                alive_idx = np.flatnonzero(cur_alive & ctrl1 & no_bomb & (st_c == stage))
                for i in alive_idx:
                    pv = stage_prog(ram[i])
                    if pv > best_p_seen + 4.0:
                        best_p_seen = pv
                        deadline = max(deadline, time.time() + 120.0)
                    door_open = 1 if (door_idx >= 0 and int(c1[i, door_idx]) not in (2, 4, 5)) else 0
                    k = (int(pv // 4), int(x1_r[i]) // 3, int(y1_r[i]) // 3, door_open)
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
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_since_k[sid] = int(cur_sk[i])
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
                            slot_prog[sid] = max(slot_prog[sid], pv)
                            slot_steps[sid] = int(cur_steps[i])
                            slot_idle[sid] = int(cur_idle[i])
                            slot_M[sid] = cur_M[i]
                            slot_score[sid] = sc_i
                            slot_since_k[sid] = int(cur_sk[i])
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
        live=lv, bombs_placed=float(M_end[M_BOMBS]), soft_blocks_destroyed=float(M_end[M_SOFT]),
        enemies_killed=float(M_end[M_KILLS]), multi_kills=float(M_end[M_MULTI]),
        power_ups_collected=float(M_end[M_PU]), tiles_walked=float(M_end[M_WALK]),
        near_enemy_frac=float(M_end[M_NEAR] / lv), deaths=float(M_end[M_DEATHS]),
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
            {'bomberman': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 4096
        env = RlEnv(
            {'bomberman': n_envs}, device='cpu', seed=seed + BM_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(BM_RAM_ADDRS)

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
                print(f'[bm:{style:10s}] Loaded cached S{stage:02d} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            for attempt in range(3):
                z_acts, end_rec, z_info, ok = search_stage(
                    env, style, stage, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                )
                if ok:
                    break
                print(f'[bm:{style:10s}] S{stage:02d} retry {attempt+1}/3...', flush=True)

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear S{stage:02d} after 3 attempts')

            if stage < N_STAGES:
                trans_acts, next_start_rec = build_transition_actions(end_rec, stage + 1, lib_path)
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
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                stage_summaries.append(z_info)

        del env

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'bomberman': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
            f'[bm:{style:10s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/bomberman/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(BM_STYLES))
    ap.add_argument('--phase-a', type=float, default=180.0)
    ap.add_argument('--phase-b', type=float, default=15.0)
    ap.add_argument('--n-envs', type=int, default=64)
    ap.add_argument('--max-workers', type=int, default=8)
    ap.add_argument('--threads-per-worker', type=int, default=5)
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()

    out_root = str((REPO / args.out).resolve())
    jobs = [(s, out_root, args.phase_a, args.phase_b, args.seed, args.n_envs, args.threads_per_worker) for s in args.styles]
    print(
        f'Launching {len(jobs)} Bomberman styles ({min(len(jobs), args.max_workers)} concurrent workers x '
        f'{args.threads_per_worker} OMP threads = {min(len(jobs), args.max_workers)*args.threads_per_worker} CPU threads, 0% GPU)...',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(len(jobs), args.max_workers)) as pool:
        res = pool.map(run_style_worker, jobs)
    print('\n=== ALL WORKERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:10s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
