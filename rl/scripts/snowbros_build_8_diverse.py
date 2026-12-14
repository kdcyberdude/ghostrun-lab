#!/usr/bin/env python3
"""Snow Bros. (NES, 50 Floors -> Floor 50 Boss -> $006F & $40 Ending)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Kill/Snow/BossHP Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast           : Speedrunner (minimum total decisions across all 50 floors)
  1. careful        : Distanced survivor (minimizes near_enemy_frac and deaths)
  2. avalanche      : Chain-kill master (maximizes multi_kills via rolling snowballs)
  3. methodical     : One-by-one hunter (minimizes multi_kills)
  4. potion-hunter  : Power-up seeker (maximizes potion_frac, $0078 != 0)
  5. purist         : No-potion specialist (minimizes potion_frac, $0078 == 0)
  6. high-ground    : Top-platform fighter (maximizes upper_frac, py < 120)
  7. ground-fighter : Bottom-floor brawler (minimizes upper_frac, py >= 150)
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

SB_STYLES = GAME_STYLES['snowbros']
N_FLOORS = 50

SB_RAM_ADDRS = (
    [0x51, 0x6F, 0x70, 0x73, 0x76, 0x78, 0x85, 0x3E6]
    + list(range(0x37E, 0x38E))   # boss/snow timer slots 0..15
    + list(range(0x450, 0x460))   # entity flags 0..15
    + list(range(0x463, 0x473))   # entity Y 0..15
    + list(range(0x476, 0x486))   # entity X 0..15
    + list(range(0x50E, 0x51E))   # entity state 0..15
    + list(range(0x733, 0x73B))   # P1 score (8 decimal digits LSB-first)
)
R_IDX = {a: i for i, a in enumerate(SB_RAM_ADDRS)}
I_PAUSE, I_FLAGS, I_MODE, I_FLOOR, I_LIVES, I_POT, I_ENEM, I_BHP3E6 = [
    R_IDX[a] for a in [0x51, 0x6F, 0x70, 0x73, 0x76, 0x78, 0x85, 0x3E6]
]
SL_BHP = slice(R_IDX[0x37E], R_IDX[0x37E] + 16)
SL_FLG = slice(R_IDX[0x450], R_IDX[0x450] + 16)
SL_EY = slice(R_IDX[0x463], R_IDX[0x463] + 16)
SL_EX = slice(R_IDX[0x476], R_IDX[0x476] + 16)
SL_ST = slice(R_IDX[0x50E], R_IDX[0x50E] + 16)
SL_SCR = slice(R_IDX[0x733], R_IDX[0x733] + 8)
SCR_POW = np.array([1, 10, 100, 1000, 10000, 100000, 1000000, 10000000], dtype=np.int64)

M_LIVE, M_KILLS, M_MULTI, M_KICK, M_POTS, M_POT_T, M_UPPER, M_JUMPS, M_NEAR, M_DEATHS, M_LIVES = range(11)
N_M = 11


def make_palettes(style: str):
    """3 specialist palettes (3 x 24): 0=offense, 1=climb/platform, 2=style-tuned.
    Actions: 0=none, 3=R, 7=L, 9=A(jump), 12=R+A, 16=L+A, 27=B(snow), 30=R+B, 34=L+B, 36=A+B, 39=R+A+B, 43=L+A+B.
    """
    p_atk = np.array([30, 30, 34, 34, 39, 39, 43, 43, 27, 27, 36, 36, 3, 7, 12, 16, 30, 34, 39, 43, 27, 30, 34, 9], dtype=np.int16)
    p_clb = np.array([39, 39, 43, 43, 12, 12, 16, 16, 36, 36, 9, 9, 30, 34, 39, 43, 12, 16, 36, 30, 34, 27, 3, 7], dtype=np.int16)

    if style == 'high-ground':
        p2 = np.array([39, 39, 43, 43, 12, 12, 16, 16, 36, 36, 9, 9, 39, 43, 12, 16, 36, 9, 30, 34, 39, 43, 36, 9], dtype=np.int16)
    elif style == 'ground-fighter':
        p2 = np.array([30, 30, 30, 34, 34, 34, 27, 27, 27, 3, 3, 7, 7, 30, 34, 27, 30, 34, 3, 7, 39, 43, 12, 16], dtype=np.int16)
    elif style == 'avalanche':
        # Heavy snow-spray + push combos to build full snowballs and kick them through crowds!
        p2 = np.array([30, 30, 30, 34, 34, 34, 27, 27, 39, 43, 30, 34, 3, 7, 30, 34, 27, 36, 39, 43, 12, 16, 30, 34], dtype=np.int16)
    else:
        p2 = p_atk.copy()
    return np.stack([p_atk, p_clb, p2], axis=0)


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    multi = float(M[M_MULTI])
    kicked = float(M[M_KICK])
    pots = float(M[M_POTS])
    pot_f = float(M[M_POT_T]) / live
    up_f = float(M[M_UPPER]) / live
    near_f = float(M[M_NEAR]) / live
    deaths = float(M[M_DEATHS])
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) + 40.0 * min(lives_end, 3.0)
    if style == 'careful':
        return -12000.0 * near_f - 4000.0 * deaths - 0.08 * float(steps) + 50.0 * min(lives_end, 4.0)
    if style == 'avalanche':
        return 1200.0 * multi + 100.0 * kicked - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'methodical':
        return -1500.0 * multi + 80.0 * float(M[M_KILLS]) - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'potion-hunter':
        return 12000.0 * pot_f + 800.0 * pots - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'purist':
        return -15000.0 * pot_f - 1200.0 * pots - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'high-ground':
        return 12000.0 * up_f + 2.0 * float(M[M_UPPER]) - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    if style == 'ground-fighter':
        return -12000.0 * up_f - 2.0 * float(M[M_UPPER]) - 0.05 * float(steps) + 30.0 * min(lives_end, 3.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_floor: int, lib_path: Path) -> tuple[np.ndarray, dict]:
    """Wait through Snow Bros floor transition until next_floor is live ($73 == next_floor, mode==5, enemies>0)."""
    e1 = RlEnv(
        {'snowbros': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(SB_RAM_ADDRS)
    e1.set_restore_exact(True); e1.set_allow_skip(False)
    e1.set_attempts(1 << 30, kill=True); e1.set_attempt_through(True); e1.set_only_kill(True); e1.set_episode_level_end(-1)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68); w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.start()

    acts: list[int] = []
    is_boss_next = ((next_floor % 10) == 9)
    seen_ready = 0
    zero_px_streak = 0
    for t in range(1200):
        r = e1.ram[0].numpy()
        fl = int(r[I_FLOOR])
        m = int(r[I_MODE])
        px = int(r[SL_EX][0])
        p_st = int(r[SL_ST][0])
        en = int(r[I_ENEM])
        bhp = int(np.where(r[SL_FLG][2:16] != 0, r[SL_BHP][2:16], 0).sum()) if is_boss_next else 0
        if fl > next_floor:
            raise RuntimeError(f'Slot-machine floor warp detected: floor={fl} > expected {next_floor}')
        min_en = 2 if (next_floor % 10 == 0) else 1
        in_boss_cs = (px != 0 and p_st < 0x13) or (en > 32) or ((next_floor % 10 == 0) and (p_st < 0x13 or en < 2))
        ready = (m == 5 and fl == next_floor and px != 0 and p_st >= 0x13 and ((bhp > 0 or (min_en <= en <= 32)) if is_boss_next else (min_en <= en <= 32)))
        if ready:
            seen_ready += 1
            if seen_ready >= 10:
                break
        else:
            seen_ready = 0
        if fl == next_floor and px == 0 and p_st == 0:
            zero_px_streak += 1
            if zero_px_streak > 45:
                # Bonus slot-machine screen! Run 64-env parallel A-press timing sweep to exit with 0 floor warp (fl == next_floor)!
                e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([66], dtype=torch.int32))
                slot_rec = slotlib.read(e1, 0, [66])
                del e1
                es = RlEnv(
                    {'snowbros': 64}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                    level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
                )
                es.bind_ram(SB_RAM_ADDRS)
                es.set_restore_exact(True); es.set_allow_skip(False)
                es.set_attempts(1 << 30, kill=True); es.set_attempt_through(True); es.set_only_kill(True); es.set_episode_level_end(-1)
                slotlib.write(es, 0, [64], slot_rec)
                ws = np.zeros(68); ws[64] = 1.0
                es.set_level_plan(0, 1.0, ws); es.start()
                rng_s = np.random.default_rng(next_floor * 97 + 13)
                # Build 64 diverse A-press schedules (including proven p=3..15 + random timings)
                sched = np.zeros((64, 560), dtype=np.int16)
                for i in range(64):
                    if i < 48:
                        p = 3 + (i % 13); off = i // 13
                        for st_s in range(560):
                            if st_s >= 4 + off * 7 and ((st_s - off * 7) % p == 0):
                                sched[i, st_s] = 9
                    else:
                        p1, p2, p3 = sorted(rng_s.integers(6, 180, size=3).tolist())
                        for st_s in (p1, p2, p3, p3 + 30, p3 + 60, p3 + 90):
                            if st_s < 560:
                                sched[i, st_s] = 9
                found_i = -1; found_t = 0
                rdy_cnt = np.zeros(64, dtype=np.int32)
                for st_s in range(560):
                    es.actions[:] = torch.from_numpy(sched[:, st_s])
                    es.step()
                    rs = es.ram.numpy()
                    fl_s = rs[:, I_FLOOR].astype(np.int32)
                    px_s = rs[:, SL_EX][:, 0].astype(np.int32)
                    st_p = rs[:, SL_ST][:, 0].astype(np.int32)
                    en_s = rs[:, I_ENEM].astype(np.int32)
                    rdy = (rs[:, I_MODE] == 5) & (fl_s == next_floor) & (px_s != 0) & (st_p >= 0x13) & (en_s >= 1) & (en_s <= 32)
                    rdy_cnt = np.where(rdy, rdy_cnt + 1, 0)
                    hit = np.flatnonzero(rdy_cnt >= 10)
                    if len(hit) > 0:
                        found_i = int(hit[0]); found_t = st_s + 1
                        break
                if found_i < 0:
                    del es
                    raise RuntimeError(f'Slot-machine sweep failed to land on fl={next_floor}')
                es.place_save(0, torch.tensor([found_i], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
                out_rec = slotlib.read(es, 0, [65])
                del es
                return np.concatenate([np.array(acts, dtype=np.int16), sched[found_i, :found_t]]), out_rec
        else:
            zero_px_streak = 0
        # Pulse A/B during post-boss victory screen (p_st in 0x0C..0x11) to advance to next floor!
        a_tr = (9 if (t % 4 == 0) else (27 if (t % 4 == 2) else 0)) if in_boss_cs else 0
        e1.actions[0] = a_tr
        e1.step()
        acts.append(a_tr)

    r = e1.ram[0].numpy()
    if int(r[I_FLOOR]) != next_floor or int(r[SL_EX][0]) == 0 or int(r[SL_ST][0]) < 0x13 or not (1 <= int(r[I_ENEM]) <= 32):
        raise RuntimeError(f'Transition failed: floor={int(r[I_FLOOR])} px={int(r[SL_EX][0])} pst={hex(int(r[SL_ST][0]))} en={int(r[I_ENEM])}, expected {next_floor}')
    e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
    out_rec = slotlib.read(e1, 0, [65])
    del e1
    return np.array(acts, dtype=np.int16), out_rec


def search_floor(
    env: RlEnv,
    style: str,
    floor: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    is_final = (floor == N_FLOORS - 1)
    is_boss = ((floor % 10) == 9)
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64

    pal_tbl = make_palettes(style)
    team_map = np.array([0, 1, 2, 2], dtype=np.int32)
    team_id = team_map[np.arange(n_envs) % 4]
    hold_lo = np.array([2, 3, 2], dtype=np.int32)
    hold_hi = np.array([8, 10, 9], dtype=np.int32)
    rng = np.random.default_rng(seed + floor * 313 + SB_STYLES.index(style) * 1009)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True); env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True); env.set_attempt_through(True); env.set_only_kill(True); env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    en0 = max(1, int(r0[I_ENEM]))
    bhp0 = int(np.where(r0[SL_FLG][2:16] != 0, r0[SL_BHP][2:16], 0).sum()) if is_boss else 0
    bhp3e6_0 = int(r0[I_BHP3E6]) if is_boss else 0
    scr0 = int(np.sum(np.minimum(r0[SL_SCR].astype(np.int64), 9) * SCR_POW))
    px0, py0 = int(r0[SL_EX][0]), int(r0[SL_EY][0])
    start_lives = int(r0[I_LIVES]) & 0x7F

    def floor_prog(r_row: np.ndarray) -> float:
        if is_boss:
            scr = int(np.sum(np.minimum(r_row[SL_SCR].astype(np.int64), 9) * SCR_POW))
            ds = max(0, scr - scr0)
            flgs = r_row[SL_FLG][2:16]
            bh_sum = int(np.where(flgs != 0, r_row[SL_BHP][2:16], 0).sum())
            d_bhp = max(0, bhp0 - bh_sum) if bhp0 > 0 else 0
            d_3e6 = max(0, bhp3e6_0 - int(r_row[I_BHP3E6])) if bhp3e6_0 > 0 else 0
            roll = int(np.sum(flgs == 0xD4))
            # Uncapped score + boss HP progress so multi-boss / high-HP bosses (F20/F30/F40/F50) keep advancing!
            return ds / 250.0 + d_bhp * 8.0 + d_3e6 * 2.0 + roll * 4.0
        en = int(r_row[I_ENEM])
        killed = max(0, en0 - en)
        flgs = r_row[SL_FLG][2:16]
        sts = r_row[SL_ST][2:16]
        snow = 4 * killed + int(np.sum(flgs == 0xD4) * 4) + int(np.sum(np.where((flgs == 0xC1) & (sts >= 0x20) & (sts <= 0x23), sts - 0x1F, 0)))
        return 85.0 * killed / float(en0) + 15.0 * min(1.0, snow / (4.0 * en0))

    p0 = floor_prog(r0)
    cells: dict[tuple[int, int, int], int] = {(int(p0 // 4), px0 // 32, py0 // 32): ROOT}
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
        idles = slot_idle[sids_k].astype(np.float64)
        in_b = best_sol is not None

        if (now - last_hb) >= 40.0:
            last_hb = now
            print(
                f'[sb:{style:14s}] F{floor+1:02d} hb {now-t0:4.0f}s | cells={len(cells):4d} '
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

        cur_act, hold = sample_vec(np.arange(n_envs, dtype=np.int32))
        B_LEN = 200 if is_boss else 140
        act_buf = np.zeros((n_envs, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            a_out = cur_act.copy()
            # Pulse B every other tick (continuous snow stream + snowball kicks!) and release A on hold==1
            if st % 2 == 1:
                a_out[a_out >= 27] -= 27
            a_out[(hold == 1) & ((a_out % 27) >= 9)] -= 9
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()

            mode = ram[:, I_MODE].astype(np.int32)
            pause = ram[:, I_PAUSE].astype(np.int32)
            fl_c = ram[:, I_FLOOR].astype(np.int32)
            flags_c = ram[:, I_FLAGS].astype(np.int32)
            lives_raw = ram[:, I_LIVES].astype(np.int32)
            en_c = ram[:, I_ENEM].astype(np.int32)

            p1f0 = prev_ram[:, SL_FLG][:, 0]
            p1f1 = ram[:, SL_FLG][:, 0]
            p1s0 = prev_ram[:, SL_ST][:, 0]
            p1s1 = ram[:, SL_ST][:, 0]
            dying0 = (prev_ram[:, I_MODE] == 5) & ((p1f0 == 0xFF) | ((p1s0 >= 0x12) & (p1s0 <= 0x15)))
            dying1 = (mode == 5) & ((p1f1 == 0xFF) | ((p1s1 >= 0x12) & (p1s1 <= 0x15)))
            live0 = (prev_ram[:, I_MODE] == 5) & (~dying0) & (prev_ram[:, SL_EX][:, 0] != 0)
            live1 = (mode == 5) & (~dying1) & (ram[:, SL_EX][:, 0] != 0)
            same = cur_alive & (~done_np) & live0 & live1 & (prev_ram[:, I_FLOOR].astype(np.int32) == fl_c)

            ek = np.where(same, np.maximum(0, prev_ram[:, I_ENEM].astype(np.int32) - en_c), 0)
            cur_sk = np.where(done_np | (~live1) | (prev_ram[:, I_FLOOR].astype(np.int32) != fl_c), 99, cur_sk + 1)
            multi = np.where((ek > 0) & ((cur_sk <= 16) | (ek >= 2)), ek, 0)
            cur_sk = np.where(ek > 0, 0, cur_sk)

            pot0 = prev_ram[:, I_POT].astype(np.int32) & 0x0F
            pot1 = ram[:, I_POT].astype(np.int32) & 0x0F
            new_p = pot1 & (~pot0)
            pot_cnt = np.where(same, ((new_p & 1) != 0).astype(np.int32) + ((new_p & 2) != 0).astype(np.int32)
                               + ((new_p & 4) != 0).astype(np.int32) + ((new_p & 8) != 0).astype(np.int32), 0)
            px1 = ram[:, SL_EX][:, 0].astype(np.int32)
            py1 = ram[:, SL_EY][:, 0].astype(np.int32)

            ef0 = prev_ram[:, SL_FLG][:, 2:16]
            ef1 = ram[:, SL_FLG][:, 2:16]
            ey1 = ram[:, SL_EY][:, 2:16].astype(np.int32)
            ex1 = ram[:, SL_EX][:, 2:16].astype(np.int32)
            kicked = np.where(same, np.sum((ef1 == 0xD4) & (ef0 != 0xD4), axis=1), 0)
            active_e = (ef1 == 0xC0) | (ef1 == 0xC4)
            near = live1 & np.any(active_e & ((np.abs(ex1 - px1[:, None]) + np.abs(ey1 - py1[:, None])) <= 36), axis=1)
            died = cur_alive & live0 & dying1

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((ek > 0) | (kicked > 0) | (~live1), 0, cur_idle + 1)

            cur_M[:, M_LIVE] += (cur_alive & live1).astype(np.float32)
            cur_M[:, M_KILLS] += ek.astype(np.float32)
            cur_M[:, M_MULTI] += multi.astype(np.float32)
            cur_M[:, M_KICK] += kicked.astype(np.float32)
            cur_M[:, M_POTS] += pot_cnt.astype(np.float32)
            cur_M[:, M_POT_T] += (cur_alive & live1 & (pot1 != 0)).astype(np.float32)
            cur_M[:, M_UPPER] += (cur_alive & live1 & (py1 < 120)).astype(np.float32)
            cur_M[:, M_JUMPS] += (same & (p1s1 == 0x0A) & (p1s0 != 0x0A)).astype(np.float32)
            cur_M[:, M_NEAR] += (cur_alive & near).astype(np.float32)
            cur_M[:, M_DEATHS] += died.astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, (lives_raw & 0x7F).astype(np.float32), cur_M[:, M_LIVES])

            game_over = ((mode == 5) & ((lives_raw & 0x80) != 0)) | ((flags_c & 0x08) != 0)
            bad_now = cur_alive & (
                game_over
                | (died & ((lives_raw & 0x7F) <= 1))
                | (cur_idle >= 900)
                | ((style == 'purist') & (pot1 != 0))
            )

            if is_final:
                won_now = cur_alive & (~bad_now) & (((flags_c & 0x40) != 0) | ((mode == 5) & (fl_c >= N_FLOORS)) | ((ev_np & 8) != 0))
            else:
                won_now = cur_alive & (~bad_now) & (~done_np) & (mode == 5) & (fl_c == floor + 1)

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
                                f'[sb:{style:14s}] *** F{floor+1:02d} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} mk={cur_M[idx,M_MULTI]:.0f} pot={cur_M[idx,M_POT_T]/lv:.2f} '
                                f'up={cur_M[idx,M_UPPER]/lv:.2f} near={cur_M[idx,M_NEAR]/lv:.2f} ***',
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

            if st % 5 == 4 and len(free_slots) > 32:
                se, ss = [], []
                alive_idx = np.flatnonzero(cur_alive & live1 & (fl_c == floor))
                for i in alive_idx:
                    pv = floor_prog(ram[i])
                    if pv > best_p_seen + 5.0:
                        best_p_seen = pv
                        deadline = max(deadline, time.time() + 90.0)
                    k = (int(pv // 4), int(px1[i]) // 32, int(py1[i]) // 32)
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
        floor=int(floor + 1), steps=int(len(full_a)), score=float(sc_val),
        live=lv, enemies_killed=float(M_end[M_KILLS]), multi_kills=float(M_end[M_MULTI]),
        potion_frac=float(M_end[M_POT_T] / lv), upper_frac=float(M_end[M_UPPER] / lv),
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
            {'snowbros': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        CAP = 4096
        env = RlEnv(
            {'snowbros': n_envs}, device='cpu', seed=seed + SB_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(SB_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        floor_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for fl in range(N_FLOORS):
            ckpt_end = style_dir / f'floor_{fl:02d}_end.npz'
            ckpt_acts = style_dir / f'floor_{fl:02d}_acts.npy'
            ckpt_meta = style_dir / f'floor_{fl:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (fl == N_FLOORS - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                floor_summaries.append(z_info)
                if fl < N_FLOORS - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[sb:{style:14s}] Loaded cached F{fl+1:02d} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            trans_acts = np.zeros(0, dtype=np.int16)
            next_start_rec = None
            for attempt in range(5):
                z_acts, end_rec, z_info, ok_s = search_floor(
                    env, style, fl, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                )
                if not ok_s:
                    print(f'[sb:{style:14s}] F{fl+1:02d} retry {attempt+1}/5...', flush=True)
                    continue
                if fl < N_FLOORS - 1:
                    try:
                        trans_acts, next_start_rec = build_transition_actions(end_rec, fl + 1, lib_path)
                    except RuntimeError as te:
                        print(f'[sb:{style:14s}] F{fl+1:02d} transition retry {attempt+1}/5 ({te})...', flush=True)
                        continue
                ok = True
                break

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear F{fl+1:02d} after 5 attempts')

            if fl < N_FLOORS - 1:
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                floor_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                floor_summaries.append(z_info)

        del env

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'snowbros': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
            end_code=int(end_c), max_level=int(max_lvl), floors=floor_summaries,
        )
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[sb:{style:14s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/snowbros/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(SB_STYLES))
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
        f'Launching {len(jobs)} Snow Bros styles ({min(len(jobs), args.max_workers)} concurrent workers x '
        f'{args.threads_per_worker} OMP threads = {min(len(jobs), args.max_workers)*args.threads_per_worker} CPU threads, 0% GPU)...',
        flush=True,
    )
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=min(len(jobs), args.max_workers)) as pool:
        res = pool.map(run_style_worker, jobs)
    print('\n=== ALL WORKERS FINISHED ===', flush=True)
    for row in res:
        print(f'  {row[0]:14s} | won={row[1]} | {row[2]}', flush=True)


if __name__ == '__main__':
    main()
