#!/usr/bin/env python3
"""Final Mission / S.C.A.T. (All 5 Stages -> routine == 12) High-Contrast 8-Style CPU Route Builder.

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast          : Speedrunner (minimum total decisions — shreds mid-stage halts & bosses fastest)
  1. careful       : Untouchable survivor (target 0 hits taken across all 5 stages!)
  2. attacker      : Trigger-happy hunter (alternating rapid-B every decision, max kills + shots)
  3. low-attacker  : Pacifist dodger (0 shots during scrolling, alternating B ONLY during mandatory boss halts!)
  4. upper         : High-altitude flyer (stays in upper half y < 128 across all 5 stages)
  5. lower         : Low-altitude flyer (stays in lower half y >= 128 across all 5 stages)
  6. frontline     : Aggressive point-blank (stays in right half x >= 128)
  7. backline      : Rear-screen sniper (stays in left half x < 128)

Key Game Mechanics (witness-verified):
  - Rapid fire requires alternating B every decision (`b=1` on even steps, `b=0` on odd steps):
    ~4x higher fire rate (11 shots / 20 decs) vs holding B or turbo-B (3 shots / 20 decs)!
  - `b=0` fires strictly 0 shots (used by `low-attacker` during scrolling).
  - Stage 3 (0-based stage 2) end boss (ship on left) ONLY takes damage facing left (`$006B & 3 == 2`).
  - Stage-clear tally cutscene (`routine in (9, 10, 1, 0, 2, 3)` + `pg==0`) takes ~113 decisions:
    never cut a burst mid-transition!
  - Win = `routine == 12` (`kEndWon == 2`) after defeating Stage 5's boss.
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
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

FM_STYLES = GAME_STYLES['finalmission']

FM_RAM_ADDRS = sorted(set([
    0x02, 0x03, 0x0E, 0x1C, 0x1E, 0x38, 0x4D, 0x4E, 0x4F, 0x6B, 0x85,
    0x8A, 0x8B, 0x8C, 0x3E6, 0x40A, 0x40E, 0x40F, 0x52E, 0x52F,
    *range(0x4A0, 0x4C0),  # 32-byte object HP table for mid-boss & end-boss HP climbing!
]))
R_IDX = {a: i for i, a in enumerate(FM_RAM_ADDRS)}
I_M02, I_M03, I_PAUSE = R_IDX[0x02], R_IDX[0x03], R_IDX[0x0E]
I_LIFE, I_STAGE, I_ROUT = R_IDX[0x1C], R_IDX[0x1E], R_IDX[0x38]
I_SCRL, I_COL, I_PG = R_IDX[0x4D], R_IDX[0x4E], R_IDX[0x4F]
I_FACE, I_DYING = R_IDX[0x6B], R_IDX[0x85]
I_SC0, I_SC1, I_SC2 = R_IDX[0x8A], R_IDX[0x8B], R_IDX[0x8C]
I_PY, I_PX = R_IDX[0x3E6], R_IDX[0x40A]
I_SX0, I_SX1 = R_IDX[0x40E], R_IDX[0x40F]
I_SV0, I_SV1 = R_IDX[0x52E], R_IDX[0x52F]
I_HP0 = R_IDX[0x4A0]

# Metrics vector M[N, 9]
M_LIVE, M_KILLS, M_HITS, M_UPPER, M_LEFT, M_SHOTS, M_TURNS, M_FLEFT, M_LIFE_END = range(9)
N_M = 9
M_NAMES = ('live', 'kills', 'hits_taken', 'upper_time', 'left_time',
           'shots_fired', 'turns', 'facing_left_time', 'life_end')

# dpad indices in controller.cuh: 0=None, 1=U, 2=UR, 3=R, 4=DR, 5=D, 6=DL, 7=L, 8=UL
# Packed action: dpad + 9 * (a + 3 * b)
D_N, D_U, D_UR, D_R, D_DR, D_D, D_DL, D_L, D_UL = range(9)


def dir_palette(style: str, in_halt: bool = False, face_left_boss: bool = False) -> np.ndarray:
    """Return weighted d-pad directions (0..8) for scrolling vs boss-halt."""
    if in_halt:
        # Neutral full-screen mobility during brief boss halts (~5% of stage) so upper/frontline can hit
        # lower-half mid-boss weak spots (e.g. S3 pg=17:9 y=114..161) quickly without camping at the ceiling!
        # ONLY Stage 3's END boss (pg>=24) is on the left (face==2); all other bosses are on the right.
        if face_left_boss:
            base = [D_L, D_L, D_L, D_UL, D_UL, D_DL, D_DL, D_U, D_U, D_D, D_D, D_N, D_R]
        else:
            base = [D_R, D_R, D_UR, D_UR, D_DR, D_DR, D_U, D_U, D_D, D_D, D_N, D_L, D_UL, D_DL]
        return np.array(base, dtype=np.int16)

    if style == 'upper':
        return np.array([D_U, D_U, D_U, D_UR, D_UR, D_UL, D_UL, D_R, D_L, D_N, D_D], dtype=np.int16)
    if style == 'lower':
        return np.array([D_D, D_D, D_D, D_D, D_DR, D_DR, D_DL, D_DL, D_R, D_L, D_N, D_U], dtype=np.int16)
    if style == 'frontline':
        return np.array([D_R, D_R, D_R, D_UR, D_UR, D_DR, D_DR, D_U, D_D, D_N, D_L], dtype=np.int16)
    if style == 'backline':
        return np.array([D_L, D_L, D_L, D_UL, D_UL, D_DL, D_DL, D_U, D_D, D_N, D_R], dtype=np.int16)
    if style == 'low-attacker':
        # Pure evasion: agile all-direction dodging
        return np.array([D_U, D_D, D_L, D_R, D_UR, D_DR, D_UL, D_DL, D_N], dtype=np.int16)
    if style == 'attacker':
        # Sweep screen aggressively facing both ways to hunt every wave
        return np.array([D_U, D_D, D_UR, D_DR, D_UL, D_DL, D_R, D_L, D_R, D_U, D_D], dtype=np.int16)
    # fast / careful: balanced full mobility
    return np.array([D_N, D_U, D_D, D_L, D_R, D_UR, D_DR, D_UL, D_DL, D_R, D_UR, D_DR], dtype=np.int16)


def score_vec(style: str, M: np.ndarray, steps: np.ndarray) -> np.ndarray:
    live = np.maximum(1.0, M[..., M_LIVE])
    upper_f = M[..., M_UPPER] / live
    left_f = M[..., M_LEFT] / live
    kills = M[..., M_KILLS]
    hits = M[..., M_HITS]
    shots = M[..., M_SHOTS]
    life_end = M[..., M_LIFE_END]

    if style == 'fast':
        return -steps + 140.0 * np.minimum(life_end, 3.0) - 15.0 * hits
    if style == 'careful':
        return -1200.0 * hits + 60.0 * np.minimum(life_end, 8.0) - 0.02 * steps
    if style == 'attacker':
        return 35.0 * kills + 0.5 * shots + 140.0 * np.minimum(life_end, 3.0) - 10.0 * hits - 0.01 * steps
    if style == 'low-attacker':
        return -120.0 * kills - 2.0 * shots + 500.0 * np.minimum(life_end, 3.0) - 250.0 * hits - 0.01 * steps
    if style == 'upper':
        return 1200.0 * upper_f + 160.0 * np.minimum(life_end, 3.0) - 20.0 * hits - 0.01 * steps
    if style == 'lower':
        return 1200.0 * (1.0 - upper_f) + 160.0 * np.minimum(life_end, 3.0) - 20.0 * hits - 0.01 * steps
    if style == 'frontline':
        return 1200.0 * (1.0 - left_f) + 160.0 * np.minimum(life_end, 3.0) - 20.0 * hits - 0.01 * steps
    # backline
    return 1200.0 * left_f + 0.5 * np.minimum(M[..., M_TURNS], 100.0) + 160.0 * np.minimum(life_end, 3.0) - 20.0 * hits - 0.01 * steps


def search_fm_stage(
    env: RlEnv,
    style: str,
    stage_idx: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64
    pal_scroll = dir_palette(style, in_halt=False, face_left_boss=False)
    pal_halt_r = dir_palette(style, in_halt=True, face_left_boss=False)
    pal_halt_l = dir_palette(style, in_halt=True, face_left_boss=True)
    rng = np.random.default_rng(seed + stage_idx * 173 + FM_STYLES.index(style) * 991)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_only_kill(False)
    env.set_allow_skip(False)
    env.set_episode_level_end(stage_idx)
    env.start()

    # Separate immutable Python action-tree nodes (`node_id`) from reusable emulator slots (`emu_slot` in 64..CAP-1)!
    # Reusing `emu_slot` when improving an existing cell prevents slot exhaustion on long stages (S3/S4/S5) & attacker!
    cell_to_slot: dict[tuple, int] = {(-1, -1, -1, -1, -1): ROOT}
    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_prog = np.full(CAP, -1.0, dtype=np.float32)
    slot_prog[ROOT] = 0.0
    slot_score = np.full(CAP, -1e9, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.int32)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_M[ROOT, M_LIFE_END] = float(env.ram[0, I_LIFE].item())
    slot_still = np.zeros(CAP, dtype=np.int32)
    next_slot = ROOT + 1

    ROLL_MAX = 560  # burst (<=220) + up to 340 steps for boss-explosion (~100) + tally/card (~113)!
    cur_buf = np.zeros((n_envs, ROLL_MAX), dtype=np.int16)

    best_sol = None  # (score, buttons, M_vec, won_flag)
    t0 = time.time()
    t_first_sol = None
    last_hb = t0
    best_prog_seen = 0.0
    slot_pg = np.zeros(CAP, dtype=np.int32)
    slot_col = np.zeros(CAP, dtype=np.int32)

    def boss_slot_hp(ram_arr: np.ndarray) -> np.ndarray:
        """Exact witness-verified boss weak-spot HP from $04A0-$04BF (undiluted by indestructible parts!)."""
        hp = ram_arr[:, I_HP0:I_HP0 + 32].astype(np.int32)
        if stage_idx == 2:
            # S3 mid-boss (pg==17): slots 13+14 (48+192=240); S3 end-boss (pg>=24): slots 11+13+14 (42+48+46=136)
            pg = ram_arr[:, I_PG]
            return np.where(pg >= 24, hp[:, 11] + hp[:, 13] + hp[:, 14],
                            np.where(pg == 17, hp[:, 13] + hp[:, 14], 0))
        if stage_idx in (0, 1, 3, 4):
            # S1 (96), S2 (64), S4 (192, slots 13/14 are indestructible 240!), S5 (216) -> all in slot 10!
            return np.where(ram_arr[:, I_SCRL] == 0, hp[:, 10], 0)
        return np.zeros(len(ram_arr), dtype=np.int32)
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

    while True:
        now = time.time()
        if best_sol is not None:
            pb_lim = phase_b_s
            if style == 'careful' and best_sol[2][M_HITS] > 0:
                pb_lim = phase_b_s * 2.0
            if (now - t_first_sol) >= pb_lim:
                break
        elif (now - t0) >= phase_a_max_s:
            break

        if (now - last_hb) >= 45.0:
            act_tmp = np.fromiter(cell_to_slot.values(), dtype=np.int32, count=len(cell_to_slot))
            bi = act_tmp[int(np.argmax(slot_prog[act_tmp]))]
            print(f'[fm:{style:12s}] S{stage_idx+1} hb {now-t0:4.0f}s | cells={len(cell_to_slot):4d}/{CAP} '
                  f'prog={slot_prog[bi]:.3f} pg={slot_pg[bi]:2d}:{slot_col[bi]:2d} still={slot_still[bi]:3d} '
                  f'life={int(slot_M[bi, M_LIFE_END])} sol={"YES" if best_sol else "no"}', flush=True)
            last_hb = now

        act_sl = np.fromiter(cell_to_slot.values(), dtype=np.int32, count=len(cell_to_slot))
        progs = slot_prog[act_sl]
        max_p = float(progs.max())
        vis_c = slot_visits[act_sl].astype(np.float64)
        gap = np.maximum(0.0, max_p - progs)
        in_b = best_sol is not None

        live_s = np.maximum(1.0, slot_M[act_sl, M_LIVE])
        upper_s = slot_M[act_sl, M_UPPER] / live_s
        left_s = slot_M[act_sl, M_LEFT] / live_s
        hits_s = slot_M[act_sl, M_HITS]
        kills_s = slot_M[act_sl, M_KILLS]
        life_s = np.maximum(1.0, slot_M[act_sl, M_LIFE_END])

        if not in_b:
            # Strongly favor high-HP branches (life**1.5) so every style enters mid/end bosses with 3-6 HP!
            fw = np.exp(-gap * 14.0) * np.power(np.minimum(life_s, 6.0), 1.5)
            if style == 'careful':
                fw *= np.where(hits_s == 0, 1.0, 0.02 / (1.0 + hits_s))
            elif style == 'attacker':
                fw *= 1.0 + 0.02 * np.minimum(kills_s, 250.0)
            elif style == 'low-attacker':
                fw *= (1.0 / (1.0 + 0.08 * kills_s)) * np.where(hits_s == 0, 2.0, 0.4 / (1.0 + hits_s))
            elif style == 'upper':
                fw *= 0.1 + 5.0 * upper_s
            elif style == 'lower':
                fw *= 0.1 + 5.0 * (1.0 - upper_s)
            elif style == 'frontline':
                fw *= 0.1 + 5.0 * (1.0 - left_s)
            elif style == 'backline':
                fw *= 0.1 + 5.0 * left_s
            elif style == 'fast':
                fw *= 1.0 / (1.0 + 0.0005 * slot_steps[act_sl])
        else:
            fw = np.exp(-gap * 4.0) * np.power(np.minimum(life_s, 6.0), 1.2)
            if style == 'careful':
                fw *= np.where(hits_s == 0, 1.0, 0.005 / (1.0 + hits_s))
            elif style == 'attacker':
                fw *= 1.0 + 0.25 * kills_s
            elif style == 'low-attacker':
                fw *= 1.0 / (1.0 + 1.0 * kills_s)
            elif style == 'upper':
                fw *= 0.05 + 8.0 * upper_s
            elif style == 'lower':
                fw *= 0.05 + 8.0 * (1.0 - upper_s)
            elif style == 'frontline':
                fw *= 0.05 + 8.0 * (1.0 - left_s)
            elif style == 'backline':
                fw *= 0.05 + 8.0 * left_s
            elif style == 'fast':
                fw *= 1.0 / (1.0 + 0.002 * slot_steps[act_sl])

        fw = np.maximum(1e-6, fw) / np.power(vis_c + 1.0, 0.75)
        w.fill(0.0)
        w[act_sl] = fw / fw.sum()
        env.set_level_plan(0, 1.0, w)

        env.kill.fill_(1)
        env.actions.fill_(0)
        env.step()
        env.kill.fill_(0)

        cur_parent_sl = env.cur_start.numpy().astype(np.int32)
        cur_parent_sl = np.where(cur_parent_sl < ROOT, ROOT, cur_parent_sl)
        np.add.at(slot_visits, cur_parent_sl, 1)
        # Snapshot immutable parent node IDs before any emu_slot overwrites happen during this rollout!
        cur_parent_node = slot_to_node[cur_parent_sl].copy()

        cur_M = slot_M[cur_parent_sl].copy()
        cur_prog = slot_prog[cur_parent_sl].copy()
        cur_still = slot_still[cur_parent_sl].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()
        prev_pos = prev_ram[:, I_PG].astype(np.int32) * 32 + prev_ram[:, I_COL].astype(np.int32)
        prev_sc = (prev_ram[:, I_SC0].astype(np.int32)
                   + (prev_ram[:, I_SC1].astype(np.int32) << 8)
                   + (prev_ram[:, I_SC2].astype(np.int32) << 16)) * 10
        base_step = slot_steps[cur_parent_sl].copy()

        cur_dir = rng.choice(pal_scroll, size=n_envs)
        cur_hold = rng.integers(3, 14, size=n_envs)
        # low-attacker: 85% pure 0-shot pacifist dodging, 15% rare burst-fire ONLY to breach mandatory
        # destructible screen-wide walls (e.g. Stage 3 pg=8:19)! Still heavily penalized by score_vec (-120/kill).
        cur_fire = (rng.random(n_envs) < 0.18) if style == 'low-attacker' else np.ones(n_envs, dtype=bool)
        burst = int(rng.integers(140, 220))
        st = 0
        while st < ROLL_MAX:
            if not cur_alive.any():
                break
            r_prev = prev_ram[:, I_ROUT]
            m_prev = prev_ram[:, I_M02]
            dy_prev = prev_ram[:, I_DYING]
            pg_prev = prev_ram[:, I_PG]
            scrl_prev = prev_ram[:, I_SCRL]

            if st >= burst:
                b_hp_prev = boss_slot_hp(prev_ram)
                # Keep stepping during stage-clear tally, card load, AND 80-120 step post-boss explosion (scrl==0 & boss_hp==0)!
                in_clear = cur_alive & (m_prev == 4) & (dy_prev == 0) & (
                    (r_prev == 9) | (r_prev == 10) | (r_prev == 1) | (r_prev == 0)
                    | (r_prev == 2) | (r_prev == 3) | (r_prev == 12)
                    | ((r_prev == 4) & ((pg_prev == 0) | ((scrl_prev == 0) & (b_hp_prev == 0) & (cur_still >= 20))))
                )
                if not in_clear.any():
                    break
                cur_alive &= in_clear

            # Normal scrolling ticks +1 col every 4 decisions -> real halt is scrl==0 OR cur_still >= 12 (48 frames frozen)!
            in_halt = (scrl_prev == 0) | (cur_still >= 12)
            is_s3_end_boss = in_halt & (stage_idx == 2) & (pg_prev >= 24)
            ch = cur_hold <= 0
            if ch.any():
                ch_hl = ch & is_s3_end_boss
                ch_hr = ch & in_halt & (~is_s3_end_boss)
                ch_s = ch & (~in_halt)
                if ch_hl.any():
                    cur_dir[ch_hl] = rng.choice(pal_halt_l, size=int(ch_hl.sum()))
                if ch_hr.any():
                    cur_dir[ch_hr] = rng.choice(pal_halt_r, size=int(ch_hr.sum()))
                if ch_s.any():
                    cur_dir[ch_s] = rng.choice(pal_scroll, size=int(ch_s.sum()))
                if style == 'low-attacker':
                    cur_fire[ch] = rng.random(int(ch.sum())) < 0.18
                cur_hold[ch] = rng.integers(3, 14, size=int(ch.sum()))
            cur_hold -= 1

            # Witness-verified rapid fire: toggle B=1 on even global steps, B=0 on odd global steps (~4x rate)!
            # low-attacker: mostly b=0 during scrolling (rare burst ONLY to breach mandatory walls), full B at halts!
            odd_even = ((base_step + st) & 1) == 0
            if style == 'low-attacker':
                b_btn = np.where((in_halt | cur_fire) & odd_even, 1, 0)
            else:
                b_btn = np.where(odd_even, 1, 0)
            cur_act = np.where(st < burst, cur_dir + 27 * b_btn, 0).astype(np.int16)

            env.actions.copy_(torch.from_numpy(cur_act))
            env.step()

            ram_now = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            parts_p = env.parts[:, 0].numpy()
            info_end = env.info[:, 2].numpy().astype(np.int32)
            cur_buf[:, st] = cur_act

            live_step = cur_alive & (~done_np)
            if live_step.any():
                r0, r1 = prev_ram, ram_now
                game1 = (r1[:, I_M02] == 4) & (r1[:, I_M03] == 0)
                game0 = (r0[:, I_M02] == 4) & (r0[:, I_M03] == 0)
                play1 = live_step & game1 & (r1[:, I_ROUT] == 4) & (r1[:, I_PG] >= 1) & (r1[:, I_DYING] == 0) & (r1[:, I_PAUSE] == 0)
                play0 = live_step & game0 & (r0[:, I_ROUT] == 4) & (r0[:, I_PG] >= 1) & (r0[:, I_DYING] == 0) & (r0[:, I_PAUSE] == 0)
                both_p = play1 & play0

                pos1 = r1[:, I_PG].astype(np.int32) * 32 + r1[:, I_COL].astype(np.int32)
                dp = pos1 - prev_pos
                cur_still = np.where(play1 & (dp == 0), cur_still + 1, np.where(play1, 0, cur_still))
                prev_pos = pos1

                sc1 = (r1[:, I_SC0].astype(np.int32)
                       + (r1[:, I_SC1].astype(np.int32) << 8)
                       + (r1[:, I_SC2].astype(np.int32) << 16)) * 10
                cur_M[:, M_KILLS] += (both_p & ((sc1 - prev_sc) >= 50)).astype(np.float32)
                prev_sc = sc1

                life1 = r1[:, I_LIFE].astype(np.int32)
                life0 = r0[:, I_LIFE].astype(np.int32)
                cur_M[:, M_HITS] += np.where(both_p & (life0 > life1), life0 - life1, 0).astype(np.float32)
                cur_M[:, M_LIFE_END] = np.where(play1, life1.astype(np.float32), cur_M[:, M_LIFE_END])

                py = r1[:, I_PY].astype(np.int32)
                px = r1[:, I_PX].astype(np.int32)
                cur_M[:, M_LIVE] += play1.astype(np.float32)
                cur_M[:, M_UPPER] += (play1 & (py < 128)).astype(np.float32)
                cur_M[:, M_LEFT] += (play1 & (px < 128)).astype(np.float32)

                sv0, sv1 = r1[:, I_SV0], r1[:, I_SV1]
                sx0, sx1 = r1[:, I_SX0].astype(np.int32), r1[:, I_SX1].astype(np.int32)
                sh0 = ((sv0 == 0x0A) | (sv0 == 0xF6)) & (sx0 != 0) & (np.abs(sx0 - px) <= 48)
                sh1 = ((sv1 == 0x0A) | (sv1 == 0xF6)) & (sx1 != 0) & (np.abs(sx1 - px) <= 48)
                cur_M[:, M_SHOTS] += (play1 & (sh0 | sh1)).astype(np.float32)

                f1 = r1[:, I_FACE] & 3
                f0 = r0[:, I_FACE] & 3
                cur_M[:, M_FLEFT] += (play1 & (f1 == 2)).astype(np.float32)
                cur_M[:, M_TURNS] += (both_p & ((f1 == 1) | (f1 == 2)) & ((f0 == 1) | (f0 == 2)) & (f1 != f0)).astype(np.float32)

                # Exact witness-verified boss weak-spot HP climbing (ZERO respawn farming, undiluted by indestructible slots!):
                halt_now = (r1[:, I_SCRL] == 0) | (cur_still >= 12)
                bhp0 = boss_slot_hp(r0)
                bhp1 = boss_slot_hp(r1)
                # Strictly positive damage on the real boss slot(s) (each single hit 1..24 HP!)
                boss_dhp = np.where(both_p & halt_now & (bhp0 > 0) & (bhp1 < bhp0) & ((bhp0 - bhp1) <= 32), bhp0 - bhp1, 0)
                # ~200 HP boss -> +0.80 clean bounded progress (40 distinct checkpoints from 100% -> 0% HP!)
                is_mid_halt = halt_now & (r1[:, I_SCRL] != 0)
                p_step = np.where(boss_dhp > 0, 0.004 * boss_dhp,
                                  np.where(is_mid_halt & (parts_p > 0), parts_p * 4.0, parts_p))

                cur_prog = np.where(live_step, cur_prog + p_step, cur_prog)
                best_prog_seen = max(best_prog_seen, float(cur_prog[live_step].max()))

                # Save novel/better checkpoints during normal burst (compact keys -> ~600-900 cells/stage, NEVER fills CAP=4096!)
                if st < burst:
                    tot_st_vec = base_step + (st + 1)
                    sc_vec = score_vec(style, cur_M, tot_st_vec.astype(np.float64))
                    save_e, save_s = [], []
                    seen_sl: set[int] = set()
                    # During scroll: scroll pos // 16 x 3x3 screen grid (~500 cells)
                    # During halt: exact boss weak-spot HP bucket (bhp1 // 10 -> 20 clean buckets!) + fallback qp_h!
                    qpos = pos1 // 16
                    qp_h = np.where(bhp1 > 0, -(bhp1 // 10), np.floor(cur_prog * 50.0).astype(np.int32))
                    qx = px // 86
                    qy = py // 80
                    for i in np.flatnonzero(play1):
                        # Separate low-HP (life<=1) vs healthy (life>=2) slots so a doomed 1-HP state
                        # NEVER overwrites a healthy 3-6 HP checkpoint right before a boss!
                        hp_b = 1 if int(life1[i]) >= 2 else 0
                        if halt_now[i]:
                            ckey = (1, int(qpos[i]), int(qp_h[i]), int(px[i] // 128) * 2 + int(py[i] // 128), int(f1[i]) * 2 + hp_b)
                        else:
                            if style == 'careful':
                                sb = 0 if cur_M[i, M_HITS] == 0 else 1
                            elif style == 'low-attacker':
                                sb = (0 if cur_M[i, M_KILLS] <= 2 else 1) * 2 + hp_b
                            else:
                                sb = hp_b
                            ckey = (0, int(qpos[i]), int(qx[i]), int(qy[i]), sb)
                        # Anti-halt-camping for attacker: during Phase A at halts, prefer faster boss kills (not 10k-step minion farming!)
                        eff_sc = (-float(tot_st_vec[i]) + 200.0 * min(float(life1[i]), 6.0)) if (style == 'attacker' and halt_now[i] and not in_b) else float(sc_vec[i])
                        sl = -1
                        if ckey not in cell_to_slot:
                            if next_slot < CAP - 4:
                                sl = next_slot
                                next_slot += 1
                                cell_to_slot[ckey] = sl
                        else:
                            old_sl = cell_to_slot[ckey]
                            if old_sl != ROOT and old_sl not in seen_sl and eff_sc > slot_score[old_sl] + (1.5 if in_b else 12.0):
                                sl = old_sl  # REUSE emulator slot in-place!
                        if sl >= 0 and sl not in seen_sl:
                            seen_sl.add(sl)
                            nid = len(node_parent)
                            node_parent.append(int(cur_parent_node[i]))
                            node_actions.append(cur_buf[i, :st + 1].copy())
                            slot_to_node[sl] = nid
                            slot_prog[sl] = float(cur_prog[i])
                            slot_pg[sl] = int(r1[i, I_PG])
                            slot_col[sl] = int(r1[i, I_COL])
                            slot_score[sl] = eff_sc
                            slot_steps[sl] = int(tot_st_vec[i])
                            slot_visits[sl] = 0
                            slot_M[sl] = cur_M[i]
                            slot_still[sl] = int(cur_still[i])
                            save_e.append(int(i))
                            save_s.append(sl)
                    if save_e:
                        env.place_save(0, torch.tensor(save_e, dtype=torch.int32), torch.tensor(save_s, dtype=torch.int32))

            just_done = cur_alive & done_np
            if just_done.any():
                for i in np.flatnonzero(just_done):
                    cur_alive[i] = False
                    end_c = int(info_end[i])
                    if end_c in (2, 6):  # kEndWon (2) or kEndLevelClear (6)
                        sol_btns = reconstruct(int(cur_parent_node[i]), cur_buf[i, :st + 1].copy())
                        sc = float(score_vec(style, cur_M[i], np.float64(len(sol_btns))))
                        won_f = (end_c == 2) or (stage_idx == 4)
                        if best_sol is None or sc > best_sol[0]:
                            best_sol = (sc, sol_btns, cur_M[i].copy(), won_f)
                            if t_first_sol is None:
                                t_first_sol = time.time()

            prev_ram = ram_now.copy()
            st += 1

    if best_sol is None:
        raise RuntimeError(f'FinalMission [{style}] failed to clear Stage {stage_idx} in {phase_a_max_s:.0f}s '
                           f'(cells={len(cell_to_slot)}, best_prog={best_prog_seen:.2f})')

    _, sol_btns, sol_m_vec, _ = best_sol
    sol_m = {name: float(sol_m_vec[k]) for k, name in enumerate(M_NAMES)}

    # Replay-verify and capture exact next-stage start state!
    env_v = RlEnv({'finalmission': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
        print(f'[fm:{style:12s}] ERROR: {e}\n{traceback.format_exc()}', flush=True)
        return style, {'error': str(e)}


def _worker_build_style_inner(args_tuple):
    style, out_root, phase_a_max_s, phase_b_s, n_envs, seed, max_stages = args_tuple
    os.environ['NES_ROM_DIR'] = os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')
    omp_t = max(1, int(os.environ.get('OMP_NUM_THREADS', '5')))
    torch.set_num_threads(omp_t)

    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    lib_path = REPO / 'rl/build/librlenv_cpu.so'

    env0 = RlEnv({'finalmission': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                 level_cap=68, level_slots=64, pictures=False, lib_path=lib_path)
    env0.start()
    env0.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
    cur_start = slotlib.read(env0, 0, [64])
    del env0

    env = RlEnv({'finalmission': n_envs}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=4096, level_slots=64, pictures=False, lib_path=lib_path)
    env.bind_ram(FM_RAM_ADDRS)

    all_btns = []
    t_all = time.time()
    for stg in range(max_stages):
        stg_file = style_dir / f'stage_{stg:02d}_end.npz'
        if stg_file.exists():
            d = np.load(stg_file, allow_pickle=True)
            btns = d['buttons'].astype(np.int16)
            all_btns.append(btns)
            if stg < 4:
                cur_start = {k: d[f'end_{k}'] for k in slotlib.FIELDS}
            print(f'[fm:{style:12s}] S{stg+1} RESUMED ({len(btns):5d} decs)', flush=True)
            continue

        # Stages 3, 4, 5 are longer/harder -> give generous budget
        pa = phase_a_max_s * (2.2 if stg >= 2 else 1.0)
        pb = phase_b_s * (1.2 if stg in (0, 1) else 1.0)

        t_s = time.time()
        btns, end_rec, m, won_f = search_fm_stage(env, style, stg, cur_start, pa, pb, seed)
        dt = time.time() - t_s
        for j in range(stg + 1, 5):
            stale = style_dir / f'stage_{j:02d}_end.npz'
            if stale.exists():
                stale.unlink()
        all_btns.append(btns)
        save_d = dict(buttons=btns, meta=json.dumps(dict(stage=stg, decs=len(btns), won=won_f, dt=round(dt, 1), **m)))
        if end_rec is not None:
            for k, v in end_rec.items():
                save_d[f'end_{k}'] = v
        np.savez_compressed(stg_file, **save_d)
        if end_rec is not None:
            cur_start = end_rec
        live = max(1.0, m['live'])
        print(
            f'[fm:{style:12s}] S{stg+1} CLEAR {dt:5.1f}s | decs={len(btns):5d} '
            f'kills={int(m["kills"]):3d} hits={int(m["hits_taken"]):2d} shots={int(m["shots_fired"]):4d} '
            f'upper={m["upper_time"]/live:.2f} left={m["left_time"]/live:.2f} life={int(m["life_end"])}',
            flush=True,
        )

    full_btns = np.concatenate(all_btns).astype(np.int16)
    from scripts.multigame_build_routes import build_route_windows
    meta = build_route_windows('finalmission', full_btns, style_dir, win_len=400, win_stride=250, exact_boot=True)
    meta['total_search_seconds'] = round(time.time() - t_all, 1)
    meta['style'] = style
    (style_dir / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'[fm:{style:12s}] === DONE ({max_stages} stages): {meta} ===', flush=True)
    return style, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=REPO / 'runs/rl/finalmission/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(FM_STYLES))
    ap.add_argument('--phase-a-max', type=float, default=420.0)
    ap.add_argument('--phase-b', type=float, default=35.0)
    ap.add_argument('--n-envs', type=int, default=20)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-stages', type=int, default=5)
    ap.add_argument('--seed', type=int, default=200)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(args.out_dir), args.phase_a_max, args.phase_b, args.n_envs,
             args.seed + i * 29, args.max_stages)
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
