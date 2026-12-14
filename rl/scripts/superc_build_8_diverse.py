#!/usr/bin/env python3
"""Super C (NES, All 8 Areas 1..8) High-Contrast 8-Style CPU Route Builder.

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast          : Speedrunner (minimum total decisions across all 8 areas)
  1. careful       : Untouchable survivor (strict 0 deaths across all 8 areas!)
  2. equipped      : Special-weapon specialist (grabs Spread/Machine/Fire/Laser `$B8 != 0` & keeps it!)
  3. default-gun   : Purist rifleman (strictly `$B8 == 0` default rifle, avoids all weapon capsules!)
  4. prone-sniper  : Prone commando (maximizes prone firing `$BA == 5` across side-scrolling areas)
  5. jumper        : Acrobatic jumper (maximizes jumps `$AE & 0x80` rising across side-scrolling areas)
  6. explorer      : Tactical sweeper (maximizes backward/lateral screen sweeping `$CC` decreases)
  7. boss          : High-score destroyer (maximizes total score `$7E3-$7E5`, destroys every turret & enemy)

Key Mechanics (witness-verified):
  - Holding B fires only 1 shot! Rapid fire requires alternating B (`b=1` even / `b=0` odd) every decision.
  - Areas 1,3,4,8 (0,2,3,7): side-scrollers (Area 4 also climbs vertically);
    Areas 2,6 (1,5): top-down overhead (push UP!);
    Area 5 (4): vertical climb (push UP + jump!);
    Area 7 (6): vertical descent (push DOWN + jump to drop through ledges!).
  - Locked rooms & boss fights (`$61 != 0` or `still >= 16`): bounded boss HP climbing via `$0676-$068F`.
  - Non-Game-Over checkpoint deaths are allowed on non-`careful` styles (user rule).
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

SC_STYLES = GAME_STYLES['superc']
SIDE_AREAS = (0, 2, 3, 7)
TOPDOWN_AREAS = (1, 5)
CLIMB_AREAS = (4,)
DESCEND_AREAS = (6,)

SC_RAM_ADDRS = sorted(set([
    0x18, 0x38, 0x50, 0x53, 0x61, 0x64, 0x65, 0x82, 0xA0, 0xAE, 0xB8, 0xBA, 0xCC, 0xFC,
    0x7E3, 0x7E4, 0x7E5,
    *range(0x676, 0x684),  # exact 14-byte enemy/boss HP table ($0676-$0683; $0684+ are NOT HP!)
]))
R_IDX = {a: i for i, a in enumerate(SC_RAM_ADDRS)}
I_M18, I_ROUT, I_LVL, I_LIVES = R_IDX[0x18], R_IDX[0x38], R_IDX[0x50], R_IDX[0x53]
I_LOCK, I_COL, I_SCR, I_YP = R_IDX[0x61], R_IDX[0x64], R_IDX[0x65], R_IDX[0x82]
I_PST, I_AIR, I_WPN, I_POSE, I_PX, I_YSC = (
    R_IDX[0xA0], R_IDX[0xAE], R_IDX[0xB8], R_IDX[0xBA], R_IDX[0xCC], R_IDX[0xFC]
)
I_SC0, I_SC1, I_SC2 = R_IDX[0x7E3], R_IDX[0x7E4], R_IDX[0x7E5]
I_HP0 = R_IDX[0x676]
N_HP = 14

# Metric columns M[N, 10]
M_LIVE, M_JUMPS, M_PRONE, M_BACK, M_WPICK, M_SWPN, M_SCORE, M_DEATHS, M_LIVES, M_WPN_END = range(10)
N_M = 10
M_NAMES = ('live', 'jumps', 'prone_time', 'backward_px', 'weapon_pickups',
           'special_weapon_time', 'score', 'deaths', 'lives_end', 'wpn_end')

# controller.cuh dpad: 0=N, 1=U, 2=UR, 3=R, 4=DR, 5=D, 6=DL, 7=L, 8=UL
# packed: dpad + 9*(a + 3*b)
D_N, D_U, D_UR, D_R, D_DR, D_D, D_DL, D_L, D_UL = range(9)


def _da(d, a=0):
    return d + 9 * a


def style_palette(style: str, stage_idx: int, in_halt: bool = False) -> np.ndarray:
    """Return weighted (dpad + 9*a) actions; B is toggled every decision for rapid fire!"""
    if stage_idx in TOPDOWN_AREAS:
        # Overhead areas (Area 2, Area 6): move UP + left/right, A does nothing
        if style == 'explorer':
            return np.array([_da(D_U), _da(D_U), _da(D_UL), _da(D_UR), _da(D_L), _da(D_L), _da(D_R), _da(D_R), _da(D_D), _da(D_N)], dtype=np.int16)
        if style in ('fast', 'careful'):
            return np.array([_da(D_U), _da(D_U), _da(D_U), _da(D_UL), _da(D_UR), _da(D_L), _da(D_R), _da(D_N), _da(D_D)], dtype=np.int16)
        return np.array([_da(D_U), _da(D_U), _da(D_UL), _da(D_UL), _da(D_UR), _da(D_UR), _da(D_L), _da(D_R), _da(D_D), _da(D_N)], dtype=np.int16)

    if stage_idx in CLIMB_AREAS:
        # Area 5 vertical climb: jump up platforms + shoot up/diagonally!
        base = [_da(D_U), _da(D_UR, 1), _da(D_UL, 1), _da(D_R, 1), _da(D_L, 1),
                _da(D_R), _da(D_L), _da(D_UR), _da(D_UL), _da(D_N, 1), _da(D_N)]
        if style == 'jumper':
            base += [_da(D_R, 1), _da(D_L, 1), _da(D_N, 1)]
        return np.array(base, dtype=np.int16)

    if stage_idx in DESCEND_AREAS:
        # Area 7 vertical descent: DOWN+A drops through platforms, plus left/right & shooting down!
        base = [_da(D_D, 1), _da(D_D, 1), _da(D_DR, 1), _da(D_DL, 1), _da(D_R), _da(D_L),
                _da(D_DR), _da(D_DL), _da(D_D), _da(D_R, 1), _da(D_L, 1), _da(D_N)]
        return np.array(base, dtype=np.int16)

    if in_halt:
        # Locked room / boss fight (side-scrolling):
        # Area 1 helicopter is overhead (D_UR/D_U); Areas 3/4/8 bosses & walls need D_R, D_R+A, D_UR, D_U!
        if stage_idx == 0:
            base = [_da(D_UR), _da(D_UR), _da(D_UR), _da(D_U), _da(D_U), _da(D_U), _da(D_R), _da(D_DR),
                    _da(D_D), _da(D_R, 1), _da(D_L), _da(D_L, 1), _da(D_N, 1), _da(D_N)]
        else:
            base = [_da(D_R), _da(D_R), _da(D_R, 1), _da(D_R, 1), _da(D_UR), _da(D_UR), _da(D_U), _da(D_U),
                    _da(D_DR), _da(D_D), _da(D_L), _da(D_L, 1), _da(D_N, 1), _da(D_N)]
        if style == 'prone-sniper':
            base += [_da(D_D), _da(D_D)]
        elif style == 'jumper' and stage_idx != 3:
            base += [_da(D_U), _da(D_U), _da(D_R, 1), _da(D_N, 1), _da(D_L, 1)]
        return np.array(base, dtype=np.int16)

    # Side-scrolling areas (Areas 1, 3, 4, 8):
    if style == 'fast':
        base = [_da(D_R), _da(D_R), _da(D_R), _da(D_R, 1), _da(D_R, 1), _da(D_UR), _da(D_DR),
                _da(D_N, 1), _da(D_U), _da(D_D), _da(D_L), _da(D_D, 1)]
        if stage_idx == 3:  # Area 4 has elevator/vertical sections
            base += [_da(D_L, 1)]
        return np.array(base, dtype=np.int16)
    if style == 'careful':
        return np.array([_da(D_R), _da(D_R), _da(D_R), _da(D_R, 1), _da(D_R, 1), _da(D_UR), _da(D_DR),
                         _da(D_D), _da(D_L), _da(D_L, 1), _da(D_U), _da(D_D, 1)], dtype=np.int16)
    if style == 'equipped':
        # Shoot upward/diagonally to pop flying weapon capsules + collect them!
        return np.array([_da(D_R), _da(D_R), _da(D_UR), _da(D_UR), _da(D_U), _da(D_R, 1), _da(D_R, 1),
                         _da(D_DR), _da(D_L), _da(D_L, 1), _da(D_D), _da(D_D, 1)], dtype=np.int16)
    if style == 'default-gun':
        # Avoid shooting/grabbing capsules while still able to clear elevated snipers & turrets!
        return np.array([_da(D_R), _da(D_R), _da(D_R), _da(D_R, 1), _da(D_DR), _da(D_D),
                         _da(D_UR), _da(D_U), _da(D_L), _da(D_L, 1), _da(D_N), _da(D_D, 1)], dtype=np.int16)
    if style == 'prone-sniper':
        # Heavy DOWN (prone firing pose $BA == 5!) while steadily advancing right
        return np.array([_da(D_D), _da(D_D), _da(D_D), _da(D_R), _da(D_R), _da(D_R),
                         _da(D_R, 1), _da(D_DR), _da(D_UR), _da(D_L), _da(D_U)], dtype=np.int16)
    if style == 'jumper':
        # Nonstop acrobatic jumping (A pressed frequently, short holds to re-jump on landing!)
        return np.array([_da(D_R, 1), _da(D_R, 1), _da(D_R, 1), _da(D_N, 1), _da(D_L, 1),
                         _da(D_R), _da(D_R), _da(D_UR), _da(D_DR), _da(D_D, 1)], dtype=np.int16)
    if style == 'explorer':
        # Heavy backward/forward tactical sweeping across the screen
        return np.array([_da(D_R), _da(D_R), _da(D_L), _da(D_L), _da(D_L), _da(D_R, 1),
                         _da(D_L, 1), _da(D_UR), _da(D_DR), _da(D_D), _da(D_D, 1)], dtype=np.int16)
    # boss (max score): spray every angle to destroy every enemy, turret & boss part!
    return np.array([_da(D_R), _da(D_UR), _da(D_UR), _da(D_U), _da(D_DR), _da(D_R, 1),
                     _da(D_R, 1), _da(D_L), _da(D_L, 1), _da(D_D), _da(D_D, 1)], dtype=np.int16)


def bcd_score(r0, r1, r2):
    """Vectorized 3-byte BCD score (x10) from $7E3, $7E4, $7E5."""
    def _b(x):
        xi = x.astype(np.int32)
        return ((xi >> 4) & 0xF) * 10 + (xi & 0xF)
    return (_b(r2) * 10000 + _b(r1) * 100 + _b(r0)) * 10


def score_vec(style: str, M: np.ndarray, steps: np.ndarray, start_wpn: float = 0.0) -> np.ndarray:
    live = np.maximum(1.0, M[..., M_LIVE])
    swpn_f = M[..., M_SWPN] / live
    prone_f = M[..., M_PRONE] / live
    deaths = M[..., M_DEATHS]
    lives = M[..., M_LIVES]
    wpn_end = M[..., M_WPN_END]

    if style == 'fast':
        return -steps + 80.0 * lives - 60.0 * deaths
    if style == 'careful':
        return -4000.0 * deaths + 200.0 * lives + 120.0 * (wpn_end > 0) - 0.02 * steps
    if style == 'equipped':
        lost = np.where((start_wpn > 0) & (wpn_end == 0), 1.0, 0.0)
        return (1400.0 * swpn_f + 600.0 * (wpn_end > 0) + 180.0 * M[..., M_WPICK]
                - 1200.0 * lost - 500.0 * deaths + 120.0 * lives - 0.01 * steps)
    if style == 'default-gun':
        return (-2500.0 * swpn_f - 1500.0 * M[..., M_WPICK] - 1000.0 * (wpn_end > 0)
                - 80.0 * deaths + 100.0 * lives - 0.02 * steps)
    if style == 'prone-sniper':
        return 1800.0 * prone_f - 80.0 * deaths + 100.0 * lives - 0.01 * steps
    if style == 'jumper':
        return 25.0 * M[..., M_JUMPS] - 80.0 * deaths + 100.0 * lives - 0.01 * steps
    if style == 'explorer':
        return 0.6 * np.minimum(M[..., M_BACK], 6000.0) - 80.0 * deaths + 100.0 * lives - 0.01 * steps
    # boss: max total score!
    return 0.08 * M[..., M_SCORE] + 150.0 * (wpn_end > 0) - 80.0 * deaths + 100.0 * lives - 0.005 * steps


def search_sc_stage(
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
    pal_scroll = style_palette(style, stage_idx, in_halt=False)
    pal_halt = style_palette(style, stage_idx, in_halt=True)
    pal_elev = np.array([_da(D_U), _da(D_UR), _da(D_UL), _da(D_R), _da(D_L), _da(D_R, 1),
                         _da(D_L, 1), _da(D_N, 1), _da(D_UR, 1), _da(D_UL, 1), _da(D_D), _da(D_DR), _da(D_N)], dtype=np.int16)
    # Overhead/ceiling boss aim (Area 7 yp>=12 ceiling alien boss + Area 5 scr>=6 floating skull boss!)
    pal_boss_up = np.array([_da(D_U), _da(D_U), _da(D_U), _da(D_UR), _da(D_UR), _da(D_UL), _da(D_UL),
                            _da(D_R), _da(D_L), _da(D_R, 1), _da(D_L, 1), _da(D_N, 1), _da(D_D)], dtype=np.int16)
    # Horizontal side-scroll palette for Area 5 top-of-mountain (scr >= 2)
    pal_a5_horiz = style_palette(style, 0, in_halt=False)
    # Fast forward-running palette for Area 8 looping corridor (scr 11..12, lock==0) so no style stalls in corridor!
    pal_a8_corr = np.array([_da(D_R), _da(D_R), _da(D_R), _da(D_R, 1), _da(D_R, 1),
                            _da(D_UR), _da(D_DR), _da(D_U), _da(D_L, 1)], dtype=np.int16)
    rng = np.random.default_rng(seed + stage_idx * 197 + SC_STYLES.index(style) * 983)

    # Fast-forward any stage-start cutscene until player control (rout==3 & pstate==2)
    intro_list = []
    env_pre = RlEnv({'superc': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                    level_cap=68, level_slots=64, pictures=False, lib_path=REPO / 'rl/build/librlenv_cpu.so')
    env_pre.bind_ram(SC_RAM_ADDRS)
    env_pre.set_restore_exact(True)
    env_pre.set_allow_skip(False)
    slotlib.write(env_pre, 0, [0], start_rec)
    w1 = np.zeros(68); w1[0] = 1.0
    env_pre.set_level_plan(0, 1.0, w1)
    env_pre.start()
    for _ in range(180):
        r0 = env_pre.ram[0].numpy()
        if int(r0[I_M18]) == 4 and int(r0[I_ROUT]) == 3 and int(r0[I_PST]) == 2:
            break
        env_pre.actions[0] = 0
        env_pre.step()
        intro_list.append(0)
        if bool(env_pre.done[0].item()):
            intro_list.clear()
            break
    if intro_list:
        env_pre.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        start_rec_eff = slotlib.read(env_pre, 0, [64])
    else:
        start_rec_eff = start_rec
    del env_pre
    intro_btns = np.array(intro_list, dtype=np.int16)

    slotlib.write(env, 0, [ROOT], start_rec_eff)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    # Strict 0-death on careful & equipped (so equipped never drops its special weapon!); allow non-Game-Over deaths on others
    env.set_only_kill(style not in ('careful', 'equipped'))
    env.set_allow_skip(False)
    env.set_episode_level_end(stage_idx if stage_idx < 7 else -1)
    env.start()

    start_wpn = float(env.ram[0, I_WPN].item())
    start_lives = float(env.ram[0, I_LIVES].item())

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
    slot_M[ROOT, M_LIVES] = start_lives
    slot_M[ROOT, M_WPN_END] = start_wpn
    slot_still = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_scr = np.zeros(CAP, dtype=np.int32)
    slot_yp = np.zeros(CAP, dtype=np.int32)
    # Anti-farming locked-room boss HP tracker per slot: tracks MINIMUM HP ever reached per slot (cur_hmin)!
    # Respawning/regenerating cannons (e.g. Area 3 16-HP pods) can only be scored ONCE; real boss core HP always advances!
    slot_hmax = np.zeros((CAP, N_HP), dtype=np.int32)
    slot_hmin = np.zeros((CAP, N_HP), dtype=np.int32)
    slot_hpprev = np.zeros((CAP, N_HP), dtype=np.int32)
    slot_hkey = np.full(CAP, -1, dtype=np.int32)
    slot_hdmg = np.zeros(CAP, dtype=np.int32)
    next_slot = ROOT + 1

    ROLL_MAX = 620  # burst (<=160) + up to 460 steps for boss explosion + walk-off + next-area card!
    cur_buf = np.zeros((n_envs, ROLL_MAX), dtype=np.int16)

    best_sol = None  # (score, buttons, M_vec, won_flag)
    t0 = time.time()
    t_first_sol = None
    last_hb = t0
    best_prog_seen = 0.0

    def reconstruct(nid: int, tail: np.ndarray | None = None) -> np.ndarray:
        parts = []
        n = int(nid)
        while n > 0:
            parts.append(node_actions[n])
            n = node_parent[n]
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
            if style == 'equipped' and start_wpn == 0 and best_sol[2][M_WPN_END] == 0:
                pb_lim = phase_b_s * 2.0
            if (now - t_first_sol) >= pb_lim:
                break
        elif (now - t0) >= phase_a_max_s:
            break

        if (now - last_hb) >= 45.0:
            act_tmp = np.fromiter(cell_to_slot.values(), dtype=np.int32, count=len(cell_to_slot))
            bi = act_tmp[int(np.argmax(slot_prog[act_tmp]))]
            hps_bi = [(j, int(slot_hpprev[bi, j])) for j in range(N_HP) if int(slot_hpprev[bi, j]) > 1]
            print(f'[sc:{style:12s}] A{stage_idx+1} hb {now-t0:4.0f}s | cells={len(cell_to_slot):4d}/{CAP} '
                  f'prog={slot_prog[bi]:.3f} scr={slot_scr[bi]:2d} yp={slot_yp[bi]:2d} still={slot_still[bi]:3d} '
                  f'hdmg={int(slot_hdmg[bi]):3d} lives={int(slot_M[bi, M_LIVES])} wpn={int(slot_M[bi, M_WPN_END])} '
                  f'hp={hps_bi[:6]} sol={"YES" if best_sol else "no"}', flush=True)
            last_hb = now

        act_sl = np.fromiter(cell_to_slot.values(), dtype=np.int32, count=len(cell_to_slot))
        progs = slot_prog[act_sl]
        max_p = float(progs.max())
        vis_c = slot_visits[act_sl].astype(np.float64)
        gap = np.maximum(0.0, max_p - progs)
        in_b = best_sol is not None

        live_s = np.maximum(1.0, slot_M[act_sl, M_LIVE])
        swpn_s = slot_M[act_sl, M_SWPN] / live_s
        prone_s = slot_M[act_sl, M_PRONE] / live_s
        wpn_e = slot_M[act_sl, M_WPN_END]
        lives_s = np.maximum(0.5, slot_M[act_sl, M_LIVES] + 1.0)
        deaths_s = slot_M[act_sl, M_DEATHS]

        idle_pen = np.power(np.maximum(0.03, 1.0 - slot_idle[act_sl].astype(np.float64) / 1720.0), 2.0)
        if not in_b:
            g_k = 2.0 if style in ('careful', 'equipped') else 4.5
            fw = np.exp(-gap * g_k) * np.power(np.minimum(lives_s, 5.0), 1.3) * idle_pen
            if style == 'careful':
                fw *= np.where(deaths_s == 0, 1.0, 0.01)
            elif style == 'equipped':
                # Strongly prefer Spread (wpn==2) & Fire (wpn==4) over slow Laser (wpn==3)!
                fw *= np.where((wpn_e == 2) | (wpn_e == 130), 8.0, np.where(wpn_e > 0, 3.0, 0.5))
            elif style == 'default-gun':
                fw *= np.where((wpn_e == 0) & (slot_M[act_sl, M_WPICK] == 0), 1.0, 0.005)
            elif style == 'prone-sniper':
                fw *= 1.0 + 3.0 * prone_s
            elif style == 'jumper':
                fw *= 1.0 + 0.015 * np.minimum(slot_M[act_sl, M_JUMPS], 200.0)
            elif style == 'explorer':
                fw *= 1.0 + 0.002 * np.minimum(slot_M[act_sl, M_BACK], 2000.0)
            elif style == 'boss':
                fw *= 1.0 + 0.0002 * slot_M[act_sl, M_SCORE]
            elif style == 'fast':
                fw *= 1.0 / (1.0 + 0.001 * slot_steps[act_sl])
        else:
            fw = np.exp(-gap * 3.0) * np.power(np.minimum(lives_s, 5.0), 1.2)
            if style == 'careful':
                fw *= np.where(deaths_s == 0, 1.0, 0.005)
            elif style == 'equipped':
                fw *= 0.2 + 8.0 * swpn_s + 4.0 * (wpn_e > 0)
            elif style == 'default-gun':
                fw *= np.where((wpn_e == 0) & (slot_M[act_sl, M_WPICK] == 0), 1.0, 0.002)
            elif style == 'prone-sniper':
                fw *= 0.2 + 8.0 * prone_s
            elif style == 'jumper':
                fw *= 1.0 + 0.12 * slot_M[act_sl, M_JUMPS]
            elif style == 'explorer':
                fw *= 1.0 + 0.004 * np.minimum(slot_M[act_sl, M_BACK], 4000.0)
            elif style == 'boss':
                fw *= 1.0 + 0.0005 * slot_M[act_sl, M_SCORE]
            elif style == 'fast':
                fw *= 1.0 / (1.0 + 0.004 * slot_steps[act_sl])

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
        cur_parent_node = slot_to_node[cur_parent_sl].copy()

        cur_M = slot_M[cur_parent_sl].copy()
        cur_prog = slot_prog[cur_parent_sl].copy()
        cur_still = slot_still[cur_parent_sl].copy()
        cur_idle = slot_idle[cur_parent_sl].copy()
        cur_hmax = slot_hmax[cur_parent_sl].copy()
        cur_hmin = slot_hmin[cur_parent_sl].copy()
        cur_hpprev = slot_hpprev[cur_parent_sl].copy()
        cur_hkey = slot_hkey[cur_parent_sl].copy()
        cur_hdmg = slot_hdmg[cur_parent_sl].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        prev_ram = env.ram.numpy().copy()
        prev_scroll_key = (prev_ram[:, I_SCR].astype(np.int32) * 32 + prev_ram[:, I_COL].astype(np.int32)
                           + prev_ram[:, I_YP].astype(np.int32) * 240 + prev_ram[:, I_YSC].astype(np.int32))
        prev_sc = bcd_score(prev_ram[:, I_SC0], prev_ram[:, I_SC1], prev_ram[:, I_SC2])
        base_step = slot_steps[cur_parent_sl].copy()

        hold_lo = 1 if (style == 'jumper' and stage_idx != 3) else (3 if style == 'fast' else 2)
        hold_hi = 5 if (style == 'jumper' and stage_idx != 3) else (14 if style == 'fast' else 10)
        cur_da = rng.choice(pal_scroll, size=n_envs)
        cur_hold = rng.integers(hold_lo, hold_hi, size=n_envs)
        burst = int(rng.integers(140, 260)) if stage_idx == 7 else int(rng.integers(90, 160))
        st = 0
        while st < ROLL_MAX:
            if not cur_alive.any():
                break
            m18_p = prev_ram[:, I_M18]
            rt_p = prev_ram[:, I_ROUT]
            pst_p = prev_ram[:, I_PST]
            lock_p = prev_ram[:, I_LOCK]

            if st >= burst:
                # Keep stepping during stage-clear fanfare, walk-off, OR active boss-explosion wait (<=90 steps)!
                hp_p = prev_ram[:, I_HP0:I_HP0 + N_HP].astype(np.int32)
                boss_alive_p = ((cur_hmax >= 6) & (hp_p > 1)).any(axis=1)
                boss_just_died = (cur_hdmg >= 18) & (~boss_alive_p) & (st < burst + 90)
                in_clear = cur_alive & (m18_p == 4) & (
                    ((rt_p != 3) & (rt_p != 6) & (rt_p != 7))
                    | ((rt_p == 3) & (pst_p != 2) & (pst_p != 4) & (pst_p != 5))
                    | ((rt_p == 3) & (pst_p == 2) & boss_just_died)
                )
                if not in_clear.any():
                    break
                cur_alive &= in_clear

            in_elev = (stage_idx == 3) & (prev_ram[:, I_SCR] == 4) & (prev_ram[:, I_YP] > 0)
            in_boss_up = ((stage_idx == 6) & (prev_ram[:, I_YP] >= 12)) | ((stage_idx == 4) & (prev_ram[:, I_SCR] >= 6))
            in_a5_horiz = (stage_idx == 4) & (prev_ram[:, I_SCR] >= 2) & (prev_ram[:, I_SCR] < 6)
            in_a8_corr = (stage_idx == 7) & (prev_ram[:, I_SCR] >= 11) & (prev_ram[:, I_SCR] <= 12) & (lock_p == 0)
            in_halt = (~in_elev) & (~in_boss_up) & (~in_a5_horiz) & (~in_a8_corr) & (
                (lock_p != 0) | (cur_still >= 24) | ((stage_idx == 0) & (prev_ram[:, I_SCR] >= 13))
            )
            ch = cur_hold <= 0
            if ch.any():
                ch_e = ch & in_elev
                ch_u = ch & in_boss_up
                ch_a5 = ch & in_a5_horiz
                ch_a8 = ch & in_a8_corr
                ch_h = ch & in_halt
                ch_s = ch & (~in_elev) & (~in_boss_up) & (~in_a5_horiz) & (~in_a8_corr) & (~in_halt)
                if ch_e.any():
                    cur_da[ch_e] = rng.choice(pal_elev, size=int(ch_e.sum()))
                if ch_u.any():
                    cur_da[ch_u] = rng.choice(pal_boss_up, size=int(ch_u.sum()))
                if ch_a5.any():
                    cur_da[ch_a5] = rng.choice(pal_a5_horiz, size=int(ch_a5.sum()))
                if ch_a8.any():
                    cur_da[ch_a8] = rng.choice(pal_a8_corr, size=int(ch_a8.sum()))
                if ch_h.any():
                    cur_da[ch_h] = rng.choice(pal_halt, size=int(ch_h.sum()))
                if ch_s.any():
                    cur_da[ch_s] = rng.choice(pal_scroll, size=int(ch_s.sum()))
                cur_hold[ch] = rng.integers(hold_lo, hold_hi, size=int(ch.sum()))
            cur_hold -= 1

            # Witness-verified rapid fire: toggle B=1 on even steps, B=0 on odd steps!
            # During boss-explosion walk-off (st >= burst and rout==3), gently push forward until rout==4!
            odd_even = ((base_step + st) & 1) == 0
            b_btn = np.where(odd_even, 1, 0)
            fwd_d = D_U if stage_idx in (TOPDOWN_AREAS + CLIMB_AREAS) else (D_D if stage_idx in DESCEND_AREAS else D_R)
            post_act = np.where((rt_p == 3) & (pst_p == 2), fwd_d + 27 * b_btn, 0)
            cur_act = np.where(st < burst, cur_da + 27 * b_btn, post_act).astype(np.int16)

            env.actions.copy_(torch.from_numpy(cur_act))
            env.step()

            ram_now = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            parts_p = env.parts[:, 0].numpy()
            ev_np = env.events.numpy().astype(np.int32)
            info_end = env.info[:, 2].numpy().astype(np.int32)
            cur_buf[:, st] = cur_act

            # NOTE: With only_kill=True (non-careful styles, allowing non-Game-Over checkpoint deaths),
            # rlenv_core.cuh suppresses done_np on level_clear / game_over / stall / win!
            # Event bits (reward10.cuh): 1=Skip, 2=Level, 4=Death, 8=Won, 16=GameOver, 32=Stall.
            lvl_now = ram_now[:, I_LVL].astype(np.int32)
            rt_now = ram_now[:, I_ROUT].astype(np.int32)
            m18_now = ram_now[:, I_M18].astype(np.int32)
            # Track reward10's stall timer (resets on parts_p>0, level, or death; limit = 1800 decs = 120s)
            cur_idle = np.where((parts_p > 1e-7) | ((ev_np & (2 | 4)) != 0), 0, cur_idle + 1)
            bad_end_now = cur_alive & (
                ((ev_np & (1 | 16 | 32)) != 0)
                | ((cur_idle >= 1550) & (rt_now == 3))
                | ((m18_now == 4) & ((rt_now == 5) | (rt_now == 6) | (rt_now == 7)))
            )
            stage_cleared = np.zeros(n_envs, dtype=bool)
            if stage_idx < 7:
                stage_cleared = cur_alive & (~bad_end_now) & (
                    (done_np & ((info_end == 2) | (info_end == 6)))
                    | (((ev_np & 2) != 0) & (lvl_now >= stage_idx + 1))
                    | ((m18_now == 4) & (rt_now == 3) & (lvl_now == stage_idx + 1))
                )
            s8_won = np.zeros(n_envs, dtype=bool)
            if stage_idx == 7:
                # Witness-verified Super C true ending: $18==4 and ($38==8 credits OR ($38==4 and $50==7 Kimkoh dead!))
                s8_won = cur_alive & (~bad_end_now) & (
                    ((ev_np & 8) != 0)
                    | (done_np & (info_end == 2))
                    | ((m18_now == 4) & ((rt_now == 8) | ((rt_now == 4) & (lvl_now == 7))))
                )
                if s8_won.any() and best_sol is None:
                    idx0 = int(np.flatnonzero(s8_won)[0])
                    print(f'[sc:{style:12s}] *** KIMKOH DEFEATED! m18={m18_now[idx0]} '
                          f'rout={rt_now[idx0]} lvl={lvl_now[idx0]} scr={ram_now[idx0, I_SCR]} ***', flush=True)

            live_step = cur_alive & (~done_np) & (~stage_cleared) & (~s8_won) & (~bad_end_now)
            if live_step.any():
                r0, r1 = prev_ram, ram_now
                valid1 = live_step & (r1[:, I_M18] == 4) & (r1[:, I_ROUT] == 3) & (r1[:, I_PST] == 2)
                valid0 = live_step & (r0[:, I_M18] == 4) & (r0[:, I_ROUT] == 3) & (r0[:, I_PST] == 2)
                both_v = valid1 & valid0

                skey1 = (r1[:, I_SCR].astype(np.int32) * 32 + r1[:, I_COL].astype(np.int32)
                         + r1[:, I_YP].astype(np.int32) * 240 + r1[:, I_YSC].astype(np.int32))
                cur_still = np.where(valid1 & (skey1 == prev_scroll_key), cur_still + 1, np.where(valid1, 0, cur_still))
                prev_scroll_key = skey1

                # Anti-farming locked-room boss damage tracker ($0676..$0683):
                # During vertical shafts (A4 elevator, A5 climb, A7 descent) require cur_still >= 24 so vertical traversal
                # always dominates; at actual boss rooms (A1..A8 bosses, A4 scr>=5, A5 scr>=6, A7 yp>=12) activate immediately!
                in_vshaft = (
                    ((stage_idx == 3) & (r1[:, I_SCR] == 4) & (r1[:, I_YP] > 0))
                    | ((stage_idx == 4) & (r1[:, I_SCR] < 6))
                    | ((stage_idx == 6) & (r1[:, I_YP] < 12))
                )
                halt_now = valid1 & (
                    ((r1[:, I_LOCK] != 0) & ((~in_vshaft) | (cur_still >= 24)))
                    | ((stage_idx == 4) & (r1[:, I_SCR] >= 6))
                    | ((stage_idx == 6) & (r1[:, I_YP] >= 12))
                    | ((stage_idx == 7) & (r1[:, I_SCR] >= 11))
                )
                boss_delta = np.zeros(n_envs, dtype=np.float32)
                if halt_now.any():
                    hp1 = r1[:, I_HP0:I_HP0 + N_HP].astype(np.int32)
                    h_id = r1[:, I_SCR].astype(np.int32) * 16 + r1[:, I_YP].astype(np.int32)
                    for i in np.flatnonzero(halt_now):
                        if cur_hkey[i] != h_id[i]:
                            cur_hkey[i] = h_id[i]
                            valid_hp = (hp1[i] >= 4) & (hp1[i] <= 180)
                            cur_hmax[i] = np.where(valid_hp, hp1[i], 0)
                            cur_hmin[i] = np.where(valid_hp, hp1[i], 0)
                            cur_hpprev[i] = np.where(hp1[i] <= 180, hp1[i], 0)
                            cur_hdmg[i] = 0
                        else:
                            # Ignore shielded/invulnerable sentinel values (>180, e.g. 240/241)
                            us = hp1[i] <= 180
                            new_boss = us & (hp1[i] >= 4) & (hp1[i] > cur_hmax[i])
                            if new_boss.any():
                                # One-time bonus when Kimkoh (A8 scr>=16, slot 13) finishes rising & becomes hittable (240->48)!
                                if stage_idx == 7 and int(r1[i, I_SCR]) >= 16 and new_boss[13]:
                                    boss_delta[i] += 0.50
                                cur_hmax[i] = np.where(new_boss, hp1[i], cur_hmax[i])
                                cur_hmin[i] = np.where(new_boss, hp1[i], cur_hmin[i])
                            hi = (cur_hmax[i] >= 4) & us
                            n_hp = np.maximum(1, np.minimum(cur_hmax[i], hp1[i]))
                            p_hp = np.maximum(1, np.minimum(cur_hmax[i], cur_hpprev[i]))
                            # Only score genuine new minimum HP reached via plausible step damage (<=24 HP/step)
                            is_dmg = hi & (n_hp < cur_hmin[i]) & (p_hp >= n_hp) & ((p_hp - n_hp) <= 24)
                            if is_dmg.any():
                                d_arr = np.where(is_dmg, cur_hmin[i] - n_hp, 0)
                                cur_hmin[i] = np.where(is_dmg, n_hp, cur_hmin[i])
                                cur_hdmg[i] += int(d_arr.sum())
                                # Main boss cores (>=24 HP) get high weight over minor turrets/pods (Kimkoh A8 scr>=16 gets 0.15)!
                                hi_w = 0.15 if (stage_idx == 7 and int(r1[i, I_SCR]) >= 16) else 0.035
                                w_arr = np.where(cur_hmax[i] >= 24, hi_w, 0.012)
                                boss_delta[i] += float((d_arr * w_arr).sum())
                            cur_hpprev[i] = np.where(us, hp1[i], cur_hpprev[i])

                sc1 = bcd_score(r1[:, I_SC0], r1[:, I_SC1], r1[:, I_SC2])
                dsc = np.maximum(0, sc1 - prev_sc)
                cur_M[:, M_SCORE] += np.where(live_step & (dsc <= 50000), dsc, 0).astype(np.float32)
                prev_sc = sc1

                cur_M[:, M_DEATHS] += ((ev_np & 4) != 0).astype(np.float32)
                cur_M[:, M_LIVES] = np.where(valid1, r1[:, I_LIVES].astype(np.float32), cur_M[:, M_LIVES])
                wpn1 = r1[:, I_WPN].astype(np.int32)
                wpn0 = r0[:, I_WPN].astype(np.int32)
                cur_M[:, M_WPN_END] = np.where(valid1, wpn1.astype(np.float32), cur_M[:, M_WPN_END])

                cur_M[:, M_LIVE] += valid1.astype(np.float32)
                cur_M[:, M_PRONE] += (valid1 & (r1[:, I_POSE] == 5)).astype(np.float32)
                cur_M[:, M_SWPN] += (valid1 & (wpn1 != 0)).astype(np.float32)
                air1 = (r1[:, I_AIR] & 0x80) != 0
                air0 = (r0[:, I_AIR] & 0x80) != 0
                cur_M[:, M_JUMPS] += (both_v & air1 & (~air0)).astype(np.float32)
                cur_M[:, M_WPICK] += (both_v & (wpn1 != 0) & (wpn1 != wpn0)).astype(np.float32)
                if stage_idx in SIDE_AREAS:
                    dx = r0[:, I_PX].astype(np.int32) - r1[:, I_PX].astype(np.int32)
                    cur_M[:, M_BACK] += np.where(both_v & (dx > 0) & (dx < 32), dx, 0).astype(np.float32)

                # On deaths (non-careful), do NOT inflate cur_prog during respawn frames!
                # Weight scroll/climb/descend progress 6x so advancing screens always outranks minor enemy kills!
                # In Area 8's looping corridor (scr 11..12, lock==0), reward actively moving RIGHT (D_R/D_UR/D_DR)
                # while cur_idle < 1000 so every style charges through scr=11..12 straight into Kimkoh (scr=16)!
                d_cur = cur_act % 9
                moving_r = (d_cur == D_R) | (d_cur == D_UR) | (d_cur == D_DR)
                a8_corr = np.where(
                    (stage_idx == 7) & (r1[:, I_SCR] >= 11) & (r1[:, I_SCR] <= 12) & (r1[:, I_LOCK] == 0)
                    & moving_r & (cur_idle < 1350),
                    0.005, 0.0
                )
                cur_prog = np.where(live_step & valid1, cur_prog + 6.0 * np.maximum(0.0, parts_p) + boss_delta + a8_corr, cur_prog)
                best_prog_seen = max(best_prog_seen, float(cur_prog[live_step].max()))

                # Compact checkpoint saving with in-place emu_slot reuse!
                if st < burst:
                    tot_st_vec = base_step + (st + 1)
                    sc_vec = score_vec(style, cur_M, tot_st_vec.astype(np.float64), start_wpn=start_wpn)
                    save_e, save_s = [], []
                    seen_sl: set[int] = set()
                    qscr = r1[:, I_SCR].astype(np.int32) * 4 + (r1[:, I_COL].astype(np.int32) // 8)
                    qyp = r1[:, I_YP].astype(np.int32) * 4 + (r1[:, I_YSC].astype(np.int32) // 60)
                    qx = r1[:, I_PX].astype(np.int32) // 86
                    qp_h = np.floor(cur_prog * 40.0).astype(np.int32)
                    for i in np.flatnonzero(valid1):
                        if style == 'equipped':
                            sb = 1 if wpn1[i] != 0 else 0
                        elif style == 'default-gun':
                            sb = 0 if (wpn1[i] == 0 and cur_M[i, M_WPICK] == 0) else 1
                        elif style == 'careful':
                            sb = 0 if cur_M[i, M_DEATHS] == 0 else 1
                        else:
                            sb = 1 if int(r1[i, I_LIVES]) >= 2 else 0
                        if stage_idx == 7 and int(r1[i, I_SCR]) in (11, 12) and int(r1[i, I_LOCK]) == 0:
                            ckey = (3, int(r1[i, I_SCR]), int(tot_st_vec[i] // 30), int(qx[i]), sb)
                        elif halt_now[i]:
                            if stage_idx == 3 and int(r1[i, I_SCR]) == 4 and int(r1[i, I_YP]) > 0:
                                ckey = (2, int(qyp[i]), int(qp_h[i] // 2), int(qx[i]), sb)
                            elif stage_idx == 7 and int(r1[i, I_SCR]) >= 16:
                                k_vuln = 1 if int(r1[i, I_HP0 + 13]) <= 180 and int(r1[i, I_HP0 + 13]) >= 2 else 0
                                ckey = (4, k_vuln, int(qp_h[i]), int(qx[i]), sb)
                            else:
                                ckey = (1, int(r1[i, I_SCR]) * 16 + int(r1[i, I_YP]), int(qp_h[i]), int(qx[i]), sb)
                        else:
                            ckey = (0, int(qscr[i]), int(qyp[i]), int(qx[i]), sb)
                        sl = -1
                        if ckey not in cell_to_slot:
                            if next_slot < CAP - 4:
                                sl = next_slot
                                next_slot += 1
                                cell_to_slot[ckey] = sl
                        else:
                            old_sl = cell_to_slot[ckey]
                            idle_ok = in_b or (int(cur_idle[i]) <= int(slot_idle[old_sl]) + 80)
                            if old_sl != ROOT and old_sl not in seen_sl and idle_ok and sc_vec[i] > slot_score[old_sl] + (1.5 if in_b else 12.0):
                                sl = old_sl
                        if sl >= 0 and sl not in seen_sl:
                            seen_sl.add(sl)
                            nid = len(node_parent)
                            node_parent.append(int(cur_parent_node[i]))
                            node_actions.append(cur_buf[i, :st + 1].copy())
                            slot_to_node[sl] = nid
                            slot_prog[sl] = float(cur_prog[i])
                            slot_scr[sl] = int(r1[i, I_SCR])
                            slot_yp[sl] = int(r1[i, I_YP])
                            slot_score[sl] = float(sc_vec[i])
                            slot_steps[sl] = int(tot_st_vec[i])
                            slot_visits[sl] = 0
                            slot_M[sl] = cur_M[i]
                            slot_still[sl] = int(cur_still[i])
                            slot_idle[sl] = int(cur_idle[i])
                            slot_hmax[sl] = cur_hmax[i]
                            slot_hmin[sl] = cur_hmin[i]
                            slot_hpprev[sl] = cur_hpprev[i]
                            slot_hkey[sl] = cur_hkey[i]
                            slot_hdmg[sl] = cur_hdmg[i]
                            save_e.append(int(i))
                            save_s.append(sl)
                    if save_e:
                        env.place_save(0, torch.tensor(save_e, dtype=torch.int32), torch.tensor(save_s, dtype=torch.int32))

            just_done = cur_alive & (done_np | stage_cleared | s8_won | bad_end_now)
            if just_done.any():
                for i in np.flatnonzero(just_done):
                    cur_alive[i] = False
                    if stage_cleared[i] or s8_won[i]:
                        sol_btns = reconstruct(int(cur_parent_node[i]), cur_buf[i, :st + 1].copy())
                        sc = float(score_vec(style, cur_M[i], np.float64(len(sol_btns)), start_wpn=start_wpn))
                        won_f = bool(s8_won[i] or stage_idx == 7)
                        if best_sol is None or sc > best_sol[0]:
                            best_sol = (sc, sol_btns, cur_M[i].copy(), won_f)
                            if t_first_sol is None:
                                t_first_sol = time.time()

            prev_ram = ram_now.copy()
            st += 1

    if best_sol is None:
        raise RuntimeError(f'SuperC [{style}] failed to clear Area {stage_idx+1} in {phase_a_max_s:.0f}s '
                           f'(cells={len(cell_to_slot)}, best_prog={best_prog_seen:.2f})')

    _, sol_btns, sol_m_vec, won_flag = best_sol
    sol_m = {name: float(sol_m_vec[k]) for k, name in enumerate(M_NAMES)}

    # Replay-verify and capture exact next-area start state!
    env_v = RlEnv({'superc': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                  level_cap=68, level_slots=64, pictures=False, lib_path=REPO / 'rl/build/librlenv_cpu.so')
    env_v.bind_ram(SC_RAM_ADDRS)
    env_v.set_restore_exact(True)
    env_v.set_allow_skip(False)
    slotlib.write(env_v, 0, [0], start_rec)
    w1 = np.zeros(68); w1[0] = 1.0
    env_v.set_level_plan(0, 1.0, w1)
    env_v.start()
    end_rec = None
    verified_won = won_flag
    v_end_c = 0
    for b in sol_btns:
        env_v.actions[0] = int(b)
        env_v.step()
        if int(env_v.events[0].item()) & 8:
            verified_won = True
        if bool(env_v.done[0].item()):
            v_end_c = int(env_v.info[0, 2].item())
            verified_won = verified_won or (v_end_c == 2)
            break
    if v_end_c in (1, 3, 4):
        raise RuntimeError(f'SuperC [{style}] Area {stage_idx+1} replay failed with end_code={v_end_c} (len={len(sol_btns)})')
    if not verified_won and stage_idx < 7:
        v_lvl = int(env_v.ram[0, I_LVL].item())
        if v_lvl != stage_idx + 1:
            raise RuntimeError(f'SuperC [{style}] Area {stage_idx+1} replay ended at lvl={v_lvl} != {stage_idx+1}')
        env_v.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        end_rec = slotlib.read(env_v, 0, [64])
    return sol_btns, end_rec, sol_m, verified_won


def worker_build_style(args_tuple):
    style = args_tuple[0]
    try:
        return _worker_build_style_inner(args_tuple)
    except Exception as e:
        print(f'[sc:{style:12s}] ERROR: {e}\n{traceback.format_exc()}', flush=True)
        return style, {'error': str(e)}


def _worker_build_style_inner(args_tuple):
    style, out_root, phase_a_max_s, phase_b_s, n_envs, seed, max_stages = args_tuple
    os.environ['NES_ROM_DIR'] = os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')
    omp_t = max(1, int(os.environ.get('OMP_NUM_THREADS', '5')))
    torch.set_num_threads(omp_t)

    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    lib_path = REPO / 'rl/build/librlenv_cpu.so'

    env0 = RlEnv({'superc': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                 level_cap=68, level_slots=64, pictures=False, lib_path=lib_path)
    env0.start()
    env0.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
    cur_start = slotlib.read(env0, 0, [64])
    del env0

    env = RlEnv({'superc': n_envs}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=4096, level_slots=64, pictures=False, lib_path=lib_path)
    env.bind_ram(SC_RAM_ADDRS)

    all_btns = []
    t_all = time.time()
    for stg in range(max_stages):
        stg_file = style_dir / f'stage_{stg:02d}_end.npz'
        if stg_file.exists():
            d = np.load(stg_file, allow_pickle=True)
            btns = d['buttons'].astype(np.int16)
            all_btns.append(btns)
            if stg < 7:
                cur_start = {k: d[f'end_{k}'] for k in slotlib.FIELDS}
            print(f'[sc:{style:12s}] A{stg+1} RESUMED ({len(btns):4d} decs)', flush=True)
            continue

        pa = phase_a_max_s * (1.8 if stg >= 3 else 1.0)
        pb = phase_b_s

        t_s = time.time()
        btns, end_rec, m, won_f = search_sc_stage(env, style, stg, cur_start, pa, pb, seed)
        dt = time.time() - t_s
        for j in range(stg + 1, 8):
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
            f'[sc:{style:12s}] A{stg+1} CLEAR {dt:5.1f}s | decs={len(btns):4d} '
            f'score={int(m["score"]):6d} deaths={int(m["deaths"])} lives={int(m["lives_end"])} '
            f'wpn={int(m["wpn_end"])} swpn={m["special_weapon_time"]/live:.2f} '
            f'prone={m["prone_time"]/live:.2f} jumps={int(m["jumps"]):3d} back={int(m["backward_px"]):4d}',
            flush=True,
        )

    full_btns = np.concatenate(all_btns).astype(np.int16)
    from scripts.multigame_build_routes import build_route_windows
    meta = build_route_windows('superc', full_btns, style_dir, win_len=400, win_stride=250, exact_boot=True)
    meta['total_search_seconds'] = round(time.time() - t_all, 1)
    meta['style'] = style
    (style_dir / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'[sc:{style:12s}] === DONE ({max_stages} areas): {meta} ===', flush=True)
    return style, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=REPO / 'runs/rl/superc/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(SC_STYLES))
    ap.add_argument('--phase-a-max', type=float, default=300.0)
    ap.add_argument('--phase-b', type=float, default=25.0)
    ap.add_argument('--n-envs', type=int, default=40)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max-stages', type=int, default=8)
    ap.add_argument('--seed', type=int, default=300)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(s, str(args.out_dir), args.phase_a_max, args.phase_b, args.n_envs,
             args.seed + i * 31, args.max_stages)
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
