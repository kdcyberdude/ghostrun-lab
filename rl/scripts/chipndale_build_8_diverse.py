#!/usr/bin/env python3
"""Chip 'n Dale Rescue Rangers (NES, Full Game Zone 0 -> B -> D -> F -> G -> H -> I -> J Fat Cat)
High-Contrast 8-Style CPU Route Builder (100% Vectorized Zero-Polyline Boundary-Cell + Corner Frontier).

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU) with `mp.get_context('spawn')`:
  0. fast      : Speedrunner (minimum total decisions across all 8 zones)
  1. careful   : Untouchable survivor (strict 0 deaths across all 8 zones!)
  2. climber   : High-climbing jumper (maximizes climb_px across every zone, 0 deaths so net climb stays huge!)
  3. lowroad   : Low-road dropper (maximizes drop_px across every zone)
  4. explorer  : Full-map sweeper (maximizes backtrack_px across every zone while staying grounded)
  5. patient   : Deliberate observer (maximizes still_frac across every zone)
  6. rusher    : Relentless mover (minimizes still_frac — never idles or pauses!)
  7. boss      : Boss speed-killer (minimizes boss_decisions across all 6 boss fights: 0, B, D, G, I, J)
"""
from __future__ import annotations

import argparse
import json
import math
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

CND_STYLES = GAME_STYLES['chipndale']
BOSS_AREAS = (24, 3, 6, 10, 17, 20, 22)
BOSS_AREA_LUT = np.zeros(256, dtype=bool)
for _ba in BOSS_AREAS:
    BOSS_AREA_LUT[_ba] = True

# Canonical 8-zone winning path: (tag, zone_id, has_boss, boss_area, next_map_dirs, auto_next)
ZONE_PLAN = [
    ('Z0', 0,  True,  24, [7],    False),
    ('ZB', 2,  True,  6,  [5, 7], False),
    ('ZD', 4,  True,  10, [7],    False),
    ('ZF', 6,  False, -1, [5, 7], False),
    ('ZG', 7,  True,  17, [],     True),   # Rocket cutscene auto-enters Zone H!
    ('ZH', 8,  False, -1, [3],    False),
    ('ZI', 9,  True,  20, [3],    False),
    ('ZJ', 10, True,  22, [],     False),  # Final boss: Fat Cat -> won=1!
]

CND_RAM_ADDRS = [0x12, 0x13, 0x2E, 0x31, 0x54, 0x68, 0x6A, 0x6E, 0xEE, 0x510, 0x520, 0x5B6]
R_IDX = {a: i for i, a in enumerate(CND_RAM_ADDRS)}
I_MY, I_MX, I_MODE, I_ZID, I_R54 = R_IDX[0x12], R_IDX[0x13], R_IDX[0x2E], R_IDX[0x31], R_IDX[0x54]
I_XL, I_XH, I_AREA, I_EE, I_YL, I_YH, I_LIVES = (
    R_IDX[0x68], R_IDX[0x6A], R_IDX[0x6E], R_IDX[0xEE], R_IDX[0x510], R_IDX[0x520], R_IDX[0x5B6]
)

M_LIVE, M_BACK, M_CLIMB, M_DROP, M_STILL, M_BOSS, M_DEATHS, M_LIVES = range(8)
N_M = 8


def _s16_vec(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    u = hi.astype(np.int32) * 256 + lo.astype(np.int32)
    return np.where(u >= 32768, u - 65536, u)


def make_palettes(style: str):
    """Style-tuned 4-team specialist palettes (5 x 24 table: 0=runR, 1=runL, 2=nav, 3=crate, 4=boss)."""
    pal_boss = np.array([3, 7, 12, 16, 9, 1, 0, 27, 27, 28, 28, 28, 30, 30, 34, 34, 37, 37, 39, 43, 36, 28, 30, 34], dtype=np.int16)
    pal_crate = np.array([3, 3, 7, 7, 12, 12, 16, 16, 9, 1, 5, 27, 27, 30, 30, 34, 34, 28, 28, 39, 43, 36, 32, 0], dtype=np.int16)

    if style == 'rusher':
        pal_runR = np.array([3, 3, 3, 12, 12, 12, 12, 12] * 3, dtype=np.int16)
        pal_runL = np.array([7, 7, 7, 16, 16, 16, 16, 16] * 3, dtype=np.int16)
        pal_nav = np.array([3, 3, 3, 3, 12, 12, 12, 12, 12, 7, 7, 7, 7, 16, 16, 16, 16, 9, 9, 10, 12, 16, 3, 7], dtype=np.int16)
        pal_crate = np.array([3, 3, 7, 7, 12, 12, 16, 16, 9, 30, 30, 34, 34, 28, 39, 43, 3, 7, 12, 16, 30, 34, 28, 37], dtype=np.int16)
        pal_boss = np.array([3, 7, 12, 16, 9, 28, 28, 30, 30, 34, 34, 37, 37, 39, 43, 28, 30, 34, 12, 16, 3, 7, 28, 37], dtype=np.int16)
    elif style == 'patient':
        pal_runR = np.array([3, 3, 3, 12, 12, 12, 12, 12] * 3, dtype=np.int16)
        pal_runL = np.array([7, 7, 7, 16, 16, 16, 16, 16] * 3, dtype=np.int16)
        pal_nav = np.array([0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 3, 3, 12, 12, 7, 7, 16, 16, 9, 1, 0, 0, 0, 0], dtype=np.int16)
    elif style == 'climber':
        pal_runR = np.array([3, 12, 12, 12, 12, 12, 9, 10] * 3, dtype=np.int16)
        pal_runL = np.array([7, 16, 16, 16, 16, 16, 9, 10] * 3, dtype=np.int16)
        pal_nav = np.array([12, 12, 12, 12, 12, 16, 16, 16, 16, 16, 9, 9, 9, 10, 10, 3, 3, 7, 7, 1, 5, 12, 16, 9], dtype=np.int16)
    elif style == 'lowroad':
        pal_runR = np.array([3, 12, 12, 12, 12, 14, 14, 9] * 3, dtype=np.int16)
        pal_runL = np.array([7, 16, 16, 16, 16, 14, 14, 9] * 3, dtype=np.int16)
        pal_nav = np.array([12, 12, 12, 12, 16, 16, 16, 16, 14, 14, 14, 9, 9, 5, 3, 3, 7, 7, 1, 0, 12, 16, 14, 9], dtype=np.int16)
    elif style == 'explorer':
        pal_runR = np.array([3, 3, 3, 12, 12, 12, 12, 12] * 3, dtype=np.int16)
        pal_runL = np.array([7, 7, 7, 7, 16, 16, 16, 16] * 3, dtype=np.int16)
        pal_nav = np.array([7, 7, 7, 7, 7, 7, 16, 16, 16, 16, 3, 3, 3, 12, 12, 9, 1, 5, 0, 7, 7, 7, 16, 12], dtype=np.int16)
    else:
        pal_runR = np.array([3, 3, 3, 12, 12, 12, 12, 12] * 3, dtype=np.int16)
        pal_runL = np.array([7, 7, 7, 16, 16, 16, 16, 16] * 3, dtype=np.int16)
        pal_nav = np.array([3, 3, 3, 3, 12, 12, 12, 12, 12, 7, 7, 7, 16, 16, 16, 16, 9, 9, 1, 10, 5, 14, 0, 12], dtype=np.int16)
    return np.stack([pal_runR, pal_runL, pal_nav, pal_crate, pal_boss], axis=0)


def style_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[M_LIVE]))
    back = float(M[M_BACK])
    climb = float(M[M_CLIMB])
    drop = float(M[M_DROP])
    still_f = float(M[M_STILL]) / live
    boss_d = float(M[M_BOSS])
    deaths = float(M[M_DEATHS])
    lives_end = float(M[M_LIVES])

    if style == 'fast':
        return -float(steps) + 40.0 * min(lives_end, 3.0)
    if style == 'careful':
        return -50000.0 * deaths + 500.0 * min(lives_end, 5.0) - 0.1 * float(steps)
    if style == 'climber':
        return 4.0 * climb - 0.10 * drop - 3000.0 * deaths - 0.05 * float(steps) + 150.0 * min(lives_end, 3.0)
    if style == 'lowroad':
        return 4.0 * drop - 0.50 * climb + 200.0 * min(lives_end, 1.0) - 0.05 * float(steps)
    if style == 'explorer':
        return 3.5 * back - 0.25 * climb - 0.25 * drop - 0.10 * float(steps) + 50.0 * min(lives_end, 3.0)
    if style == 'patient':
        return 12000.0 * still_f + 1.5 * float(M[M_STILL]) - 0.10 * climb - 0.05 * float(steps) + 50.0 * min(lives_end, 3.0)
    if style == 'rusher':
        return -15000.0 * still_f - 2.0 * float(M[M_STILL]) - 0.10 * climb - 0.15 * float(steps) + 50.0 * min(lives_end, 3.0)
    if style == 'boss':
        return -40.0 * boss_d - 0.05 * climb - 0.10 * float(steps) + 50.0 * min(lives_end, 3.0)
    return -float(steps)


def build_transition_actions(cleared_rec: dict, next_dirs: list[int], auto_next: bool, next_zid: int, lib_path: Path) -> tuple[np.ndarray, dict]:
    e1 = RlEnv(
        {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
    )
    e1.bind_ram(CND_RAM_ADDRS)
    e1.set_restore_exact(True)
    e1.set_allow_skip(False)
    slotlib.write(e1, 0, [64], cleared_rec)
    w1 = np.zeros(68)
    w1[64] = 1.0
    e1.set_level_plan(0, 1.0, w1)
    e1.set_only_kill(True)
    e1.start()

    acts: list[int] = []
    if auto_next:
        for i in range(650):
            r = e1.ram[0].numpy()
            if i > 20 and int(r[I_MODE]) not in (0, 1) and int(r[I_ZID]) == next_zid:
                break
            a = 81 if (i % 12 == 0) else 0
            e1.actions[0] = a
            e1.step()
            acts.append(a)
    else:
        for i in range(250):
            a = 81 if (i % 12 == 0) else 0
            e1.actions[0] = a
            e1.step()
            acts.append(a)
        for d in next_dirs:
            for a in [d] * 6 + [0] * 24:
                e1.actions[0] = a
                e1.step()
                acts.append(a)
        for idx_a, a in enumerate([9] * 6 + [0] * 90):
            r = e1.ram[0].numpy()
            if idx_a >= 8 and int(r[I_MODE]) not in (0, 1) and int(r[I_ZID]) == next_zid:
                break
            e1.actions[0] = a
            e1.step()
            acts.append(a)

    r = e1.ram[0].numpy()
    if int(r[I_MODE]) in (0, 1) or int(r[I_ZID]) != next_zid:
        raise RuntimeError(f'Map transition failed: got mode={int(r[I_MODE])} zid={int(r[I_ZID])}, expected zid={next_zid}')
    e1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
    out_rec = slotlib.read(e1, 0, [65])
    del e1
    return np.array(acts, dtype=np.int16), out_rec


def load_breadcrumbs(path: str | None) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if not path or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text())
    out = {}
    for k_str, pts in raw.items():
        z_s, a_s = k_str.split(':')
        if len(pts) < 2:
            continue
        x0, y0, dx, dy, l2, seg_len, acc = [], [], [], [], [], [], []
        cur = 0.0
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            ddx, ddy = float(bx - ax), float(by - ay)
            L = math.hypot(ddx, ddy)
            if L < 1.0:
                continue
            x0.append(float(ax)); y0.append(float(ay))
            dx.append(ddx); dy.append(ddy)
            l2.append(L * L); seg_len.append(L); acc.append(cur)
            cur += L
        if x0:
            out[(int(z_s), int(a_s))] = (
                np.array(x0, dtype=np.float64), np.array(y0, dtype=np.float64),
                np.array(dx, dtype=np.float64), np.array(dy, dtype=np.float64),
                np.array(l2, dtype=np.float64), np.array(seg_len, dtype=np.float64),
                np.array(acc, dtype=np.float64),
            )
    return out


def bc_progress(bc_segs: dict, z_idx: int, area: int, x: float, y: float, prev_arc: float = 0.0) -> tuple[float, float]:
    """Monotonic lookahead breadcrumb progress (prevents S-curve fold-over on stacked floors!)."""
    segs = bc_segs.get((z_idx, area))
    if segs is None:
        return 0.0, 0.0
    x0, y0, dx, dy, l2, seg_len, acc = segs
    t = np.clip(((x - x0) * dx + (y - y0) * dy) / l2, 0.0, 1.0)
    d2 = (x - (x0 + t * dx)) ** 2 + (y - (y0 + t * dy)) ** 2
    seg_arc = acc + t * seg_len
    # Strict monotonic lookahead window so lower floors can NEVER match stacked upper-floor segments!
    mask = (seg_arc <= prev_arc + 480.0) & (seg_arc >= prev_arc - 260.0)
    if not np.any(mask):
        mask = (seg_arc <= prev_arc + 900.0)
    if np.any(mask):
        cand = np.flatnonzero(mask)
        j = int(cand[int(np.argmin(d2[cand]))])
    else:
        j = int(np.argmin(d2))
    dist = math.sqrt(float(d2[j]))
    raw_arc = float(seg_arc[j])
    new_arc = max(prev_arc, raw_arc) if dist <= 320.0 else prev_arc
    return float(raw_arc - 0.12 * dist), float(new_arc)


def load_witness(path: str | None) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if not path or not Path(path).exists():
        return {}
    z = np.load(path)
    out = {}
    for k in z.files:
        z_s, a_s = k.split('_')
        arr = z[k]
        if len(arr) >= 2:
            out[(int(z_s), int(a_s))] = (
                arr[:, 0].astype(np.int32),
                arr[:, 1].astype(np.int32),
                arr[:, 2].astype(np.int16),
            )
    return out


def search_zone(
    env: RlEnv,
    style: str,
    z_idx: int,
    start_rec: dict,
    phase_a_max_s: float,
    phase_b_s: float,
    seed: int,
    bc_segs: dict | None = None,
    witness: dict | None = None,
    seed_acts: np.ndarray | None = None,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    tag, target_zid, has_boss, boss_area, _, _ = ZONE_PLAN[z_idx]
    is_final = (z_idx == len(ZONE_PLAN) - 1)
    n_envs = env.n
    CAP = env.level_cap
    ROOT = 64

    pal_tbl = make_palettes(style)
    # 5-way specialist split: 20% runR, 20% runL, 20% nav, 40% crate/switch!
    team_map = np.array([0, 1, 2, 3, 3], dtype=np.int32)
    team_id = team_map[np.arange(n_envs) % 5]
    is_crate_env = (team_id == 3)
    # Full-height/distance jumps on runR/runL (hold 6..15) for wide pits on Z0..ZI;
    # Short-to-long hops (hold 2..14) on Zone J (z_idx == 7) so the upper conveyor belt clears low steam pipes!
    if z_idx == 7:
        hold_lo = np.array([2, 2, 3 if style != 'patient' else 6, 2, 2], dtype=np.int32)
        hold_hi = np.array([14, 14, 14 if style != 'patient' else 22, 8, 5], dtype=np.int32)
    else:
        hold_lo = np.array([6, 6, 3 if style != 'patient' else 6, 2, 2], dtype=np.int32)
        hold_hi = np.array([15, 15, 14 if style != 'patient' else 22, 8, 5], dtype=np.int32)
    rng = np.random.default_rng(seed + z_idx * 313 + CND_STYLES.index(style) * 1009)

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(CAP, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    # Only careful enforces strict 0-death; all other styles allow non-Game-Over checkpoint deaths!
    strict_zero_death = (style == 'careful')
    env.set_only_kill(not strict_zero_death)
    env.set_allow_skip(False)
    env.set_episode_level_end(-1)
    env.start()

    r0 = env.ram[0].numpy()
    a0 = int(r0[I_AREA])
    x0 = int(r0[I_XH]) * 256 + int(r0[I_XL])
    y0 = int(_s16_vec(r0[I_YH:I_YH + 1], r0[I_YL:I_YL + 1])[0])
    start_lives = int(r0[I_LIVES]) & 0x7F

    cells: dict[tuple[int, int, int, int], int] = {(a0, x0 // 32, y0 // 32, 0): ROOT}
    free_slots: list[int] = list(range(CAP - 16, ROOT, -1))

    node_parent: list[int] = [-1]
    node_actions: list[np.ndarray] = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32)
    slot_to_node[ROOT] = 0
    slot_x = np.zeros(CAP, dtype=np.int32)
    slot_y = np.zeros(CAP, dtype=np.int32)
    slot_area = np.zeros(CAP, dtype=np.int32)
    slot_eb = np.zeros(CAP, dtype=np.int32)
    slot_prog = np.zeros(CAP, dtype=np.float64)
    slot_arc = np.zeros(CAP, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_idle = np.zeros(CAP, dtype=np.int32)
    slot_visits = np.zeros(CAP, dtype=np.float64)
    slot_tries = np.zeros(CAP, dtype=np.int32)
    slot_surv20 = np.zeros(CAP, dtype=np.int32)
    slot_M = np.zeros((CAP, N_M), dtype=np.float32)
    slot_score = np.full(CAP, -1e12, dtype=np.float64)

    slot_x[ROOT] = x0
    slot_y[ROOT] = y0
    slot_area[ROOT] = a0
    bc_segs = bc_segs or {}
    _p0, _arc0 = bc_progress(bc_segs, z_idx, a0, float(x0), float(y0), 0.0)
    slot_prog[ROOT] = _p0
    slot_arc[ROOT] = _arc0
    slot_M[ROOT, M_LIVES] = float(start_lives)
    slot_score[ROOT] = style_score(style, 0, slot_M[ROOT])

    area_order: dict[int, int] = {a0: 0}
    area_order_lut = np.zeros(256, dtype=np.float64)
    area_order_lut[a0] = 0.0
    best_sol = None
    t0 = time.time()
    deadline = t0 + phase_a_max_s
    t_first_sol = None
    last_hb = t0
    ep_iter = 0
    best_eb_seen = 0
    best_prog_seen = float(slot_prog[ROOT])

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

    # Fast 2-second shift-seeded witness rollout: plays careful's verified zone actions with shifts 0..31
    # (+ mild noise on upper half) directly from ROOT, populating cells along the entire zone AND often
    # clearing Phase A in ~2s so 95% of CPU budget goes purely to Phase B style optimization!
    if seed_acts is not None and len(seed_acts) > 20:
        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)
        s_shifts = np.arange(n_envs, dtype=np.int32) % 64
        s_noisy = (np.arange(n_envs) >= 64)
        s_alive = np.ones(n_envs, dtype=bool)
        s_killed = np.zeros(n_envs, dtype=bool)
        s_seen_exit = np.zeros(n_envs, dtype=bool)
        s_M = np.zeros((n_envs, N_M), dtype=np.float32)
        s_M[:, M_LIVES] = float(start_lives)
        s_arc = np.full(n_envs, slot_arc[ROOT], dtype=np.float64)
        s_age = np.full(n_envs, 20, dtype=np.int32)
        s_prev = env.ram.numpy().copy()
        s_ee_low = (s_prev[:, I_EE].astype(np.int32) < 5)
        T_seed = min(len(seed_acts) + 40, 2900)
        s_buf = np.zeros((n_envs, T_seed), dtype=np.int16)
        pal_flat = pal_tbl[2]
        for st in range(T_seed):
            idx_a = st - s_shifts
            in_r = (idx_a >= 0) & (idx_a < len(seed_acts))
            a_out = np.where(in_r, seed_acts[np.clip(idx_a, 0, len(seed_acts) - 1)], 0).astype(np.int16)
            if np.any(s_noisy & s_alive):
                mut = s_noisy & s_alive & (rng.random(n_envs) < 0.04)
                if np.any(mut):
                    a_out[mut] = pal_flat[rng.integers(0, 24, size=int(mut.sum()))]
            s_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()
            info_end = env.info[:, 2].numpy()
            mode = ram[:, I_MODE]; zid = ram[:, I_ZID]; r54 = ram[:, I_R54]
            ar_c = ram[:, I_AREA].astype(np.int32); ee_c = ram[:, I_EE].astype(np.int32)
            xs_c = ram[:, I_XH].astype(np.int32) * 256 + ram[:, I_XL].astype(np.int32)
            ys_c = _s16_vec(ram[:, I_YH], ram[:, I_YL])
            in_play = (mode != 0) & (mode != 1)
            s_ee_low |= s_alive & in_play & (ee_c < 5)
            s_killed |= s_alive & in_play & s_ee_low & (ee_c >= 5)
            s_seen_exit |= s_alive & in_play & (ar_c == 25)
            m0_r = s_prev[:, I_MODE]; live0 = (m0_r != 0) & (m0_r != 1)
            a0_r = s_prev[:, I_AREA].astype(np.int32)
            s_age = np.where(a0_r == ar_c, s_age + 1, 0)
            s_arc = np.where(a0_r == ar_c, s_arc, 0.0)
            x0_r = s_prev[:, I_XH].astype(np.int32) * 256 + s_prev[:, I_XL].astype(np.int32)
            y0_r = s_prev[:, I_YH].astype(np.int32) * 256 + s_prev[:, I_YL].astype(np.int32)
            y1_u = ram[:, I_YH].astype(np.int32) * 256 + ram[:, I_YL].astype(np.int32)
            same = s_alive & (~done_np) & live0 & in_play & (a0_r == ar_c) & (np.abs(xs_c - x0_r) <= 64) & (np.abs(y1_u - y0_r) <= 64)
            s_M[:, M_LIVE] += (s_alive & in_play).astype(np.float32)
            s_M[:, M_BACK] += np.where(same, np.maximum(0, x0_r - xs_c), 0).astype(np.float32)
            s_M[:, M_CLIMB] += np.where(same, np.maximum(0, y0_r - y1_u), 0).astype(np.float32)
            s_M[:, M_DROP] += np.where(same, np.maximum(0, y1_u - y0_r), 0).astype(np.float32)
            s_M[:, M_STILL] += (same & (xs_c == x0_r) & (y1_u == y0_r)).astype(np.float32)
            is_b_room = BOSS_AREA_LUT[ar_c]
            s_M[:, M_BOSS] += (s_alive & in_play & is_b_room).astype(np.float32)
            l_prev = s_prev[:, I_LIVES] & 0x7F; l_now = ram[:, I_LIVES] & 0x7F
            died_s = s_alive & live0 & (l_now < l_prev)
            s_M[:, M_DEATHS] += died_s.astype(np.float32)
            s_M[:, M_LIVES] = np.where(s_alive, l_now.astype(np.float32), s_M[:, M_LIVES])
            bad_ev = (ev_np & (1 | 16 | 32)) != 0
            if strict_zero_death:
                bad_ev |= ((ev_np & 4) != 0) | died_s
            else:
                bad_ev |= is_b_room & (((ev_np & 4) != 0) | died_s)
            bad_now = s_alive & (bad_ev | ((mode == 1) & (r54 == 12)) | ((~s_killed) & (mode == 0)))
            if is_final:
                won_now = s_alive & (~bad_now) & (((ev_np & 8) != 0) | (done_np & (info_end == 2)) | ((zid == 10) & (ar_c == 22) & s_killed))
            else:
                won_now = s_alive & (~bad_now) & (mode == 1) & (r54 != 12) & (s_killed if has_boss else s_seen_exit)
            if np.any(won_now):
                for idx in np.flatnonzero(won_now):
                    sc_val = style_score(style, st + 1, s_M[idx])
                    if best_sol is None or sc_val > best_sol[0]:
                        full_a = s_buf[idx, :st + 1].copy()
                        end_rec = None
                        if not is_final:
                            env.place_save(0, torch.tensor([int(idx)], dtype=torch.int32), torch.tensor([CAP - 2], dtype=torch.int32))
                            end_rec = slotlib.read(env, 0, [CAP - 2])
                        best_sol = (sc_val, full_a, s_M[idx].copy(), end_rec, is_final)
                        if t_first_sol is None:
                            t_first_sol = time.time()
                            print(
                                f'[cnd:{style:9s}] *** {tag} SEED-CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} climb={s_M[idx,M_CLIMB]:.0f} drop={s_M[idx,M_DROP]:.0f} '
                                f'back={s_M[idx,M_BACK]:.0f} still={s_M[idx,M_STILL]/max(1,s_M[idx,M_LIVE]):.3f} '
                                f'boss={s_M[idx,M_BOSS]:.0f} deaths={s_M[idx,M_DEATHS]:.0f} ***',
                                flush=True,
                            )
                s_alive[won_now] = False
            s_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(s_alive):
                break
            if st % 10 == 9 and len(free_slots) > 128:
                se, ss = [], []
                for i in np.flatnonzero(s_alive & in_play & (s_age >= 12)):
                    ar = int(ar_c[i]); xv = int(xs_c[i]); yv = int(ys_c[i])
                    if ar not in area_order:
                        ord_v = len(area_order); area_order[ar] = ord_v; area_order_lut[ar] = float(ord_v)
                    eb_i = int(ee_c[i]) if (s_ee_low[i] and 0 < ee_c[i] < 5) else 0
                    bc_p, new_arc = bc_progress(bc_segs, z_idx, ar, float(xv), float(yv), float(s_arc[i]))
                    s_arc[i] = new_arc
                    k = (ar, xv // 32, yv // 32, eb_i)
                    if k not in cells and len(free_slots) > 128:
                        sid = free_slots.pop()
                        cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(0)
                        node_actions.append(s_buf[i, :st + 1].copy())
                        slot_to_node[sid] = nid
                        slot_x[sid] = xv; slot_y[sid] = yv; slot_area[sid] = ar; slot_eb[sid] = eb_i
                        slot_arc[sid] = new_arc
                        p_tot = area_order[ar] * 8000.0 + bc_p + eb_i * 3000.0
                        slot_prog[sid] = p_tot
                        best_prog_seen = max(best_prog_seen, p_tot)
                        slot_steps[sid] = st + 1; slot_idle[sid] = 0
                        slot_M[sid] = s_M[i]; slot_score[sid] = style_score(style, st + 1, s_M[i])
                        slot_visits[sid] = 0.0; slot_tries[sid] = 0; slot_surv20[sid] = 0
                        se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            s_prev = ram.copy()
        print(f'[cnd:{style:9s}] {tag} seed pass done in {time.time()-t0:.1f}s: cells={len(cells)} areas={list(area_order.keys())} sol={"YES" if best_sol else "no"}', flush=True)

    def sample_vec(sel_idx: np.ndarray, is_b: np.ndarray):
        rows = np.where(is_b, 4, team_id[sel_idx])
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
        ar_k = slot_area[sids_k]
        ao = area_order_lut[ar_k]
        eb = slot_eb[sids_k].astype(np.float64)
        xs = slot_x[sids_k].astype(np.float64)
        ys = slot_y[sids_k].astype(np.float64)
        idles = slot_idle[sids_k].astype(np.float64)

        max_ao = float(ao.max())
        max_eb_all = float(eb.max())
        in_b = best_sol is not None

        if (now - last_hb) >= 45.0:
            last_hb = now
            ar_top = list(area_order.keys())[-1]
            m_top = (ar_k == ar_top)
            if np.any(m_top):
                xs_t = xs[m_top]
                ys_t = ys[m_top]
                print(
                    f'[cnd:{style:9s}] {tag} hb {now-t0:4.0f}s | cells={len(cells):4d} areas={list(area_order.keys())} '
                    f'a{ar_top}:x=[{int(xs_t.min())},{int(xs_t.max())}] y=[{int(ys_t.min())},{int(ys_t.max())}] '
                    f'arc={float(slot_arc[sids_k[m_top]].max()):.0f} eb={int(max_eb_all)} sol={"YES" if best_sol else "no"}',
                    flush=True,
                )

        # Boundary-cell open-neighbor count on the newest area ONLY (fast & focused!)
        occ = set(keys)
        n_open = np.array([
            sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (k[0], k[1] + dx, k[2] + dy, k[3]) not in occ)
            for k in keys
        ], dtype=np.float64)

        idle_pen = np.where(idles > 800.0, np.square(np.clip(1.0 - (idles - 800.0) / 950.0, 0.05, 1.0)), 1.0)
        vis_pen = 1.0 / np.power(slot_visits[sids_k] + 1.0, 0.85)
        wt = np.power(n_open + 0.4, 2.0) * vis_pen * idle_pen * np.exp(4.5 * (ao - max_ao))

        if max_eb_all >= 1 and (not in_b or ep_iter % 2 == 0):
            # 100% laser focus on boss room hits (0.0 outside boss room!) -> kills bosses in <10s!
            in_b_cell = (ar_k == boss_area) if boss_area >= 0 else BOSS_AREA_LUT[ar_k]
            wt = np.where(
                in_b_cell,
                vis_pen * idle_pen * np.where(eb == max_eb_all, 100.0, np.where(eb == max_eb_all - 1, 5.0, 0.05)),
                0.0,
            )
            if wt.sum() <= 1e-12:
                wt = vis_pen * idle_pen * np.exp(4.5 * (ao - max_ao))
        elif not in_b:
            # If we reached the boss room (even at eb=0), put 95% of envs inside the boss room immediately!
            in_b_cell = (ar_k == boss_area) if boss_area >= 0 else BOSS_AREA_LUT[ar_k]
            if has_boss and np.any(in_b_cell):
                wt = np.where(in_b_cell, vis_pen * idle_pen * 100.0, vis_pen * idle_pen * 0.01)
            elif bc_segs and z_idx == 7 and (ep_iter % 5 != 4):
                # Zone J S-curve (a21): 50% push max_x along the actual exit corridor (280 <= y <= 480 -> door at 1960,436!)
                # so dead-end upper ledge (y=195..220) NEVER traps rollouts even before x=1650!
                door_m = (ar_k == 21) & (ys >= 280.0) & (ys <= 480.0)
                if (ep_iter % 2 == 0) and np.any(door_m):
                    wt = np.where(door_m, vis_pen * idle_pen * np.exp(3.5 * (xs - float(xs[door_m].max())) / 128.0), 1e-6)
                else:
                    progs = slot_prog[sids_k]
                    max_p = float(progs.max())
                    gap = np.maximum(0.0, max_p - progs)
                    temp = 200.0 if (ep_iter % 5 in (1, 3)) else 520.0
                    wt = vis_pen * idle_pen * np.exp(-gap / temp)
            else:
                # Unified non-aliasing 9-cycle schedule: ALL 6 corner/boundary pushes ALWAYS run (no modulo aliasing!),
                # plus 3 breadcrumb pushes (sharp/mid/wide) when bc_segs is loaded!
                mm = ep_iter % (9 if bc_segs else 6)
                if mm >= 6:
                    progs = slot_prog[sids_k]
                    max_p = float(progs.max())
                    gap = np.maximum(0.0, max_p - progs)
                    temp = 240.0 if mm == 6 else (500.0 if mm == 7 else 900.0)
                    wt = np.power(n_open + 0.4, 2.0) * vis_pen * idle_pen * np.exp(-gap / temp)
                else:
                    # Compute corner pushes strictly within the NEWEST area (so earlier areas never hijack xs.max!)
                    m_new = (ao == max_ao)
                    xs_n = xs[m_new]
                    ys_n = ys[m_new]
                    x_hi, x_lo = float(xs_n.max()), float(xs_n.min())
                    y_hi, y_lo = float(ys_n.max()), float(ys_n.min())
                    if mm == 0:
                        wt *= (0.1 + 12.0 * np.exp(3.0 * (xs - x_hi) / 128.0))
                    elif mm == 1:
                        wt *= (0.1 + 12.0 * np.exp(3.0 * (y_lo - ys) / 128.0))
                    elif mm == 2:
                        wt *= (0.1 + 12.0 * np.exp(3.0 * (x_lo - xs) / 128.0))
                    elif mm == 3:
                        # Top-band max_x push: breaks S-curves (Z0 top floor & ZJ top floor!) cleanly!
                        top_m = m_new & (ys <= (y_lo + 160.0))
                        if np.any(top_m):
                            tx_max = float(xs[top_m].max())
                            wt *= np.where(top_m, 0.2 + 15.0 * np.exp(3.0 * (xs - tx_max) / 128.0), 0.05)
                    elif mm == 4:
                        wt *= (0.1 + 10.0 * np.exp(3.0 * (ys - y_hi) / 128.0))
                    # mm == 5: pure boundary-cell novelty!
        else:
            sc_k = slot_score[sids_k]
            sc_norm = (sc_k - sc_k.max()) / max(100.0, float(np.std(sc_k)) + 1.0)
            wt *= np.exp(np.clip(2.0 * sc_norm, -8.0, 0.0))
            if style == 'boss' and boss_area >= 0:
                wt *= np.where(ar_k == boss_area, 12.0, 1.0)

        wt = np.maximum(1e-9, wt)
        w.fill(0.0)
        w[sids_k] = wt / wt.sum()
        env.set_level_plan(0, 1.0, w)

        env.kill.fill_(1)
        env.actions.fill_(0)
        env.step()
        env.kill.fill_(0)

        start_sids = env.cur_start.numpy().astype(np.int32).copy()
        valid_s = (start_sids >= ROOT) & (start_sids < CAP) & (slot_to_node[np.clip(start_sids, 0, CAP - 1)] >= 0)
        start_sids = np.where(valid_s, start_sids, ROOT)
        np.add.at(slot_visits, start_sids, 1.0)
        np.add.at(slot_tries, start_sids, 1)

        cur_node = slot_to_node[start_sids].copy()
        cur_steps = slot_steps[start_sids].copy()
        cur_idle = slot_idle[start_sids].copy()
        cur_arc = slot_arc[start_sids].copy()
        cur_M = slot_M[start_sids].copy()
        cur_alive = np.ones(n_envs, dtype=bool)
        cur_killed = np.zeros(n_envs, dtype=bool)
        cur_seen_exit = np.zeros(n_envs, dtype=bool)
        cur_area_age = np.full(n_envs, 20, dtype=np.int32)

        prev_ram = env.ram.numpy().copy()
        ar_s = prev_ram[:, I_AREA].astype(np.int32)
        ee_s = prev_ram[:, I_EE].astype(np.int32)
        cur_ee_low = (ee_s < 5)
        in_boss = BOSS_AREA_LUT[ar_s] | ((ee_s > 0) & (ee_s < 5))

        cur_act, hold = sample_vec(np.arange(n_envs, dtype=np.int32), in_boss)
        B_LEN = 220
        act_buf = np.zeros((n_envs, B_LEN), dtype=np.int16)

        # Witness-guided nearest-state scout team (Phase A: 35% of envs -> clears hard jumps/switches in seconds;
        # Phase B: 12% of envs so 88% of compute stays pure style-maximizing exploration!)
        witness = witness or {}
        n_wit = (n_envs * 35 // 100) if (witness and not in_b) else ((n_envs // 8) if witness else 0)
        wit_ar = np.full(n_wit, -1, dtype=np.int32)
        wit_idx = np.zeros(n_wit, dtype=np.int32)
        wit_noisy = (np.arange(n_wit) % 2 == 1)
        prev_xs = prev_ram[:, I_XH].astype(np.int32) * 256 + prev_ram[:, I_XL].astype(np.int32)
        prev_ys = _s16_vec(prev_ram[:, I_YH], prev_ram[:, I_YL])
        prev_ar = prev_ram[:, I_AREA].astype(np.int32)

        for st in range(B_LEN):
            a_out = cur_act.copy()
            last_t = (hold == 1)
            a_out[last_t & (in_boss | is_crate_env) & (a_out >= 27)] -= 27
            a_out[last_t & ((a_out % 27) >= 9)] -= 9
            if n_wit > 0:
                re_sync = (st == 0)
                for wi in range(n_wit):
                    if not cur_alive[wi]:
                        continue
                    ar_w = int(prev_ar[wi])
                    tbl = witness.get((z_idx, ar_w))
                    if tbl is None:
                        continue
                    wx, wy, wa = tbl
                    if re_sync or wit_ar[wi] != ar_w or wit_idx[wi] >= len(wa):
                        dx = wx - int(prev_xs[wi])
                        dy = wy - int(prev_ys[wi])
                        d2 = dx * dx + dy * dy
                        near = np.flatnonzero(d2 <= 36 * 36)
                        if len(near) > 0:
                            # Mix first/random/last match within 36px so loops (e.g. ZH crate pickup) NEVER get skipped!
                            if wi % 3 == 0:
                                j = int(near[0])
                            elif wi % 3 == 1:
                                j = int(near[int(rng.integers(0, len(near)))])
                            else:
                                j = int(near[-1])
                            if wit_noisy[wi]:
                                j = max(0, j - 3)
                        else:
                            j = int(np.argmin(d2))
                        wit_ar[wi] = ar_w
                        wit_idx[wi] = j
                    if wit_idx[wi] < len(wa):
                        if (not wit_noisy[wi]) or (rng.random() > 0.10):
                            a_out[wi] = wa[wit_idx[wi]]
                        wit_idx[wi] += 1
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()
            hold -= 1

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()
            info_end = env.info[:, 2].numpy()
            parts_p = env.parts[:, 0].numpy()

            mode = ram[:, I_MODE]
            zid = ram[:, I_ZID]
            r54 = ram[:, I_R54]
            ar_c = ram[:, I_AREA].astype(np.int32)
            ee_c = ram[:, I_EE].astype(np.int32)
            xs_c = ram[:, I_XH].astype(np.int32) * 256 + ram[:, I_XL].astype(np.int32)
            ys_c = _s16_vec(ram[:, I_YH], ram[:, I_YL])
            in_play = (mode != 0) & (mode != 1)

            cur_steps += cur_alive.astype(np.int32)
            cur_idle = np.where((parts_p > 1e-7) | ((ev_np & (2 | 4)) != 0) | (~in_play), 0, cur_idle + 1)
            cur_ee_low |= cur_alive & in_play & (ee_c < 5)
            cur_killed |= cur_alive & in_play & cur_ee_low & (ee_c >= 5)
            cur_seen_exit |= cur_alive & in_play & (ar_c == 25)

            m0_r = prev_ram[:, I_MODE]
            live0 = (m0_r != 0) & (m0_r != 1)
            a0_r = prev_ram[:, I_AREA].astype(np.int32)
            cur_area_age = np.where(a0_r == ar_c, cur_area_age + 1, 0)
            cur_arc = np.where(a0_r == ar_c, cur_arc, 0.0)
            x0_r = prev_ram[:, I_XH].astype(np.int32) * 256 + prev_ram[:, I_XL].astype(np.int32)
            y0_r = prev_ram[:, I_YH].astype(np.int32) * 256 + prev_ram[:, I_YL].astype(np.int32)
            y1_u = ram[:, I_YH].astype(np.int32) * 256 + ram[:, I_YL].astype(np.int32)
            same = cur_alive & (~done_np) & live0 & in_play & (a0_r == ar_c) & (np.abs(xs_c - x0_r) <= 64) & (np.abs(y1_u - y0_r) <= 64)

            cur_M[:, M_LIVE] += (cur_alive & in_play).astype(np.float32)
            cur_M[:, M_BACK] += np.where(same, np.maximum(0, x0_r - xs_c), 0).astype(np.float32)
            cur_M[:, M_CLIMB] += np.where(same, np.maximum(0, y0_r - y1_u), 0).astype(np.float32)
            cur_M[:, M_DROP] += np.where(same, np.maximum(0, y1_u - y0_r), 0).astype(np.float32)
            cur_M[:, M_STILL] += (same & (xs_c == x0_r) & (y1_u == y0_r)).astype(np.float32)
            is_b_room = BOSS_AREA_LUT[ar_c]
            cur_M[:, M_BOSS] += (cur_alive & in_play & is_b_room).astype(np.float32)
            l_prev = prev_ram[:, I_LIVES] & 0x7F
            l_now = ram[:, I_LIVES] & 0x7F
            died_step = cur_alive & live0 & (l_now < l_prev)
            cur_M[:, M_DEATHS] += died_step.astype(np.float32)
            cur_M[:, M_LIVES] = np.where(cur_alive, l_now.astype(np.float32), cur_M[:, M_LIVES])

            bad_ev = (ev_np & (1 | 16 | 32)) != 0
            # Dying inside a boss room resets the boss to 0 hits, so terminate boss-room deaths immediately!
            if strict_zero_death:
                bad_ev |= ((ev_np & 4) != 0) | died_step
            else:
                bad_ev |= is_b_room & (((ev_np & 4) != 0) | died_step)
            bad_now = cur_alive & (
                bad_ev
                | (cur_idle >= 1700)
                | ((mode == 1) & (r54 == 12))
                | ((~cur_killed) & (mode == 0))
            )

            if is_final:
                won_now = cur_alive & (~bad_now) & (
                    ((ev_np & 8) != 0)
                    | (done_np & (info_end == 2))
                    | ((zid == 10) & (ar_c == 22) & cur_killed)
                )
            else:
                won_now = cur_alive & (~bad_now) & (mode == 1) & (r54 != 12) & (cur_killed if has_boss else cur_seen_exit)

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
                            print(
                                f'[cnd:{style:9s}] *** {tag} CLEARED in {t_first_sol-t0:.1f}s! '
                                f'steps={len(full_a)} climb={cur_M[idx,M_CLIMB]:.0f} drop={cur_M[idx,M_DROP]:.0f} '
                                f'back={cur_M[idx,M_BACK]:.0f} still={cur_M[idx,M_STILL]/max(1,cur_M[idx,M_LIVE]):.3f} '
                                f'boss={cur_M[idx,M_BOSS]:.0f} deaths={cur_M[idx,M_DEATHS]:.0f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))
            if not np.any(cur_alive):
                break

            if st == 22:
                np.add.at(slot_surv20, start_sids[cur_alive], 1)

            in_boss = (is_b_room | ((ee_c > 0) & (ee_c < 5))) & (~cur_killed)

            ref = (hold <= 0) & cur_alive
            if np.any(ref):
                r_idx = np.flatnonzero(ref).astype(np.int32)
                c_new, h_new = sample_vec(r_idx, in_boss[r_idx])
                cur_act[r_idx] = c_new
                hold[r_idx] = h_new

            if st >= 110 and not np.any(cur_killed & cur_alive):
                break

            if st % 5 == 4 and len(free_slots) > 32:
                se, ss = [], []
                # Require area_age >= 12 (48 frames) so 15-frame black-screen transition fade
                # (where old x=1720 lingers in new area=1!) NEVER creates a fake max-x cell!
                alive_idx = np.flatnonzero(cur_alive & in_play & (cur_area_age >= 12))
                for i in alive_idx:
                    ar = int(ar_c[i])
                    xv = int(xs_c[i])
                    yv = int(ys_c[i])
                    if ar not in area_order:
                        ord_v = len(area_order)
                        area_order[ar] = ord_v
                        area_order_lut[ar] = float(ord_v)
                        # Extend deadline whenever we enter a brand-new area so active progress never aborts!
                        deadline = max(deadline, time.time() + 180.0)
                    eb_i = int(ee_c[i]) if (cur_ee_low[i] and 0 < ee_c[i] < 5) else 0
                    if eb_i > best_eb_seen:
                        best_eb_seen = eb_i
                        deadline = max(deadline, time.time() + 120.0)
                    bc_p, new_arc = bc_progress(bc_segs, z_idx, ar, float(xv), float(yv), float(cur_arc[i]))
                    cur_arc[i] = new_arc
                    k = (ar, xv // 32, yv // 32, eb_i)
                    sc_i = style_score(style, int(cur_steps[i]), cur_M[i])
                    if k not in cells:
                        if len(free_slots) > 16:
                            sid = free_slots.pop()
                            cells[k] = sid
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_x[sid] = xv
                            slot_y[sid] = yv
                            slot_area[sid] = ar
                            slot_eb[sid] = eb_i
                            slot_arc[sid] = new_arc
                            p_tot = area_order[ar] * 8000.0 + bc_p + eb_i * 3000.0
                            slot_prog[sid] = p_tot
                            if p_tot > best_prog_seen + 150.0:
                                best_prog_seen = p_tot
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
                        # CRITICAL: ONLY overwrite cells during Phase B (after a clear is already locked in)!
                        # Overwriting cells in Phase A corrupts healthy frontier cells with 1-heart/un-switched traps.
                        if in_b and sid != ROOT and sc_i > slot_score[sid] and (int(cur_idle[i]) <= int(slot_idle[sid]) + 250):
                            nid = len(node_parent)
                            node_parent.append(int(cur_node[i]))
                            node_actions.append(act_buf[i, :st + 1].copy())
                            slot_to_node[sid] = nid
                            slot_x[sid] = xv
                            slot_y[sid] = yv
                            slot_arc[sid] = max(slot_arc[sid], new_arc)
                            slot_prog[sid] = max(slot_prog[sid], area_order[ar] * 8000.0 + bc_p + eb_i * 3000.0)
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
            if n_wit > 0:
                prev_xs = xs_c
                prev_ys = ys_c
                prev_ar = ar_c

        # Self-healing dead-slot eviction (NEVER evict boss-room or boss-hit cells!)
        for k, sid in list(cells.items()):
            if sid != ROOT and k[3] == 0 and (not BOSS_AREA_LUT[k[0]]) and slot_tries[sid] >= 6 and slot_surv20[sid] == 0:
                del cells[k]
                free_slots.append(sid)

    if best_sol is None:
        return np.zeros(0, dtype=np.int16), None, {}, False

    sc_val, full_a, M_end, end_rec, won_flag = best_sol
    info = dict(
        zone=tag, steps=int(len(full_a)), score=float(sc_val),
        live=float(M_end[M_LIVE]), backtrack_px=float(M_end[M_BACK]),
        climb_px=float(M_end[M_CLIMB]), drop_px=float(M_end[M_DROP]),
        still_frac=float(M_end[M_STILL] / max(1.0, M_end[M_LIVE])),
        boss_decisions=float(M_end[M_BOSS]), deaths=float(M_end[M_DEATHS]),
        lives_end=float(M_end[M_LIVES]), won=bool(won_flag),
    )
    return full_a, end_rec, info, True


def run_style_worker(args_tuple):
    style, out_root, phase_a_s, phase_b_s, seed, n_envs, omp_threads, bc_path, wit_path, seed_dir = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)
    bc_segs = load_breadcrumbs(bc_path)
    witness = load_witness(wit_path)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)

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
            {'chipndale': n_envs}, device='cpu', seed=seed + CND_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(CND_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        zone_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for z_idx, (tag, zid, has_boss, b_area, next_dirs, auto_next) in enumerate(ZONE_PLAN):
            ckpt_end = style_dir / f'zone_{z_idx:02d}_end.npz'
            ckpt_acts = style_dir / f'zone_{z_idx:02d}_acts.npy'
            ckpt_meta = style_dir / f'zone_{z_idx:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (z_idx == len(ZONE_PLAN) - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                zone_summaries.append(z_info)
                if z_idx < len(ZONE_PLAN) - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[cnd:{style:9s}] Loaded cached {tag} ({len(z_acts)} decs)', flush=True)
                continue

            seed_a = None
            if seed_dir:
                sp = Path(seed_dir) / f'zone_{z_idx:02d}_acts.npy'
                if sp.exists():
                    seed_a = np.load(sp).astype(np.int16)
            ok = False
            for attempt in range(3):
                z_acts, end_rec, z_info, ok = search_zone(
                    env, style, z_idx, cur_rec,
                    phase_a_max_s=phase_a_s, phase_b_s=phase_b_s,
                    seed=seed + attempt * 7919,
                    bc_segs=bc_segs,
                    witness=witness,
                    seed_acts=seed_a,
                )
                if ok:
                    break
                print(f'[cnd:{style:9s}] {tag} retry {attempt+1}/3...', flush=True)

            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear {tag} after 3 attempts')

            if z_idx < len(ZONE_PLAN) - 1:
                next_zid = ZONE_PLAN[z_idx + 1][1]
                trans_acts, next_start_rec = build_transition_actions(end_rec, next_dirs, auto_next, next_zid, lib_path)
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                zone_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                zone_summaries.append(z_info)

        del env

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
            end_code=int(end_c), max_level=int(max_lvl), zones=zone_summaries,
        )
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(
            f'[cnd:{style:9s}] === DONE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} end_c={end_c} ===',
            flush=True,
        )
        return style, won_v, len(full_route)
    except Exception as exc:
        traceback.print_exc()
        return style, False, f'ERR: {exc}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/rl/chipndale/diverse_routes')
    ap.add_argument('--styles', nargs='*', default=list(CND_STYLES))
    ap.add_argument('--phase-a', type=float, default=300.0)
    ap.add_argument('--phase-b', type=float, default=35.0)
    ap.add_argument('--n-envs', type=int, default=64)
    ap.add_argument('--max-workers', type=int, default=4)
    ap.add_argument('--threads-per-worker', type=int, default=10)
    ap.add_argument('--breadcrumbs', default='')
    ap.add_argument('--witness', default='')
    ap.add_argument('--seed-dir', default='')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (st, str(out_root), args.phase_a, args.phase_b, args.seed, args.n_envs, args.threads_per_worker, args.breadcrumbs, args.witness, args.seed_dir)
        for st in args.styles
    ]
    n_proc = min(len(tasks), args.max_workers)
    print(f'Launching {len(tasks)} Chip n Dale styles ({n_proc} concurrent workers x {args.threads_per_worker} OMP threads = {n_proc*args.threads_per_worker} CPU threads, 0% GPU)...', flush=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=n_proc) as pool:
        results = pool.map(run_style_worker, tasks)
    print('\n=== ALL WORKERS FINISHED ===')
    for st, won, info in results:
        print(f'  {st:12s} | won={won} | {info}')


if __name__ == '__main__':
    main()
