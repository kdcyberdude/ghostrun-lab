#!/usr/bin/env python3
"""Bomberman (NES, 50 Stages -> Stage 51 Ending) — BFS-Guided Bomb-Safe 8-Style CPU Builder.

Reads the exact 13x32 stage map ($0200-$039F) and 10 enemy slots ($0576-$059D) offline to
drive 32 parallel BFS-guided + escape-verified envs per stage with progress checkpointing.
Runs 100% on CPU (CUDA_VISIBLE_DEVICES="", 0% GPU):
  0. fast       : Speedrunner (min decisions)
  1. careful    : Distanced survivor (min near_enemy_frac & deaths)
  2. demolition : Block breaker (max soft_blocks_destroyed)
  3. precision  : Minimalist bomber (min bombs_placed)
  4. collector  : Power-up seeker (max power_ups_collected)
  5. multikill  : Chain-blast tactician (max multi_kills)
  6. brawler    : Close-quarters fighter (max near_enemy_frac)
  7. explorer   : Maze roamer (max tiles_walked)
"""
from __future__ import annotations

import argparse
from collections import deque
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

import bomberman_build_8_diverse as bm  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

BM_STYLES = bm.BM_STYLES
N_STAGES = bm.N_STAGES
ROWS, COLS = 13, 32

# Extend BM_RAM_ADDRS with flame range ($73), extra bombs ($74), wall-pass ($76), flame-pass ($79)
BFS_RAM_ADDRS = list(bm.BM_RAM_ADDRS) + [0x73, 0x74, 0x76, 0x79]
R_IDX = {a: i for i, a in enumerate(BFS_RAM_ADDRS)}
I_CTRL, I_X, I_Y, I_STAGE, I_DY1, I_DY2, I_RUN, I_LIVES, I_REMOTE, I_TIMER = [
    R_IDX[a] for a in [0x0B, 0x28, 0x2A, 0x58, 0x5C, 0x5D, 0x60, 0x68, 0x77, 0x93]
]
I_FLAME = R_IDX[0x73]
I_WALLP = R_IDX[0x76]
I_FLAMEP = R_IDX[0x79]
SL_MAP = slice(R_IDX[0x200], R_IDX[0x200] + 416)
SL_ES = slice(R_IDX[0x576], R_IDX[0x576] + 10)
SL_EX = slice(R_IDX[0x580], R_IDX[0x580] + 10)
SL_EY = slice(R_IDX[0x594], R_IDX[0x594] + 10)

# NES action codes: 0=none, 1=U, 3=R, 5=D, 7=L, 9=A(bomb), 27=B(detonate)
DIRS = [(0, -1, 1), (1, 0, 3), (0, 1, 5), (-1, 0, 7)]
WALKABLE = (0, 6, 8)
SOFT_SET = (2, 4, 5)


def compute_danger(grid: np.ndarray, flame_r: int, flame_pass: bool) -> np.ndarray:
    """Boolean (13, 32) danger mask for active bombs (3) and flames (>=9)."""
    if flame_pass:
        return np.zeros((ROWS, COLS), dtype=bool)
    d = (grid >= 9)
    ys, xs = np.nonzero(grid == 3)
    if len(ys) == 0:
        return d
    rng_t = max(1, min(6, flame_r)) + 1
    for by, bx in zip(ys.tolist(), xs.tolist()):
        d[by, bx] = True
        for dx, dy, _ in DIRS:
            for k in range(1, rng_t + 1):
                nx, ny = bx + dx * k, by + dy * k
                if not (0 <= ny < ROWS and 0 <= nx < COLS):
                    break
                c = int(grid[ny, nx])
                if c == 1:
                    break
                d[ny, nx] = True
                if c == 2 or c == 4 or c == 5:
                    break
    return d


def has_safe_escape(
    grid: np.ndarray, px: int, py: int, bomb_x: int, bomb_y: int,
    flame_r: int, flame_pass: bool, enemy_pts: list[tuple[int, int, int]], wall_pass: bool,
) -> bool:
    """Check via quick BFS if placing a bomb at (bomb_x, bomb_y) leaves a reachable safe tile."""
    if flame_pass:
        return True
    old_c = int(grid[bomb_y, bomb_x])
    grid[bomb_y, bomb_x] = 3
    d = compute_danger(grid, flame_r, False)
    grid[bomb_y, bomb_x] = old_c
    vis = bytearray(ROWS * COLS)
    vis[py * COLS + px] = 1
    q = deque([(px, py, 0)])
    while q:
        x, y, dist = q.popleft()
        if not d[y, x] and dist >= 2:
            if all(abs(x - ex) + abs(y - ey) >= 2 for ex, ey, _ in enemy_pts):
                return True
        if dist >= 7:
            continue
        for dx, dy, _ in DIRS:
            nx, ny = x + dx, y + dy
            if not (0 <= ny < ROWS and 0 <= nx < COLS):
                continue
            idx = ny * COLS + nx
            if vis[idx]:
                continue
            c = int(grid[ny, nx])
            if c == 0 or c == 6 or c == 8 or (wall_pass and (c == 2 or c == 4 or c == 5)):
                if all(abs(nx - ex) + abs(ny - ey) >= 1 for ex, ey, _ in enemy_pts):
                    vis[idx] = 1
                    q.append((nx, ny, dist + 1))
    return False


def bfs_first_step(
    grid: np.ndarray, sx: int, sy: int, goal_mask: np.ndarray,
    avoid_mask: np.ndarray | None, allow_soft: bool, wall_pass: bool,
    dir_order: tuple[int, int, int, int],
) -> tuple[int, int, int]:
    """Return (action_dir, target_x, target_y) for first step toward nearest True in goal_mask; (0,-1,-1) if none."""
    if goal_mask[sy, sx]:
        return 0, sx, sy
    vis = bytearray(ROWS * COLS)
    vis[sy * COLS + sx] = 1
    q = deque()
    for oi in dir_order:
        dx, dy, act = DIRS[oi]
        nx, ny = sx + dx, sy + dy
        if not (0 <= ny < ROWS and 0 <= nx < COLS):
            continue
        c = int(grid[ny, nx])
        ok_tile = (c == 0 or c == 6 or c == 8) or ((wall_pass or allow_soft) and (c == 2 or c == 4 or c == 5))
        if not ok_tile:
            continue
        if avoid_mask is not None and avoid_mask[ny, nx] and not goal_mask[ny, nx]:
            continue
        vis[ny * COLS + nx] = 1
        if goal_mask[ny, nx]:
            return act, nx, ny
        q.append((nx, ny, act))
    while q:
        x, y, first_act = q.popleft()
        for oi in dir_order:
            dx, dy, _ = DIRS[oi]
            nx, ny = x + dx, y + dy
            if not (0 <= ny < ROWS and 0 <= nx < COLS):
                continue
            idx = ny * COLS + nx
            if vis[idx]:
                continue
            c = int(grid[ny, nx])
            ok_tile = (c == 0 or c == 6 or c == 8) or ((wall_pass or allow_soft) and (c == 2 or c == 4 or c == 5))
            if not ok_tile:
                continue
            if avoid_mask is not None and avoid_mask[ny, nx] and not goal_mask[ny, nx]:
                continue
            vis[idx] = 1
            if goal_mask[ny, nx]:
                return first_act, nx, ny
            q.append((nx, ny, first_act))
    return 0, -1, -1


def choose_bfs_action(
    ram_row: np.ndarray,
    style: str,
    stage: int,
    visited_mask: np.ndarray,
    rng: np.random.Generator,
    jitter: float,
    soft_init: int,
    step_in_stage: int,
    dir_order: tuple[int, int, int, int],
    danger_ttl: np.ndarray,
) -> int:
    """Fast BFS-guided bomb-safe action for a single Bomberman env."""
    if int(ram_row[I_RUN]) != 1 or int(ram_row[I_CTRL]) != 1 or int(ram_row[I_DY1]) != 0 or int(ram_row[I_DY2]) != 0:
        return 0
    px = max(0, min(COLS - 1, int(ram_row[I_X])))
    py = max(0, min(ROWS - 1, int(ram_row[I_Y])))
    visited_mask[py, px] = True

    grid = ram_row[SL_MAP].reshape(ROWS, COLS)
    walk_mask = (grid == 0) | (grid == 6) | (grid == 8)
    raw_f = int(ram_row[I_FLAME])
    flame_r = max(1, raw_f // 16 if raw_f >= 16 else raw_f + 1)
    wall_pass = int(ram_row[I_WALLP]) != 0
    flame_pass = int(ram_row[I_FLAMEP]) != 0
    remote = int(ram_row[I_REMOTE]) != 0

    es = ram_row[SL_ES]
    ex_a = ram_row[SL_EX]
    ey_a = ram_row[SL_EY]
    live_enemies: list[tuple[int, int, int]] = []
    any_enemy_alive_or_dying = False
    for k in range(10):
        t = int(es[k])
        if t != 0:
            any_enemy_alive_or_dying = True
        if 1 <= t <= 8:
            live_enemies.append((max(0, min(COLS - 1, int(ex_a[k]))), max(0, min(ROWS - 1, int(ey_a[k]))), t))

    danger_raw = compute_danger(grid, flame_r, flame_pass)
    if flame_pass:
        danger_ttl.fill(0)
        danger = danger_raw
    else:
        danger_ttl[danger_ttl > 0] -= 1
        danger_ttl[danger_raw] = 10
        danger = danger_raw | (danger_ttl > 0)
    e_avoid = np.zeros((ROWS, COLS), dtype=bool)
    e_avoid_fast = np.zeros((ROWS, COLS), dtype=bool)
    for ex, ey, et in live_enemies:
        e_rad = 2 if et >= 4 else (0 if style == 'brawler' else 1)
        for dy in range(-e_rad, e_rad + 1):
            for dx in range(-e_rad, e_rad + 1):
                if abs(dx) + abs(dy) <= e_rad:
                    nx, ny = ex + dx, ey + dy
                    if 0 <= ny < ROWS and 0 <= nx < COLS:
                        e_avoid[ny, nx] = True
        if et >= 4:
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if abs(dx) + abs(dy) <= 3:
                        nx, ny = ex + dx, ey + dy
                        if 0 <= ny < ROWS and 0 <= nx < COLS:
                            e_avoid_fast[ny, nx] = True
        e_avoid[ey, ex] = True

    bombs_now = int((grid == 3).sum())

    # 1. ESCAPE DANGER IMMEDIATELY! (Prefer escaping AWAY from both bomb blast AND fast enemies!)
    adj_danger = False
    for dx, dy, _ in DIRS:
        nx, ny = px + dx, py + dy
        if 0 <= ny < ROWS and 0 <= nx < COLS and danger[ny, nx]:
            adj_danger = True
            break
    if danger[py, px] or e_avoid[py, px]:
        deep_safe = walk_mask & (~danger) & (~e_avoid) & (~e_avoid_fast)
        for dx, dy, _ in DIRS:
            shifted = np.zeros_like(danger)
            if dx == 1: shifted[:, 1:] = danger[:, :-1]
            elif dx == -1: shifted[:, :-1] = danger[:, 1:]
            elif dy == 1: shifted[1:, :] = danger[:-1, :]
            elif dy == -1: shifted[:-1, :] = danger[1:, :]
            deep_safe &= (~shifted)
        act, _, _ = bfs_first_step(grid, px, py, deep_safe, e_avoid, False, wall_pass, dir_order)
        if act != 0:
            return act
        safe_f = walk_mask & (~danger) & (~e_avoid) & (~e_avoid_fast)
        act, _, _ = bfs_first_step(grid, px, py, safe_f, e_avoid, False, wall_pass, dir_order)
        if act != 0:
            return act
        safe = walk_mask & (~danger) & (~e_avoid)
        act, _, _ = bfs_first_step(grid, px, py, safe, e_avoid, False, wall_pass, dir_order)
        if act != 0:
            return act
        safe2 = walk_mask & (~danger)
        act, _, _ = bfs_first_step(grid, px, py, safe2, None, False, wall_pass, dir_order)
        return act
    if adj_danger and bombs_now > 0:
        for oi in dir_order:
            dx, dy, a_code = DIRS[oi]
            nx, ny = px + dx, py + dy
            if 0 <= ny < ROWS and 0 <= nx < COLS:
                c = int(grid[ny, nx])
                if (c == 0 or c == 6 or c == 8 or (wall_pass and (c == 2 or c == 4 or c == 5))) and not danger[ny, nx] and not e_avoid[ny, nx]:
                    bx_opp, by_opp = px - dx, py - dy
                    if 0 <= by_opp < ROWS and 0 <= bx_opp < COLS and danger[by_opp, bx_opp]:
                        return a_code

    # 2. If remote detonator active and a bomb is ticking while we're safe, pulse B (0->27 rising edge!) to detonate!
    if remote and bombs_now > 0 and not danger[py, px]:
        if style != 'multikill' or any(danger[ey, ex] for ex, ey, _ in live_enemies):
            return 27 if (step_in_stage % 2 == 0) else 0

    # Occasional exploration jitter on safe tiles
    if rng.random() < jitter:
        safe_dirs = []
        for dx, dy, act in DIRS:
            nx, ny = px + dx, py + dy
            if 0 <= ny < ROWS and 0 <= nx < COLS:
                c = int(grid[ny, nx])
                if (c == 0 or c == 6 or c == 8 or (wall_pass and (c == 2 or c == 4 or c == 5))) and not danger[ny, nx] and not e_avoid[ny, nx]:
                    safe_dirs.append(act)
        if safe_dirs:
            return int(safe_dirs[int(rng.integers(0, len(safe_dirs)))])

    avoid = danger | e_avoid

    # 3. Pick up any uncovered power-up (6) if reachable safely (collector every stage; others on key speed/pass utility stages!)
    pu_mask = (grid == 6)
    if np.any(pu_mask) and (style != 'precision' or stage in (1, 4, 10, 30)):
        if pu_mask[py, px]:
            # Entered power-up tile on sub-tile edge: step into tile center to collect it!
            return (1, 3, 5, 7)[(step_in_stage // 3) & 3]
        act, _, _ = bfs_first_step(grid, px, py, pu_mask, avoid, False, wall_pass, dir_order)
        if act != 0:
            return act

    # 4. Style-specific mid-stage goals BEFORE entering exit door!
    soft_mask = (grid == 2) | (grid == 4) | (grid == 5)
    soft_now = int(soft_mask.sum())
    door_open = bool(np.any(grid == 8))

    # 4a. Key power-up stages (S01 Fire, S02 Bomb, S03 Detonator, S04 Skate, S10 Wallpass, S30 Flamepass) + Collector on EVERY stage (safely after enemies cleared or far!)
    min_ed_all = min((abs(ex - px) + abs(ey - py) for ex, ey, _ in live_enemies), default=99)
    want_pu = (
        (style == 'collector' and ((not live_enemies) or min_ed_all >= 5))
        or (stage in (1, 4, 10, 30))
        or (style != 'precision' and stage in (2, 3))
    )
    if want_pu and np.any(grid == 5):
        ys5, xs5 = np.nonzero(grid == 5)
        adj5 = np.zeros((ROWS, COLS), dtype=bool)
        for dx, dy, _ in DIRS:
            nx, ny = int(xs5[0]) + dx, int(ys5[0]) + dy
            if 0 <= ny < ROWS and 0 <= nx < COLS and walk_mask[ny, nx]:
                adj5[ny, nx] = True
        if adj5[py, px] and bombs_now == 0 and has_safe_escape(grid, px, py, px, py, flame_r, flame_pass, live_enemies, wall_pass):
            return 9
        act, _, _ = bfs_first_step(grid, px, py, adj5, avoid, False, wall_pass, dir_order)
        if act != 0:
            return act
        # Path through soft blocks directly toward the hidden power-up!
        pu5_mask = (grid == 5)
        act_p, _, _ = bfs_first_step(grid, px, py, pu5_mask, danger, True, True, dir_order)
        if act_p != 0:
            for dx, dy, a_code in DIRS:
                if a_code == act_p:
                    nx, ny = px + dx, py + dy
                    if 0 <= ny < ROWS and 0 <= nx < COLS and (int(grid[ny, nx]) in (2, 4, 5)):
                        if bombs_now == 0 and has_safe_escape(grid, px, py, px, py, flame_r, flame_pass, live_enemies, wall_pass):
                            return 9
                        return 0
                    if 0 <= ny < ROWS and 0 <= nx < COLS and not avoid[ny, nx]:
                        return act_p

    # 4b. Demolition: after enemies are cleared (100% safe!), blow up >= 80% of soft blocks (2) before exiting!
    if style == 'demolition' and (not live_enemies) and soft_init > 4 and soft_now > max(2, int(soft_init * 0.20)) and step_in_stage < 3200:
        adj_soft = np.zeros((ROWS, COLS), dtype=bool)
        ys2, xs2 = np.nonzero(grid == 2)
        for sy, sx in zip(ys2.tolist(), xs2.tolist()):
            for dx, dy, _ in DIRS:
                nx, ny = sx + dx, sy + dy
                if 0 <= ny < ROWS and 0 <= nx < COLS and walk_mask[ny, nx]:
                    adj_soft[ny, nx] = True
        if adj_soft[py, px] and bombs_now == 0 and has_safe_escape(grid, px, py, px, py, flame_r, flame_pass, live_enemies, wall_pass):
            return 9
        act, _, _ = bfs_first_step(grid, px, py, adj_soft, avoid, False, wall_pass, dir_order)
        if act != 0:
            return act

    # 4c. Explorer: after enemies are cleared (100% safe!), roam all unvisited open tiles before exiting!
    if style == 'explorer' and (not live_enemies) and step_in_stage < 2800:
        unvis = walk_mask & (~visited_mask) & (~avoid)
        if int(unvis.sum()) >= 6:
            act, _, _ = bfs_first_step(grid, px, py, unvis, avoid, False, wall_pass, dir_order)
            if act != 0:
                return act

    # 5. If all enemies are gone AND door (8) is uncovered -> walk straight onto exit door!
    if not any_enemy_alive_or_dying and door_open:
        door_m = (grid == 8)
        act, _, _ = bfs_first_step(grid, px, py, door_m, avoid, False, wall_pass, dir_order)
        if act != 0:
            return act

    # 6. If live enemies remain -> hunt / bomb them!
    if live_enemies:
        if bombs_now == 0 or (style == 'multikill' and bombs_now < 2):
            hit_cnt = 0
            for ex, ey, et in live_enemies:
                if (ex == px and abs(ey - py) <= flame_r + 1) or (ey == py and abs(ex - px) <= flame_r + 1) or (abs(ex - px) + abs(ey - py) <= (3 if et >= 2 else 2)):
                    hit_cnt += 1
            min_ed = min((abs(ex - px) + abs(ey - py) for ex, ey, _ in live_enemies), default=99)
            want_bomb = (hit_cnt >= 2 or min_ed <= 3) if (style == 'multikill' and len(live_enemies) >= 2 and step_in_stage < 1200) else (hit_cnt >= 1)
            if want_bomb and has_safe_escape(grid, px, py, px, py, flame_r, flame_pass, live_enemies, wall_pass):
                return 9

        # Careful: keep extra distance (step away if an enemy is within dist <= 3 and no bomb ticking)
        if style == 'careful' and bombs_now == 0 and min_ed <= 3:
            far_mask = walk_mask & (~avoid)
            for ex, ey, _ in live_enemies:
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        if abs(dx) + abs(dy) <= 3:
                            nx, ny = ex + dx, ey + dy
                            if 0 <= ny < ROWS and 0 <= nx < COLS:
                                far_mask[ny, nx] = False
            act_f, _, _ = bfs_first_step(grid, px, py, far_mask, avoid, False, wall_pass, dir_order)
            if act_f != 0:
                return act_f

        e_goal = np.zeros((ROWS, COLS), dtype=bool)
        min_d = 1 if style == 'brawler' else (3 if style == 'careful' else 2)
        max_d = 2 if style == 'brawler' else (flame_r + 2)
        for ex, ey, _ in live_enemies:
            for dy in range(-max_d, max_d + 1):
                for dx in range(-max_d, max_d + 1):
                    md = abs(dx) + abs(dy)
                    if min_d <= md <= max_d and (dx == 0 or dy == 0 or style == 'brawler'):
                        nx, ny = ex + dx, ey + dy
                        if 0 <= ny < ROWS and 0 <= nx < COLS and walk_mask[ny, nx]:
                            e_goal[ny, nx] = True
        act, _, _ = bfs_first_step(grid, px, py, e_goal, avoid, False, wall_pass, dir_order)
        if act != 0:
            return act

    # 7. Uncover hidden door (4) or break soft blocks blocking path to enemies/door!
    target_soft = np.zeros((ROWS, COLS), dtype=bool)
    if np.any(grid == 4):
        target_soft |= (grid == 4)
    if style == 'collector' and np.any(grid == 5):
        target_soft |= (grid == 5)
    for ex, ey, _ in live_enemies:
        target_soft[ey, ex] = True
    if not np.any(target_soft):
        target_soft |= (grid == 2)

    act_thru, _, _ = bfs_first_step(grid, px, py, target_soft, danger, True, True, dir_order)
    if act_thru != 0:
        for dx, dy, a_code in DIRS:
            if a_code == act_thru:
                nx, ny = px + dx, py + dy
                if 0 <= ny < ROWS and 0 <= nx < COLS and (int(grid[ny, nx]) in (2, 4, 5)):
                    if bombs_now == 0 and has_safe_escape(grid, px, py, px, py, flame_r, flame_pass, live_enemies, wall_pass):
                        return 9
                    return 0
                if 0 <= ny < ROWS and 0 <= nx < COLS and not avoid[ny, nx]:
                    return act_thru

    return 0


def solve_stage_bfs(
    env: RlEnv,
    style: str,
    stage: int,
    start_rec: dict,
    budget_s: float,
    seed: int,
) -> tuple[np.ndarray, dict | None, dict, bool]:
    """Run N=32 parallel BFS-guided envs with progress checkpointing until stage clears."""
    is_final = (stage == N_STAGES)
    N = env.n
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
    m0 = r0[SL_MAP]
    soft0 = max(1, int(np.isin(m0, SOFT_SET).sum()))
    en0 = max(1, int((r0[SL_ES] != 0).sum()))

    # Progress-checkpoint archive (keyed by (enemies_killed, door_open, pu_got, soft_bucket))
    cells: dict[tuple[int, int, int, int], int] = {(0, 0, 0, 0): ROOT}
    free_slots = list(range(CAP - 16, ROOT, -1))
    node_parent = [-1]
    node_actions = [np.zeros(0, dtype=np.int16)]
    slot_to_node = np.full(CAP, -1, dtype=np.int32); slot_to_node[ROOT] = 0
    slot_prog = np.zeros(CAP, dtype=np.float64)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    slot_M = np.zeros((CAP, bm.N_M), dtype=np.float32)
    slot_M[ROOT, bm.M_LIVES] = float(r0[I_LIVES])
    slot_visits = np.zeros(CAP, dtype=np.float64)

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

    best_sol = None
    t0 = time.time()
    t_first = None
    last_hb = t0
    waves = 0
    jitters = np.linspace(0.01, 0.16, N)
    base_perms = [
        (0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
        (1, 0, 3, 2), (2, 1, 0, 3), (3, 2, 1, 0), (0, 3, 2, 1),
    ]
    dir_orders = [base_perms[i % len(base_perms)] for i in range(N)]

    while True:
        now = time.time()
        if best_sol is not None and (now - t_first) >= 4.0:
            break
        if best_sol is None and ((now - t0) >= budget_s or (waves >= 50 and len(cells) <= 2 and (now - t0) >= 25.0)):
            break
        if now - last_hb >= 15.0:
            last_hb = now
            max_ek = max((k[0] for k in cells), default=0)
            has_do = max((k[1] for k in cells), default=0)
            print(
                f'[bm-bfs:{style:10s}] S{stage:02d} hb {now-t0:4.0f}s | w={waves} cells={len(cells)} '
                f'ek={max_ek}/{en0} door={has_do} sol={"YES" if best_sol else "no"}',
                flush=True,
            )
        waves += 1

        sids_k = np.fromiter(cells.values(), dtype=np.int32, count=len(cells))
        progs = slot_prog[sids_k]
        gap = np.maximum(0.0, float(progs.max()) - progs)
        wt = (1.0 / np.power(slot_visits[sids_k] + 1.0, 0.7)) * np.exp(-gap / 20.0)
        wt = np.maximum(1e-9, wt)
        w.fill(0.0); w[sids_k] = wt / wt.sum()
        env.set_level_plan(0, 1.0, w)
        env.kill.fill_(1); env.actions.fill_(0); env.step(); env.kill.fill_(0)

        start_sids = env.cur_start.numpy().astype(np.int32).copy()
        valid_s = (start_sids >= ROOT) & (start_sids < CAP) & (slot_to_node[np.clip(start_sids, 0, CAP - 1)] >= 0)
        start_sids = np.where(valid_s, start_sids, ROOT)
        np.add.at(slot_visits, start_sids, 1.0)

        cur_node = slot_to_node[start_sids].copy()
        cur_steps = slot_steps[start_sids].copy()
        cur_M = slot_M[start_sids].copy()
        cur_alive = np.ones(N, dtype=bool)
        prev_ram = env.ram.numpy().copy()
        since_kill = np.full(N, 99, dtype=np.int32)
        visited = np.zeros((N, ROWS, COLS), dtype=bool)
        danger_ttl = np.zeros((N, ROWS, COLS), dtype=np.int16)
        last_act = np.zeros(N, dtype=np.int16)
        last_xy = np.full((N, 2), -1, dtype=np.int32)
        hold_rem = np.zeros(N, dtype=np.int32)

        B_LEN = 320
        act_buf = np.zeros((N, B_LEN), dtype=np.int16)

        for st in range(B_LEN):
            if not np.any(cur_alive):
                break
            a_out = np.zeros(N, dtype=np.int16)
            for i in np.flatnonzero(cur_alive):
                px_i = int(prev_ram[i, I_X]); py_i = int(prev_ram[i, I_Y])
                es_i = prev_ram[i, SL_ES]
                live_m = (es_i >= 1) & (es_i <= 8)
                e_close = bool(np.any(live_m & ((np.abs(prev_ram[i, SL_EX].astype(np.int32) - px_i) + np.abs(prev_ram[i, SL_EY].astype(np.int32) - py_i)) <= 4)))
                recompute = (
                    hold_rem[i] <= 0
                    or e_close
                    or px_i != last_xy[i, 0]
                    or py_i != last_xy[i, 1]
                    or last_act[i] in (0, 9, 27)
                )
                if recompute:
                    act_i = choose_bfs_action(
                        prev_ram[i], style, stage, visited[i], rng, float(jitters[i]), soft0, int(cur_steps[i]), dir_orders[i], danger_ttl[i]
                    )
                else:
                    # Still decay danger_ttl on held ticks!
                    danger_ttl[i][danger_ttl[i] > 0] -= 1
                    hold_rem[i] -= 1
                    act_i = int(last_act[i])
                if recompute:
                    last_act[i] = act_i
                    last_xy[i, 0] = px_i; last_xy[i, 1] = py_i
                    hold_rem[i] = 0 if act_i in (0, 9, 27) else 3
                a_out[i] = act_i
            act_buf[:, st] = a_out
            env.actions[:] = torch.from_numpy(a_out)
            env.step()

            ram = env.ram.numpy()
            done_np = env.done.numpy().astype(bool)
            ev_np = env.events.numpy()
            st_c = ram[:, I_STAGE].astype(np.int32)
            run_c = ram[:, I_RUN].astype(np.int32)
            dy_c = (ram[:, I_DY1] == 1) | (ram[:, I_DY2] == 1)
            ctrl0 = (prev_ram[:, I_RUN] == 1) & (prev_ram[:, I_CTRL] == 1) & (prev_ram[:, I_DY1] == 0) & (prev_ram[:, I_DY2] == 0)
            ctrl1 = (run_c == 1) & (ram[:, I_CTRL] == 1) & (~dy_c)
            same = cur_alive & (~done_np) & ctrl0 & ctrl1 & (prev_ram[:, I_STAGE] == ram[:, I_STAGE])

            m_p = prev_ram[:, SL_MAP]
            m_n = ram[:, SL_MAP]
            bombs_d = np.where(same, ((m_p != 3) & (m_n == 3)).sum(axis=1), 0)
            soft_p = (m_p == 2) | (m_p == 4) | (m_p == 5)
            soft_n = (m_n == 2) | (m_n == 4) | (m_n == 5)
            soft_d = np.where(same, (soft_p & (~soft_n)).sum(axis=1), 0)
            pu_d = np.where(same, ((m_p == 6) & (m_n != 6)).sum(axis=1), 0)

            es0 = prev_ram[:, SL_ES]
            es1 = ram[:, SL_ES]
            kills_d = np.where(same, ((es0 >= 1) & (es0 <= 8) & (es1 == 9)).sum(axis=1), 0)
            multi_d = np.zeros(N, dtype=np.int32)
            for i in range(N):
                kd = int(kills_d[i])
                if kd > 0:
                    if since_kill[i] <= 8:
                        multi_d[i] = kd
                    elif kd >= 2:
                        multi_d[i] = kd - 1
                    since_kill[i] = 0
                else:
                    since_kill[i] = min(99, int(since_kill[i]) + 1)

            px_c, py_c = ram[:, I_X].astype(np.int32), ram[:, I_Y].astype(np.int32)
            walk_d = same & ((prev_ram[:, I_X].astype(np.int32) != px_c) | (prev_ram[:, I_Y].astype(np.int32) != py_c))
            live_e = (es1 >= 1) & (es1 <= 8)
            dist_e = np.abs(ram[:, SL_EX].astype(np.int32) - px_c[:, None]) + np.abs(ram[:, SL_EY].astype(np.int32) - py_c[:, None])
            near_e = same & np.any(live_e & (dist_e <= 2), axis=1)

            died_step = cur_alive & ctrl0 & dy_c
            cur_steps += cur_alive.astype(np.int32)
            cur_M[:, bm.M_LIVE] += (cur_alive & ctrl1).astype(np.float32)
            cur_M[:, bm.M_BOMBS] += bombs_d.astype(np.float32)
            cur_M[:, bm.M_SOFT] += soft_d.astype(np.float32)
            cur_M[:, bm.M_KILLS] += kills_d.astype(np.float32)
            cur_M[:, bm.M_MULTI] += multi_d.astype(np.float32)
            cur_M[:, bm.M_PU] += pu_d.astype(np.float32)
            cur_M[:, bm.M_WALK] += walk_d.astype(np.float32)
            cur_M[:, bm.M_NEAR] += near_e.astype(np.float32)
            cur_M[:, bm.M_DEATHS] += died_step.astype(np.float32)
            cur_M[:, bm.M_LIVES] = np.where(cur_alive, ram[:, I_LIVES].astype(np.float32), cur_M[:, bm.M_LIVES])

            # Never tolerate deaths during BFS search (keeps lives growing +1 every stage!)
            bad_now = cur_alive & (died_step | (ram[:, I_LIVES] == 255) | (cur_steps >= 4500))
            if is_final:
                won_now = cur_alive & (~bad_now) & (((ev_np & 8) != 0) | (st_c > N_STAGES))
            else:
                won_now = cur_alive & (~bad_now) & (st_c > stage)

            if np.any(won_now):
                for idx in np.flatnonzero(won_now):
                    sc_val = bm.style_score(style, int(cur_steps[idx]), cur_M[idx])
                    if best_sol is None or sc_val > best_sol[0]:
                        full_a = reconstruct(int(cur_node[idx]), act_buf[idx, :st + 1].copy())
                        env.place_save(0, torch.tensor([int(idx)], dtype=torch.int32), torch.tensor([CAP - 2], dtype=torch.int32))
                        end_rec = slotlib.read(env, 0, [CAP - 2])
                        best_sol = (sc_val, full_a, cur_M[idx].copy(), end_rec)
                        if t_first is None:
                            t_first = time.time()
                            lv = max(1.0, cur_M[idx, bm.M_LIVE])
                            print(
                                f'[bm-bfs:{style:10s}] *** S{stage:02d} CLEARED in {t_first-t0:.1f}s! '
                                f'steps={len(full_a)} bm={cur_M[idx,bm.M_BOMBS]:.0f} sf={cur_M[idx,bm.M_SOFT]:.0f} '
                                f'mk={cur_M[idx,bm.M_MULTI]:.0f} pu={cur_M[idx,bm.M_PU]:.0f} '
                                f'wk={cur_M[idx,bm.M_WALK]:.0f} nr={cur_M[idx,bm.M_NEAR]/lv:.2f} ***',
                                flush=True,
                            )
                cur_alive[won_now] = False

            cur_alive &= (~bad_now) & (~(done_np & (~won_now)))

            # Save progress checkpoints every 6 ticks on safe grounded tiles (no active bombs!)
            if st % 6 == 5 and len(free_slots) > 40:
                se, ss = [], []
                for i in np.flatnonzero(cur_alive & ctrl1 & (st_c == stage)):
                    g_i = ram[i, SL_MAP]
                    if np.any(g_i == 3) or np.any(g_i >= 9):
                        continue  # only checkpoint when no bomb/flame is active!
                    ek = max(0, en0 - int((ram[i, SL_ES] != 0).sum()))
                    do = 1 if np.any(g_i == 8) else 0
                    pu = int(cur_M[i, bm.M_PU] > 0)
                    sf_b = min(14, int(cur_M[i, bm.M_SOFT]) // 3)
                    wk_b = min(12, int(cur_M[i, bm.M_WALK]) // 120) if style == 'explorer' else 0
                    k = (ek, do, pu, sf_b + wk_b * 16)
                    want_pu_s = (style == 'collector') or (style != 'precision' and stage in (3, 4, 10, 30))
                    pv = ek * 14.0 + do * 18.0 + pu * (28.0 if want_pu_s else 4.0) + sf_b * (5.0 if style == 'demolition' else 1.5) + wk_b * 4.0
                    if k not in cells and len(free_slots) > 16:
                        sid = free_slots.pop(); cells[k] = sid
                        nid = len(node_parent)
                        node_parent.append(int(cur_node[i]))
                        node_actions.append(act_buf[i, :st + 1].copy())
                        slot_to_node[sid] = nid
                        slot_prog[sid] = pv
                        slot_steps[sid] = int(cur_steps[i])
                        slot_M[sid] = cur_M[i]
                        slot_visits[sid] = 0.0
                        se.append(int(i)); ss.append(sid)
                if se:
                    env.place_save(0, torch.tensor(se, dtype=torch.int32), torch.tensor(ss, dtype=torch.int32))
            prev_ram = ram.copy()

    if best_sol is None:
        return np.zeros(0, dtype=np.int16), None, {}, False
    sc_val, full_a, M_end, end_rec = best_sol
    lv = max(1.0, float(M_end[bm.M_LIVE]))
    info = dict(
        stage=stage, steps=int(len(full_a)), score=float(sc_val), live=lv,
        bombs_placed=float(M_end[bm.M_BOMBS]), soft_blocks_destroyed=float(M_end[bm.M_SOFT]),
        enemies_killed=float(M_end[bm.M_KILLS]), multi_kills=float(M_end[bm.M_MULTI]),
        power_ups_collected=float(M_end[bm.M_PU]), tiles_walked=float(M_end[bm.M_WALK]),
        near_enemy_frac=float(M_end[bm.M_NEAR] / lv), deaths=float(M_end[bm.M_DEATHS]),
    )
    return full_a, end_rec, info, True


def run_style_worker(args_tuple):
    style, out_root, budget_s, seed, n_envs, omp_threads = args_tuple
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

        CAP = 1024
        env = RlEnv(
            {'bomberman': n_envs}, device='cpu', seed=seed + BM_STYLES.index(style) * 37,
            sticky=False, idle_max=0, dropout=False,
            level_cap=CAP, level_slots=64, pictures=False, lib_path=lib_path
        )
        env.bind_ram(BFS_RAM_ADDRS)

        all_acts = []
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
                print(f'[bm-bfs:{style:10s}] Loaded cached S{stage:02d} ({len(z_acts)} decs)', flush=True)
                continue

            ok = False
            for att in range(3):
                z_acts, end_rec, z_info, ok = solve_stage_bfs(env, style, stage, cur_rec, budget_s=budget_s, seed=seed + att * 7919)
                if ok:
                    break
                # If unlucky spawn map killed wave 1 quickly, jitter cur_rec slightly by re-running stage from stage-1's end with extra delay?
                # Better: shift seed & also allow 1-life tanking on retry 2 if spawn is super tight!
                print(f'[bm-bfs:{style:10s}] S{stage:02d} retry {att+1}/3...', flush=True)
            if not ok and stage > 1:
                # Re-clear stage-1 with a new seed to get a fresh RNG stage map for `stage`!
                print(f'[bm-bfs:{style:10s}] S{stage:02d} unlucky spawn map -> re-seeding S{stage-1:02d} for fresh map!', flush=True)
                prev_rec = window_recs[-2]
                z_prev, end_prev, info_prev, ok_p = solve_stage_bfs(env, style, stage - 1, prev_rec, budget_s=budget_s, seed=seed + stage * 1337 + 99)
                if ok_p:
                    tr_p, next_p = bm.build_transition_actions(end_prev, stage, lib_path)
                    z_prev_full = np.concatenate([z_prev, tr_p])
                    np.save(style_dir / f'stage_{stage-1:02d}_acts.npy', z_prev_full)
                    np.savez(style_dir / f'stage_{stage-1:02d}_end.npz', **next_p)
                    (style_dir / f'stage_{stage-1:02d}_meta.json').write_text(json.dumps(info_prev, indent=2))
                    all_acts[-1] = z_prev_full
                    stage_summaries[-1] = info_prev
                    cur_rec = next_p
                    window_recs[-1] = cur_rec
                    window_offsets[-1] = sum(len(x) for x in all_acts)
                    for att in range(3):
                        z_acts, end_rec, z_info, ok = solve_stage_bfs(env, style, stage, cur_rec, budget_s=budget_s, seed=seed + 50000 + att * 7919)
                        if ok:
                            break
                        print(f'[bm-bfs:{style:10s}] S{stage:02d} post-reseed retry {att+1}/3...', flush=True)
            if not ok:
                raise RuntimeError(f'[{style}] Failed to clear S{stage:02d}')

            if stage < N_STAGES:
                trans_acts, next_start_rec = bm.build_transition_actions(end_rec, stage + 1, lib_path)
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
                z_full = np.concatenate([z_acts, np.zeros(300, dtype=np.int16)])
                np.save(ckpt_acts, z_full)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                stage_summaries.append(z_info)

        del env
        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'bomberman': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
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
        summary = dict(style=style, won=bool(won_v), decisions=int(len(full_route)), end_code=int(end_c), max_level=int(max_lvl), stages=stage_summaries)
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f'[bm-bfs:{style:10s}] === COMPLETE! power-on won={won_v} decs={len(full_route)} max_lvl={max_lvl} ===', flush=True)
        return style, won_v, len(full_route)
    except Exception:
        traceback.print_exc()
        return style, False, 0


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', type=Path, default=REPO / 'runs/rl/bomberman/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=['fast'])
    ap.add_argument('--max-workers', type=int, default=1)
    ap.add_argument('--threads-per-worker', type=int, default=6)
    ap.add_argument('--n-envs', type=int, default=32)
    ap.add_argument('--budget-s', type=float, default=120.0)
    ap.add_argument('--seed', type=int, default=100)
    args = ap.parse_args()

    nw = min(args.max_workers, len(args.styles))
    print(f'Launching {len(args.styles)} Bomberman BFS styles ({nw}x{args.threads_per_worker} = {nw*args.threads_per_worker} CPU threads, 0% GPU)...', flush=True)
    work = [(s, str(args.out_root), args.budget_s, args.seed, args.n_envs, args.threads_per_worker) for s in args.styles]
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(run_style_worker, work)
    print('\n=== BOMBERMAN BFS FINISHED ===', flush=True)
    for st, ok, decs in results:
        print(f'  {st:12s} | won={ok} | {decs}', flush=True)


if __name__ == '__main__':
    main()
