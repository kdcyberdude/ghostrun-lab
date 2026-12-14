#!/usr/bin/env python3
"""Unified 10-Game Stage 1 Route Builder & Window Generator (CPU/GPU, 0% GPU on CPU mode).

Two subcommands:
  1. convert-seed : Convert an existing verified route.npz (e.g. runs/routes/smb-game/route.npz)
                    into exact power-on `full_win_route.npz` + overlapping `route_windows.npz`
                    ready for multigame_3stage_trainer.py (--stage bc).
  2. search       : Stage-by-stage style-conditioned Go-Explore on CPU (uses mp 'spawn' safely
                    with OpenMP) to discover & optimize full-game winning routes for any of the
                    10 dedicated games and any of their 8 opposite styles.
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

from game_styles import DEDICATED_10, GAME_STYLES, GameStyleScorer  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def build_route_windows(slug: str, buttons: np.ndarray, out_dir: Path, win_len: int = 360,
                        win_stride: int = 240, exact_boot: bool = True, boot_rec: dict | None = None) -> dict:
    """Replay `buttons` from power-on (or boot_rec), verify win/levels, and save full_win_route.npz + route_windows.npz."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = REPO / 'rl' / 'build' / 'librlenv_cpu.so'
    cap = 1024
    env = RlEnv({slug: 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                level_cap=cap, level_slots=64, pictures=False, lib_path=lib_path)
    if boot_rec is not None:
        if exact_boot:
            env.set_restore_exact(True)
        slotlib.write(env, 0, [0], boot_rec)
        w = np.zeros(cap)
        w[0] = 1.0
        env.set_level_plan(0, 1.0, w)
    env.start()

    # Check if buttons replays cleanly directly from env.start()!
    btns = np.asarray(buttons, dtype=np.int16)
    win_starts, win_ends, win_stages, win_prev = [], [], [], []
    win_slot_ids = []
    entry_steps, entry_slot_ids = [], []
    next_place = 64

    seen_lvls = set()
    won = False
    deaths = 0
    max_lvl = 0
    end_reason = 'trunc'
    actual_len = 0

    for t in range(len(btns)):
        lvl_now = max(0, int(env.level_now[0].item()))
        if lvl_now not in seen_lvls and next_place < cap - 2:
            seen_lvls.add(lvl_now)
            env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([next_place], dtype=torch.int32))
            entry_steps.append(t)
            entry_slot_ids.append(next_place)
            next_place += 1
        if (t % win_stride == 0 or t == 0) and next_place < cap - 2 and (len(btns) - t) >= 16:
            env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([next_place], dtype=torch.int32))
            win_starts.append(t)
            win_ends.append(min(len(btns), t + win_len))
            win_stages.append(lvl_now)
            win_prev.append(int(btns[t - 1]) if t > 0 else 0)
            win_slot_ids.append(next_place)
            next_place += 1

        env.actions[0] = int(btns[t])
        env.step()
        actual_len = t + 1
        ev = int(env.events[0].item())
        if ev & 4:
            deaths += 1
        if ev & 8:
            won = True
        max_lvl = max(max_lvl, int(env.level_now[0].item()))
        if bool(env.done[0].item()):
            inf = env.info[0].numpy()
            end_reason = END_NAMES.get(int(inf[2]), str(int(inf[2])))
            won = won or (end_reason == 'won')
            max_lvl = max(max_lvl, int(inf[4]))
            break

    win_states = slotlib.read(env, 0, win_slot_ids) if win_slot_ids else {}
    entry_states = slotlib.read(env, 0, entry_slot_ids) if entry_slot_ids else {}

    meta = dict(game=slug, decisions=actual_len, won=bool(won), end_reason=end_reason,
                max_level=int(max_lvl), deaths=int(deaths), n_windows=len(win_starts),
                n_entries=len(entry_steps))
    fw_data = dict(buttons=btns[:actual_len], entry_steps=np.array(entry_steps, dtype=np.int64),
                   meta=json.dumps(meta))
    for k, v in entry_states.items():
        fw_data[f'entry_{k}'] = v
    np.savez_compressed(out_dir / 'full_win_route.npz', **fw_data)

    rw_data = dict(buttons=btns[:actual_len],
                   win_starts=np.array(win_starts, dtype=np.int64),
                   win_ends=np.array(win_ends, dtype=np.int64),
                   win_stages=np.array(win_stages, dtype=np.int64),
                   win_prev=np.array(win_prev, dtype=np.int16),
                   meta=json.dumps(meta))
    for k, v in win_states.items():
        rw_data[f'win_{k}'] = v
    np.savez_compressed(out_dir / 'route_windows.npz', **rw_data)
    (out_dir / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


# Packed move helper (rl/csrc/controller.cuh)
def _pack(d, a=0, b=0, st=0, sel=0):
    return d + 9 * (a + 3 * (b + 3 * (st + 2 * sel)))


def game_action_palette(slug: str, style_name: str) -> list[int]:
    """Curated, style-biased packed move palette for fast Stage 1 Go-Explore."""
    # dpad: 0=none, 1=U, 2=UR, 3=R, 4=DR, 5=D, 6=DL, 7=L, 8=UL
    if slug == 'finalmission':
        dirs = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        if style_name == 'low-attacker':
            return [_pack(d, 0, 0) for d in dirs] + [_pack(d, 0, 2) for d in (0, 3, 7)]
        if style_name == 'upper':
            return [_pack(d, 0, 2) for d in (1, 2, 8, 3, 7, 0)] * 2 + [_pack(d, 0, 2) for d in (4, 5, 6)]
        if style_name == 'lower':
            return [_pack(d, 0, 2) for d in (5, 4, 6, 3, 7, 0)] * 2 + [_pack(d, 0, 2) for d in (1, 2, 8)]
        if style_name == 'frontline':
            return [_pack(d, 0, 2) for d in (3, 2, 4, 1, 5, 0)] * 2 + [_pack(d, 0, 2) for d in (7, 8, 6)]
        if style_name == 'backline':
            return [_pack(d, 0, 2) for d in (7, 8, 6, 1, 5, 0)] * 2 + [_pack(d, 0, 2) for d in (3, 2, 4)]
        return [_pack(d, 0, 2) for d in dirs] + [_pack(d, 0, 1) for d in (0, 3, 7, 1, 5)]
    if slug == 'snowbros':
        base = [_pack(3, 0, 0), _pack(3, 0, 2), _pack(3, 1, 0), _pack(3, 1, 2),
                _pack(7, 0, 0), _pack(7, 0, 2), _pack(7, 1, 0), _pack(7, 1, 2),
                _pack(0, 1, 0), _pack(0, 0, 2), _pack(0, 1, 2), _pack(0, 0, 0)]
        if style_name == 'high-ground':
            base += [_pack(3, 1, 2), _pack(7, 1, 2), _pack(0, 1, 0)] * 2
        elif style_name == 'ground-fighter':
            base += [_pack(3, 0, 2), _pack(7, 0, 2), _pack(3, 0, 0), _pack(7, 0, 0)] * 2
        return base
    if slug == 'superc':
        base = [_pack(3, 0, 2), _pack(3, 1, 2), _pack(2, 0, 2), _pack(4, 0, 2),
                _pack(1, 0, 2), _pack(5, 0, 2), _pack(7, 0, 2), _pack(7, 1, 2),
                _pack(0, 1, 2), _pack(0, 0, 2), _pack(3, 0, 0)]
        if style_name == 'prone-sniper':
            base += [_pack(5, 0, 2), _pack(5, 0, 0)] * 3
        elif style_name == 'jumper':
            base += [_pack(3, 1, 2), _pack(1, 1, 2), _pack(0, 1, 2)] * 3
        return base
    if slug == 'supertank':
        base = [_pack(1, 0, 0), _pack(5, 0, 0), _pack(7, 0, 0), _pack(3, 0, 0),
                _pack(1, 2, 0), _pack(5, 2, 0), _pack(7, 2, 0), _pack(3, 2, 0),
                _pack(0, 2, 0), _pack(0, 0, 0)]
        if style_name == 'sniper':
            base += [_pack(1, 0, 0), _pack(5, 0, 0), _pack(7, 0, 0), _pack(3, 0, 0)] * 2
        elif style_name == 'trigger-happy':
            base += [_pack(1, 2, 0), _pack(5, 2, 0), _pack(7, 2, 0), _pack(3, 2, 0)] * 2
        return base
    if slug == 'bomberman':
        return [_pack(1, 0, 0), _pack(5, 0, 0), _pack(7, 0, 0), _pack(3, 0, 0),
                _pack(0, 0, 0), _pack(0, 1, 0), _pack(3, 1, 0), _pack(7, 1, 0),
                _pack(1, 1, 0), _pack(5, 1, 0)]
    if slug == 'chipndale':
        # Note START allowed in chipndale to clear TV cutscene after zone bosses!
        return [_pack(3, 0, 0), _pack(3, 1, 0), _pack(3, 0, 1), _pack(3, 1, 1),
                _pack(7, 0, 0), _pack(7, 1, 0), _pack(1, 0, 0), _pack(1, 1, 0),
                _pack(5, 0, 0), _pack(5, 0, 1), _pack(0, 1, 0), _pack(0, 0, 1),
                _pack(0, 0, 0), _pack(0, 0, 0, st=1)]
    if slug in ('adventureisland', 'tinytoon', 'smb'):
        if style_name == 'low-attacker':
            return [_pack(3, 0, 0), _pack(3, 1, 0), _pack(7, 0, 0), _pack(7, 1, 0), _pack(0, 1, 0), _pack(0, 0, 0)]
        return [_pack(3, 0, 1), _pack(3, 1, 1), _pack(3, 0, 0), _pack(3, 1, 0),
                _pack(7, 0, 0), _pack(7, 1, 0), _pack(0, 1, 0), _pack(5, 0, 0), _pack(0, 0, 0)]
    return [_pack(d, a, b) for d in (0, 1, 3, 5, 7) for a in (0, 1) for b in (0, 1)]


def search_single_game_cpu(
    slug: str,
    style_name: str,
    out_dir: Path,
    target_levels: int,
    max_seconds: float,
    n_envs: int = 32,
    seed: int = 1,
    allow_deaths: bool = True,
) -> dict:
    """Fast CPU Go-Explore search from power-on across levels 0..target_levels-1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    styles = GAME_STYLES[slug]
    style_idx = styles.index(style_name)
    palette = np.array(game_action_palette(slug, style_name), dtype=np.int16)
    lib_path = REPO / 'rl' / 'build' / 'librlenv_cpu.so'

    CAP = 4096
    LEVEL_SLOTS = 64
    env = RlEnv({slug: n_envs}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=CAP, level_slots=LEVEL_SLOTS, pictures=False, lib_path=lib_path)
    scorer = GameStyleScorer(slug, count=n_envs, device='cpu', gamma=0.995)
    env.bind_ram(scorer.ram_addrs)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    if allow_deaths:
        env.set_only_kill(True)
    env.start()

    # Archive state: slot 64 = power-on boot state!
    root_slot = LEVEL_SLOTS
    env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([root_slot], dtype=torch.int32))

    # Archive arrays
    max_cells = CAP - LEVEL_SLOTS
    cell_key_to_slot: dict[tuple, int] = {(-1, -1, -1): root_slot}
    slot_parent = np.full(CAP, -1, dtype=np.int32)
    slot_actions: dict[int, np.ndarray] = {root_slot: np.zeros(0, dtype=np.int16)}
    slot_level = np.zeros(CAP, dtype=np.int32)
    slot_prog = np.full(CAP, -1.0, dtype=np.float32)
    slot_style = np.zeros(CAP, dtype=np.float32)
    slot_visits = np.zeros(CAP, dtype=np.int32)
    slot_steps = np.zeros(CAP, dtype=np.int32)
    next_slot = root_slot + 1

    rng = np.random.default_rng(seed + style_idx * 1009)
    mood_t = torch.full((n_envs,), style_idx, dtype=torch.long)

    # Active episode buffers per env
    ROLL_MAX = 160
    cur_parent = np.full(n_envs, root_slot, dtype=np.int32)
    cur_buf = np.zeros((n_envs, ROLL_MAX), dtype=np.int16)
    cur_len = np.zeros(n_envs, dtype=np.int32)
    cur_style_acc = np.zeros(n_envs, dtype=np.float32)
    cur_act = rng.choice(palette, size=n_envs)
    cur_hold = rng.integers(2, 14, size=n_envs)

    # Set initial plan to root_slot
    w = np.zeros(CAP, dtype=np.float64)
    w[root_slot] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()
    before_ram = env.ram.clone()

    best_slot = root_slot
    best_lvl = 0
    best_prog = 0.0
    won_buttons = None
    t0 = time.time()
    t_log = t0
    total_decs = 0

    def reconstruct(sl: int, tail: np.ndarray | None = None) -> np.ndarray:
        parts = []
        s = int(sl)
        while s != root_slot and s >= 0:
            parts.append(slot_actions[s])
            s = int(slot_parent[s])
        parts.reverse()
        if tail is not None and len(tail) > 0:
            parts.append(tail)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    while (time.time() - t0) < max_seconds and won_buttons is None:
        # Refresh weighted sampling plan toward active frontier + top style cells
        active_slots = np.array(list(cell_key_to_slot.values()), dtype=np.int32)
        lvls = slot_level[active_slots]
        progs = slot_prog[active_slots]
        max_l = int(lvls.max())
        # Frontier band: prioritize highest level + near-frontier progress + under-visited cells
        on_top = lvls == max_l
        max_p = float(progs[on_top].max()) if on_top.any() else 0.0
        w.fill(0.0)
        for sl in active_slots:
            l = int(slot_level[sl])
            p = float(slot_prog[sl])
            vis = int(slot_visits[sl])
            if l == max_l:
                gap = max(0.0, max_p - p)
                fw = np.exp(-gap * 12.0) * (1.0 + 0.15 * max(0.0, float(slot_style[sl])))
            elif l == max_l - 1:
                fw = 0.05
            else:
                fw = 0.005
            w[sl] = fw / ((vis + 1.0) ** 0.7)
        s_w = w.sum()
        if s_w > 0:
            w /= s_w
        else:
            w[root_slot] = 1.0
        env.set_level_plan(0, 1.0, w)

        # Reset all envs onto sampled archive slots
        env.kill.fill_(1)
        env.actions.fill_(0)
        env.step()
        before_ram = env.ram.clone()
        cur_parent = env.cur_start.numpy().astype(np.int32)
        cur_parent = np.where(cur_parent < root_slot, root_slot, cur_parent)
        for sl in cur_parent:
            slot_visits[sl] += 1
        cur_len.fill(0)
        cur_style_acc[:] = slot_style[cur_parent]
        cur_act = rng.choice(palette, size=n_envs)
        cur_hold = rng.integers(2, 14, size=n_envs)
        env.kill.fill_(0)

        # Rollout burst (longer for Bomberman so bombs fuse/explode within a burst)
        burst_steps = int(rng.integers(96, 158)) if slug == 'bomberman' else int(rng.integers(48, 128))
        for st in range(burst_steps):
            change = cur_hold <= 0
            if change.any():
                k = int(change.sum())
                cur_act[change] = rng.choice(palette, size=k)
                cur_hold[change] = rng.integers(2, 14, size=k)
            cur_hold -= 1

            env.actions.copy_(torch.from_numpy(cur_act))
            env.step()
            total_decs += n_envs
            after_ram = env.ram.clone()
            ev = env.events.numpy()
            done_np = env.done.numpy().astype(bool)
            mile_t = torch.from_numpy(((ev & 2) != 0) | ((ev & 8) != 0))
            s_rew, _ = scorer.step(before_ram, after_ram, env.done, mile_t, mood_t)
            before_ram = after_ram

            cur_buf[np.arange(n_envs), cur_len] = cur_act
            cur_len += 1
            cur_style_acc += s_rew.numpy()

            lv_now = env.level_now.numpy()
            pr_now = env.progress_now.numpy()

            # Check wins / target reached / new cells
            save_e, save_s = [], []
            for i in range(n_envs):
                if done_np[i]:
                    continue
                evi = int(ev[i])
                li = int(lv_now[i])
                pi = float(pr_now[i]) if np.isfinite(pr_now[i]) else 0.0
                if (evi & 8) or (target_levels > 0 and li >= target_levels):
                    won_buttons = reconstruct(cur_parent[i], cur_buf[i, :cur_len[i]].copy())
                    best_lvl = max(best_lvl, li)
                    best_prog = max(best_prog, pi)
                    break
                if li > best_lvl or (li == best_lvl and pi > best_prog):
                    best_lvl = li
                    best_prog = pi
                # Spatial + progress + style cell key (fine enough for autoscrollers, mazes, and bosses!)
                sb = int(np.clip(np.floor(cur_style_acc[i] * 2.0), -2, 6))
                if slug == 'bomberman':
                    bx = int(after_ram[i, scorer.idx[0x28]].item()) // 3
                    by = int(after_ram[i, scorer.idx[0x2A]].item()) // 3
                    ckey = (li, int(np.floor(pi * 40.0)), bx, by, sb)
                elif slug == 'finalmission':
                    fx = int(after_ram[i, scorer.idx[0x40A]].item()) // 48
                    fy = int(after_ram[i, scorer.idx[0x3E6]].item()) // 48
                    ckey = (li, int(np.floor(pi * 120.0)), fx, fy, sb)
                elif slug == 'chipndale':
                    ca = int(after_ram[i, scorer.idx[0x6E]].item())
                    cy = (int(after_ram[i, scorer.idx[0x520]].item()) * 256 + int(after_ram[i, scorer.idx[0x510]].item())) // 64
                    ckey = (li, int(np.floor(pi * 80.0)), ca, cy, sb)
                elif slug == 'snowbros':
                    sx = int(after_ram[i, scorer.idx[0x476]].item()) // 32
                    sy = int(after_ram[i, scorer.idx[0x463]].item()) // 32
                    ckey = (li, int(np.floor(pi * 50.0)), sx, sy, sb)
                else:
                    ckey = (li, int(np.floor(pi * 50.0)), sb)
                cur_total_steps = int(slot_steps[cur_parent[i]] + cur_len[i])
                need_save = False
                if ckey not in cell_key_to_slot:
                    need_save = True
                else:
                    old_sl = cell_key_to_slot[ckey]
                    if old_sl != root_slot:
                        need_save = (cur_style_acc[i] > slot_style[old_sl] + 0.05) if style_name != 'fast' else (
                            cur_total_steps < slot_steps[old_sl]
                        )
                if need_save and next_slot < CAP - 2:
                    # Always allocate a fresh immutable slot so ancestor chains are NEVER corrupted!
                    sl = next_slot
                    next_slot += 1
                    cell_key_to_slot[ckey] = sl
                    slot_parent[sl] = cur_parent[i]
                    slot_actions[sl] = cur_buf[i, :cur_len[i]].copy()
                    slot_level[sl] = li
                    slot_prog[sl] = pi
                    slot_style[sl] = cur_style_acc[i]
                    slot_steps[sl] = cur_total_steps
                    save_e.append(i)
                    save_s.append(sl)
                    if li > slot_level[best_slot] or (li == slot_level[best_slot] and pi > slot_prog[best_slot]):
                        best_slot = sl

            if save_e:
                env.place_save(0, torch.tensor(save_e, dtype=torch.int32), torch.tensor(save_s, dtype=torch.int32))
            if won_buttons is not None or cur_len[0] >= ROLL_MAX - 1:
                break

        now = time.time()
        if now - t_log >= 15.0:
            t_log = now
            print(f'[{slug}:{style_name}] t={now-t0:5.1f}s decs={total_decs/1e3:6.1f}k '
                  f'cells={next_slot-root_slot:4d} best_lvl={best_lvl} best_prog={best_prog:.3f}', flush=True)

    final_btns = won_buttons if won_buttons is not None else reconstruct(best_slot)
    meta = build_route_windows(slug, final_btns, out_dir, exact_boot=True, boot_rec=None)
    meta['search_seconds'] = round(time.time() - t0, 1)
    meta['search_decisions'] = int(total_decs)
    meta['search_cells'] = int(next_slot - root_slot)
    meta['style'] = style_name
    (out_dir / 'summary.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(f'[{slug}:{style_name}] DONE: {meta}', flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='mode', required=True)

    c = sub.add_parser('convert-seed')
    c.add_argument('--game', required=True, choices=DEDICATED_10)
    c.add_argument('--route', type=Path, required=True)
    c.add_argument('--out-dir', type=Path, required=True)

    s = sub.add_parser('search')
    s.add_argument('--game', required=True, choices=DEDICATED_10)
    s.add_argument('--style', default='fast')
    s.add_argument('--out-dir', type=Path, required=True)
    s.add_argument('--target-levels', type=int, default=0, help='0 = until native won=True')
    s.add_argument('--max-seconds', type=float, default=120.0)
    s.add_argument('--n-envs', type=int, default=32)
    s.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    if args.mode == 'convert-seed':
        d = np.load(args.route, allow_pickle=True)
        meta_in = json.loads(str(d['meta'])) if 'meta' in d else {}
        btns = d['buttons'].astype(np.int16)
        exact = bool(meta_in.get('exact_restore', False))
        # When exact_restore=False, route_video.py ran 4 extra neutral frames after boot_mem (= 1 neutral decision before btns!)
        if not exact:
            btns = np.concatenate([np.zeros(1, dtype=np.int16), btns])
        meta = build_route_windows(args.game, btns, args.out_dir, exact_boot=True, boot_rec=None)
        print('Converted seed:', json.dumps(meta, indent=2))
    else:
        search_single_game_cpu(args.game, args.style, args.out_dir, args.target_levels,
                               args.max_seconds, args.n_envs, args.seed)


if __name__ == '__main__':
    main()
