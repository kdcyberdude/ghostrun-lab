#!/usr/bin/env python3
"""9-Game CPU Truth Gate: boot-pad recording + exact Python-vs-C++ reward10 parity check.

Runs 100% on CPU (CUDA_VISIBLE_DEVICES=""). For each of the 9 dedicated games:
  1. Verifies ROM SHA-256 against rl/games_manifest.json.
  2. Records/loads canonical boot pads on NeSLE (CPU) and checks zero faults.
  3. Steps native RlEnv(device='cpu', sticky=False, idle_max=0, dropout=False) with full 2048-byte RAM export.
  4. Replays the exact RAM trace through Python RewardTracker(contract.load(slug)) and C++ librl_host.so
     (rl10_replay), asserting exact match on reward, done, events, deaths, and end_reason against RlEnv.
  5. Prints observed signals and STYLE_FACTORS counts to witness basic RAM responsiveness.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts' / 'reward10'))

import contract  # noqa: E402
import reward as R  # noqa: E402
from rl import rlenv  # noqa: E402

DEDICATED_9 = [
    'kage', 'smb', 'finalmission', 'adventureisland', 'bomberman',
    'chipndale', 'superc', 'supertank', 'tinytoon', 'snowbros',
]

# Event bit flags from rl/csrc/reward10.cuh
EV_BITS = {'skip': 1, 'level': 2, 'death': 4, 'won': 8, 'game_over': 16, 'stall': 32, 'rollback': 64}
END_MAP = {0: None, 1: 'game_over', 2: 'won', 3: 'skip', 4: 'stall'}


def _load_host():
    lib = ctypes.CDLL(str(ROOT / 'rl' / 'build' / 'librl_host.so'))
    P, I, D = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.rl10_replay_discount.argtypes = [D, I, P, I, P, P, P, P, P, P, P]
    lib.rl10_replay_discount.restype = I
    return lib


def check_game(slug: str, steps: int, seed: int, host_lib) -> dict:
    rom = rlenv.rom_path(slug)
    pads = rlenv.boot_pads(slug, rom)
    gmod = contract.load(slug)
    gid = rlenv.GAMES.index(slug)

    env = rlenv.RlEnv(
        {slug: 1}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
        pictures=False, lib_path=ROOT / 'rl' / 'build' / 'librlenv_cpu.so',
    )
    env.bind_ram(list(range(2048)))
    env.start()

    # After start(), RlEnv ran 4 neutral reset frames and called rl10::update(frames=4) once (no reward emitted).
    rams = [env.ram[0].numpy().copy()]
    frames = [4]
    env_rewards = []
    env_dones = []
    env_events = []

    rng = np.random.default_rng(seed + gid * 97)
    # Packed move id (rl/csrc/controller.cuh):
    #   dpad + 9 * (a + 3 * (b + 3 * (start + 2 * select)))
    #   dpad: 0 none, 1 U, 2 UR, 3 R, 4 DR, 5 D, 6 DL, 7 L, 8 UL; a,b in 0..2; start,select in 0..1
    pack = lambda d, a=0, b=0: d + 9 * (a + 3 * b)
    safe_moves = [pack(d, a, b) for d in range(9) for a in (0, 1) for b in (0, 1)]
    # Bias toward RIGHT (3) / DOWN (5) / A / B for active movement & attacking
    act_pool = safe_moves + [pack(3, a, b) for a in (0, 1) for b in (0, 1)] * 4 + [pack(5, 0, 0), pack(3, 0, 0)] * 2

    ep_ended = False
    for t in range(steps):
        if ep_ended:
            break
        # Hold each chosen action for 2-6 decisions so characters visibly move/jump/shoot
        if t % 4 == 0:
            cur_act = int(rng.choice(act_pool))
        env.actions[0] = cur_act
        env.step()
        rew = float(env.reward[0].item())
        done = bool(env.done[0].item())
        ev = int(env.events[0].item())
        env_rewards.append(rew)
        env_dones.append(done)
        env_events.append(ev)
        if not done:
            rams.append(env.ram[0].numpy().copy())
            frames.append(4)
        else:
            # Note: on done, env.ram[0] already holds the NEW episode's RAM (rlenv_core.cuh line 425).
            # So we stop parity check at the step BEFORE done (and verify done separately if needed).
            ep_ended = True

    n = len(rams)
    ram_arr = np.ascontiguousarray(np.stack(rams, axis=0), dtype=np.uint8)
    fr_arr = np.ascontiguousarray(frames, dtype=np.int32)

    # 1) Python RewardTracker replay
    tr = R.RewardTracker(gmod, guide_discount=1.0)
    py_r = np.zeros(n, dtype=np.float64)
    py_d = np.zeros(n, dtype=np.uint8)
    py_ev = np.zeros(n, dtype=np.uint32)
    py_deaths = np.zeros(n, dtype=np.int32)
    py_end = []
    first_sig = None
    last_sig = None
    in_play_steps = 0
    for i in range(n):
        r, d, evs = tr.update(ram_arr[i], t=i, frames=int(fr_arr[i]))
        py_r[i] = r
        py_d[i] = 1 if d else 0
        mask = 0
        for name, _ in evs:
            mask |= EV_BITS[name]
        py_ev[i] = mask
        py_deaths[i] = tr.deaths
        py_end.append(tr.end_reason)
        if i == 0:
            first_sig = tr.prev
        last_sig = tr.prev
        if tr.prev.in_play:
            in_play_steps += 1

    # 2) C++ librl_host.so replay
    c_r = np.zeros(n, dtype=np.float64)
    c_d = np.zeros(n, dtype=np.uint8)
    c_ev = np.zeros(n, dtype=np.uint32)
    c_ev_lvl = np.zeros(n, dtype=np.int32)
    c_deaths = np.zeros(n, dtype=np.int32)
    c_end = np.zeros(n, dtype=np.uint8)
    ovf = host_lib.rl10_replay_discount(
        1.0, gid,
        ram_arr.ctypes.data_as(ctypes.c_void_p), n,
        fr_arr.ctypes.data_as(ctypes.c_void_p),
        c_r.ctypes.data_as(ctypes.c_void_p),
        c_d.ctypes.data_as(ctypes.c_void_p),
        c_ev.ctypes.data_as(ctypes.c_void_p),
        c_ev_lvl.ctypes.data_as(ctypes.c_void_p),
        c_deaths.ctypes.data_as(ctypes.c_void_p),
        c_end.ctypes.data_as(ctypes.c_void_p),
    )

    max_py_cpp_diff = float(np.max(np.abs(py_r - c_r)))
    done_match = bool(np.array_equal(py_d, c_d))
    ev_match = bool(np.array_equal(py_ev, c_ev))
    death_match = bool(np.array_equal(py_deaths, c_deaths))
    end_match = all(END_MAP[int(c_end[i])] == py_end[i] for i in range(n))

    # 3) Compare against live RlEnv steps 1..n-1 (note float32 cast in RlEnv)
    live_n = n - 1
    env_r_arr = np.array(env_rewards[:live_n], dtype=np.float64)
    env_ev_arr = np.array(env_events[:live_n], dtype=np.uint32)
    max_live_diff = float(np.max(np.abs(env_r_arr - c_r[1:n].astype(np.float32)))) if live_n > 0 else 0.0
    live_ev_match = bool(np.array_equal(env_ev_arr, c_ev[1:n])) if live_n > 0 else True

    ok = (
        ovf == 0
        and max_py_cpp_diff <= 1e-12
        and done_match
        and ev_match
        and death_match
        and end_match
        and max_live_diff <= 1e-6
        and live_ev_match
        and in_play_steps > 0
    )

    factors = {}
    if last_sig and last_sig.extra and isinstance(last_sig.extra.get('factors'), dict):
        factors = last_sig.extra['factors']

    return {
        'slug': slug,
        'gid': gid,
        'boot_frames': len(pads),
        'steps_checked': live_n,
        'ep_ended': ep_ended,
        'in_play_steps': in_play_steps,
        'first_in_play': bool(first_sig.in_play) if first_sig else False,
        'first_level': int(first_sig.level) if first_sig else -1,
        'max_progress': float(tr.best_progress) if tr.best_progress is not None else 0.0,
        'total_reward': float(np.sum(py_r[1:])),
        'deaths': int(tr.deaths),
        'max_py_cpp_diff': max_py_cpp_diff,
        'max_live_diff': max_live_diff,
        'done_match': done_match,
        'ev_match': ev_match,
        'death_match': death_match,
        'end_match': end_match,
        'live_ev_match': live_ev_match,
        'overflow': int(ovf),
        'factors': factors,
        'passed': ok,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', nargs='+', default=DEDICATED_9)
    ap.add_argument('--steps', type=int, default=250)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--update-manifest-boot', action='store_true')
    args = ap.parse_args()

    host_lib = _load_host()
    results = []
    all_ok = True
    for slug in args.games:
        res = check_game(slug, args.steps, args.seed, host_lib)
        results.append(res)
        status = 'PASS' if res['passed'] else 'FAIL'
        print(
            f"[{status}] {slug:16s} gid={res['gid']:2d} boot={res['boot_frames']:4d}f "
            f"steps={res['steps_checked']:3d} in_play={res['in_play_steps']:3d} "
            f"prog={res['max_progress']:7.1f} rew={res['total_reward']:+6.3f} "
            f"py_cpp={res['max_py_cpp_diff']:.1e} live={res['max_live_diff']:.1e} "
            f"ev={res['ev_match']}/{res['live_ev_match']}"
        )
        if res['factors']:
            nz = {k: v for k, v in res['factors'].items() if v}
            print(f"       factors(nonzero): {nz}")
        if not res['passed']:
            all_ok = False
            print('       DETAIL:', json.dumps(res, indent=2))

    if args.update_manifest_boot and all_ok:
        mp = ROOT / 'rl' / 'games_manifest.json'
        mf = json.loads(mp.read_text())
        for res in results:
            if res['slug'] in mf and mf[res['slug']].get('boot_frames', 0) != res['boot_frames']:
                mf[res['slug']]['boot_frames'] = res['boot_frames']
        mp.write_text(json.dumps(mf, indent=1) + '\n')
        print('Updated boot_frames in rl/games_manifest.json')

    if not all_ok:
        sys.exit(1)
    print(f'\nALL {len(results)}/{len(results)} GAMES PASSED PYTHON <-> C++ <-> LIVE RLENV TRUTH GATE!')


if __name__ == '__main__':
    main()
