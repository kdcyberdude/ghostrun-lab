"""Build exact stride-500 sliding-window checkpoints from any verified full_win_route.npz.

Replays `buttons` from TRUE power-on (p_saved=0.0, 0 pixel diff from power-on eval!) on a single
fast CPU RlEnv (~275 steps/s -> ~50s for a 15,000-step full game), saving exact NES save-states
every `stride` steps (default 500) so the 2-GPU trainer trains ALL 15 stages, ALL 14 cross-stage
GRU transitions, AND the Garuda boss fight simultaneously from chunk 1!
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))

from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def build_windows(route_path: Path, stride: int = 500, window_len: int = 1100, force: bool = False) -> Path:
    out_path = route_path.with_name('route_windows.npz')
    if out_path.exists() and not force:
        return out_path
    with np.load(route_path, allow_pickle=False) as d:
        btns = d['buttons'].astype(np.int16)
        entry_steps = d['entry_steps'].astype(np.int64) if 'entry_steps' in d.files else np.array([0], dtype=np.int64)

    T = len(btns)
    # Capture points: t=4 (exact 0-pixel-diff Stage 1 start; t=0..3 covered by true power-on slot -1!) + every stride + stage entrances
    pts = {4} | set(range(stride, max(stride, T - 64), stride))
    for es in entry_steps.tolist():
        if 4 <= es < T - 16:
            pts.add(int(es))
    pts = sorted(pts)

    env = RlEnv({'kage': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
                level_cap=2, level_slots=1)
    env.set_restore_exact(True)
    env.set_level_plan(0, 0.0, np.array([1.0, 0.0], dtype=np.float64))
    env.bind_ram([0x02, 0x40, 0x6F0])
    env.start()

    states = {k: [] for k in slotlib.FIELDS}
    win_starts = []
    win_ends = []
    win_stages = []
    win_prev = []

    pts_set = set(pts)
    won = False
    t0 = time.time()
    for t in range(T):
        if t in pts_set:
            env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32))
            st = slotlib.read(env, 0, [1])
            for k in slotlib.FIELDS:
                states[k].append(st[k])
            win_starts.append(t)
            win_ends.append(min(T, t + window_len))
            stg = int(env.ram[0, 1]) if int(env.ram[0, 0]) == 0 and int(env.ram[0, 1]) < 15 else 0
            win_stages.append(stg)
            win_prev.append(int(btns[t - 1]) if t > 0 else 0)
        env.actions[0] = int(btns[t])
        env.step()
        if bool(env.done[0]):
            won = int(env.info[0, 2]) == 2
            break
    del env
    assert won, f'Replay of {route_path} did not win (stopped at t={t}/{T})!'

    # Also store window 0 (t=0..min(T, window_len)) metadata; trainer uses slot -1 for true power-on
    tmp = out_path.with_name(out_path.name + '.tmp.npz')
    np.savez_compressed(
        tmp,
        buttons=btns,
        win_starts=np.asarray(win_starts, dtype=np.int64),
        win_ends=np.asarray(win_ends, dtype=np.int64),
        win_stages=np.asarray(win_stages, dtype=np.int64),
        win_prev=np.asarray(win_prev, dtype=np.int16),
        **{f'win_{k}': np.concatenate(v, axis=0) for k, v in states.items()},
        meta=json.dumps(dict(stride=stride, window_len=window_len, n_windows=len(win_starts), total_steps=T)),
    )
    os.replace(tmp, out_path)
    print(f'[windows] Built {out_path}: {len(win_starts)} exact windows (stride={stride}, len={window_len}, T={T}) in {time.time()-t0:.1f}s', flush=True)
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('routes', nargs='+')
    ap.add_argument('--stride', type=int, default=500)
    ap.add_argument('--window-len', type=int, default=1100)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    for r in a.routes:
        build_windows(Path(r), stride=a.stride, window_len=a.window_len, force=a.force)
