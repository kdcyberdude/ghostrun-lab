#!/usr/bin/env python3
"""Render full-game MP4 videos for all 8 styles of a game in parallel on CPU (0% GPU).

Replays each `<routes_dir>/<style>/full_win_route.npz` from exact power-on using
`librlenv_cpu.so` (`pictures=True`) and pipes crisp RGB24 frames to ffmpeg
(2x nearest-neighbor upscale 512x480, 60fps, yuv420p H.264 — universally playable).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))

from evaluate import Mp4Writer, PAL  # noqa: E402
from game_styles import GAME_STYLES  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def render_one(args_tuple):
    game, style, route_path, out_mp4, speed, scale = args_tuple
    os.environ['NES_ROM_DIR'] = os.environ.get('NES_ROM_DIR', '/home/kd/Desktop/roms')
    os.environ['OMP_NUM_THREADS'] = '1'
    torch.set_num_threads(1)

    t0 = time.time()
    route_p = Path(route_path)
    out_p = Path(out_mp4)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    d = np.load(route_p, allow_pickle=True)
    buttons = d['buttons'].astype(np.int16)
    has_boot = all(f'boot_{k}' in d for k in slotlib.FIELDS)

    env = RlEnv(
        {game: 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        level_cap=68, level_slots=64, pictures=True,
        lib_path=REPO / 'rl/build/librlenv_cpu.so',
    )
    if has_boot:
        env.set_restore_exact(True)
        slotlib.write(env, 0, [0], {k: d[f'boot_{k}'] for k in slotlib.FIELDS})
        w = np.zeros(68); w[0] = 1.0
        env.set_level_plan(0, 1.0, w)
    env.start()

    fps = max(1, 60 // speed)
    # Exact RlEnv frame dimensions are H=224, W=240 (matching rl/evaluate.py Mp4Writer)!
    h_in, w_in = int(env.obs.shape[2]), int(env.obs.shape[3])
    video = Mp4Writer(out_p, w=w_in, h=h_in, fps=fps, scale=scale)

    n_frames = 0
    f_idx = 0
    won = False
    end_reason = 'trunc'
    max_lvl = 0
    deaths = 0
    for b in buttons:
        env.actions[0] = int(b)
        env.step()
        done = bool(env.done[0].item())
        ev = int(env.events[0].item())
        if ev & 8:
            won = True
        if ev & 4:
            deaths += 1
        max_lvl = max(max_lvl, int(env.level_now[0].item()))
        if not done:
            obs_np = env.obs[0].numpy().astype(np.int32)      # (4, 224, 240)
            emph_np = env.emph[0].numpy().astype(np.int32)    # (4, 224)
            for k in range(4):
                if f_idx % speed == 0:
                    rgb = PAL[obs_np[k] | (emph_np[k, :, None] << 6)]
                    video.write(rgb)
                    n_frames += 1
                f_idx += 1
        else:
            inf = env.info[0].numpy()
            end_reason = END_NAMES.get(int(inf[2]), str(int(inf[2])))
            max_lvl = max(max_lvl, int(inf[4]))
            won = won or (end_reason == 'won')
            break

    video.close()

    dt = time.time() - t0
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f'[{game}:{style:12s}] DONE {dt:5.1f}s | {n_frames:6d} frames ({n_frames/fps:5.1f}s) | '
          f'won={won} end={end_reason} max_lvl={max_lvl} deaths={deaths} | {mb:.1f} MB -> {out_p}', flush=True)
    return dict(style=style, path=str(out_p), frames=n_frames, duration_s=round(n_frames / fps, 1),
                size_mb=round(mb, 2), won=won, end_reason=end_reason, max_lvl=max_lvl, deaths=deaths,
                render_s=round(dt, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True)
    ap.add_argument('--routes-dir', type=Path, required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--styles', nargs='+', default=None)
    ap.add_argument('--speed', type=int, default=1, help='1 = 60fps real-time, 2 = 2x speed')
    ap.add_argument('--scale', type=int, default=2, help='integer nearest-neighbor upscale (2 => 512x480)')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    styles = args.styles or list(GAME_STYLES[args.game])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in styles:
        rp = args.routes_dir / s / 'full_win_route.npz'
        if not rp.exists():
            rp = args.routes_dir / s / 'route.npz'
        if not rp.exists():
            raise FileNotFoundError(f'Missing route for {s}: {rp}')
        jobs.append((args.game, s, str(rp), str(args.out_dir / f'{args.game}_{s}.mp4'), args.speed, args.scale))

    t0 = time.time()
    ctx = mp.get_context('spawn')
    with ctx.Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(render_one, jobs)
    (args.out_dir / 'videos_manifest.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Rendered {len(results)} videos in {time.time() - t0:.1f}s -> {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
