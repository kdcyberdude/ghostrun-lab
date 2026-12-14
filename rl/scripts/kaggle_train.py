"""Offline Kaggle run using the lab's existing environment, PPO, and route finder."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

import torch

RL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL))
from model import Policy  # noqa: E402
from rlenv import RlEnv  # noqa: E402
from validate import play  # noqa: E402
sys.path.insert(0, str(RL / 'tests'))
from gpu_check import equality  # noqa: E402


def run(script, *args):
    subprocess.run([sys.executable, '-u', str(RL / script), *map(str, args)], check=True)


def evaluate(game, model, seed, count, steps, *, fixed_limit=False):
    model.eval()
    env = RlEnv({game: count}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=True, level_cap=64)
    if fixed_limit:
        env.set_episode_limit(steps)
    env.start()
    return play(model, next(model.parameters()).device, env, steps, one_life=False, seed=seed, detailed=True)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def report_hourly(run_dir, stop):
    while not stop.wait(3600):
        metrics = run_dir / 'metrics.jsonl'
        if metrics.exists():
            rows = metrics.read_text().splitlines()
            if len(rows) > 1:
                last = json.loads(rows[-2])  # the trainer may be writing the last line
                print('[hourly]', {key: last[key] for key in ('it', 'decisions', 'sps', 'gnorm', 'reward_mean', 'games')},
                      flush=True)


def ppo_args(a, run_dir, obs_host, rollout_split):
    return ['--run', run_dir, '--games', a.game, '--seed', a.seed, '--envs-per-game', a.envs,
            '--steps', a.steps, '--minibatch-envs', a.minibatch_envs, '--infer-chunk', a.infer_chunk,
            '--obs-host', obs_host, '--obs-pack6', obs_host, '--rollout-split', rollout_split,
            '--compile', a.compile, '--eval-every-minutes', 0, '--ckpt-minutes', 10]


def benchmark(a):
    """Compare fresh runs at the same seed and workload. The first two iterations warm up each layout."""
    report = {}
    decisions = a.envs * a.steps * a.benchmark_iters
    for name, obs_host, rollout_split in (('device', 0, 1), ('device_split', 0, 2), ('pinned_host', 1, 1)):
        with TemporaryDirectory(prefix=f'{name}-', dir=a.output) as tmp:
            run_dir = Path(tmp)
            started = time.time()
            clock_start = time.monotonic()
            run('train.py', *ppo_args(a, run_dir, obs_host, rollout_split), '--total-iters', a.benchmark_iters)
            wall_seconds = time.monotonic() - clock_start
            finished = time.time()
            rows = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
            if len(rows) != a.benchmark_iters or rows[-1]['decisions'] != decisions:
                raise RuntimeError(f'Incomplete benchmark for {name}')
            timed = rows[2:]
            report[name] = dict(obs_host=obs_host, rollout_split=rollout_split,
                                started=started, finished=finished, samples=timed,
                                median_decisions_per_second=median(row['sps'] for row in timed),
                                wall_seconds=wall_seconds, decisions_per_gpu_hour=decisions * 3600 / wall_seconds,
                                peak_torch_gb=max(row['mem_gb'] for row in rows))
            write_json(a.output / 'benchmark.json', report)
    winner = max(report, key=lambda name: report[name]['median_decisions_per_second'])
    cycle_winner = max(report, key=lambda name: report[name]['decisions_per_gpu_hour'])
    write_json(a.output / 'benchmark.json', dict(fastest=winner, fastest_end_to_end=cycle_winner, layouts=report))
    print(f'[benchmark] fastest steady throughput: {winner}, fastest complete experiment: {cycle_winner}', flush=True)


def train(a):
    out = a.output
    run_dir = out / 'ppo'
    checkpoint = run_dir / 'ckpt_rank0_latest.pt'
    info = run_dir / 'ckpt_info.json'
    args = ppo_args(a, run_dir, a.obs_host, a.rollout_split)
    if a.resume:
        run_dir.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        saved = torch.load(a.resume, map_location='cpu', weights_only=False, mmap=True)
        expected = dict(games=a.game, seed=a.seed, envs_per_game=a.envs, steps=a.steps,
                        minibatch_envs=a.minibatch_envs, infer_chunk=a.infer_chunk,
                        obs_host=a.obs_host, rollout_split=a.rollout_split, compile=a.compile)
        mismatches = {key: (saved['cfg'][key], value) for key, value in expected.items() if saved['cfg'][key] != value}
        if mismatches:
            raise ValueError(f'Resume configuration differs (checkpoint, current): {mismatches}')
        write_json(info, {key: saved[key] for key in ('it', 'decisions')})
        del saved
        # The trainer's atomic save replaces the link with a local checkpoint.
        checkpoint.symlink_to(a.resume.resolve(strict=True))
    if a.verify_resume and not checkpoint.exists():
        run('train.py', *args, '--total-iters', 2)
    previous = json.loads(info.read_text()) if info.exists() else None
    run('train.py', *args, '--time-limit', a.seconds)
    current = json.loads(info.read_text())
    if previous is not None and current['decisions'] <= previous['decisions']:
        raise RuntimeError(f'Checkpoint did not advance on resume: {previous} -> {current}')
    write_json(out / 'resume.json', dict(previous=previous, current=current, bytes=checkpoint.stat().st_size))
    metrics = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
    for row in metrics:
        for key in ('pg', 'v', 'ent', 'kl', 'gnorm', 'reward_mean', 'sps'):
            if not math.isfinite(row[key]):
                raise RuntimeError(f'Non-finite {key} at iteration {row["it"]}')
    s = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = s['cfg']
    torch.manual_seed(cfg['seed'] * 1000)
    model = Policy(core=cfg['core']).cuda()
    seed = a.seed + 10_000
    before = evaluate(a.game, model, seed, a.eval_envs, a.eval_steps)
    model.load_state_dict(s['model'])
    after = evaluate(a.game, model, seed, a.eval_envs, a.eval_steps)
    write_json(out / 'evaluation.json', dict(seed=seed, cap=a.eval_steps, initial=before, trained=after))

    if a.search_seconds:
        run('explore.py', '--whole-game', '--game', a.game, '--target', a.search_target,
            '--out', out / 'search', '--seed', a.seed, '--seconds', a.search_seconds,
            '--envs', a.search_envs, '--archive', 32_768)
        run('scripts/route_video.py', a.game, out / 'search' / 'route.npz',
            '--report', out / 'search' / 'replay.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game', required=True)
    p.add_argument('--output', type=Path, default=Path('/kaggle/working/ghostrun'))
    p.add_argument('--resume', type=Path)
    p.add_argument('--verify-resume', action='store_true',
                   help='checkpoint and restart after two warm-up updates on a fresh run')
    p.add_argument('--benchmark-iters', type=int, default=0,
                   help='only benchmark rollout layouts, with two warm-up iterations per layout')
    p.add_argument('--seconds', type=float, default=1_800)
    p.add_argument('--envs', type=int, default=2_048)
    p.add_argument('--steps', type=int, default=64)
    p.add_argument('--minibatch-envs', type=int, default=32)
    p.add_argument('--infer-chunk', type=int, default=1_024)
    p.add_argument('--obs-host', type=int, choices=(0, 1), default=0)
    p.add_argument('--rollout-split', type=int, default=1)
    p.add_argument('--compile', type=int, choices=(0, 1), default=0)
    p.add_argument('--eval-envs', type=int, default=32)
    p.add_argument('--eval-steps', type=int, default=1_500)
    p.add_argument('--search-seconds', type=float, default=180)
    p.add_argument('--search-target', type=int, default=1)
    p.add_argument('--search-envs', type=int, default=4_096)
    p.add_argument('--seed', type=int, default=1)
    a = p.parse_args()
    if a.benchmark_iters and (a.benchmark_iters < 5 or a.resume or a.envs < 512):
        p.error('benchmarking needs at least five iterations, 512 environments, and a fresh run')
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    gpu = torch.cuda.get_device_properties(0)
    assert 'RTX PRO 6000' in gpu.name, gpu.name
    free_disk = shutil.disk_usage(a.output).free
    # Two copies during atomic replacement, plus logs and the bounded search output.
    required_disk = max(1 << 30, 2 * (160 << 20) + a.envs * (2 << 20))
    if free_disk < required_disk:
        raise OSError(f'Available disk {free_disk:,} bytes is below run estimate {required_disk:,}')
    write_json(a.output / 'runtime.json', dict(
        gpu=gpu.name, capability=[gpu.major, gpu.minor], gpu_memory_bytes=gpu.total_memory,
        torch=torch.__version__, torch_cuda=torch.version.cuda, disk_free_bytes=free_disk))
    with (a.output / 'gpu.csv').open('w') as log:
        sampler = subprocess.Popen([
            'nvidia-smi', '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw',
            '--format=csv', '-l', '30',
        ], stdout=log)
        stop = Event()
        reporter = Thread(target=report_hourly, args=(a.output / 'ppo', stop))
        reporter.start()
        try:
            parity = equality(steps=96, per_game=4, games=[a.game])
            write_json(a.output / 'parity.json', parity)
            if not parity['identical']:
                raise RuntimeError(f'CPU/CUDA environment diverged: {parity}')
            if a.benchmark_iters:
                benchmark(a)
            else:
                train(a)
        finally:
            stop.set()
            reporter.join()
            sampler.terminate()
            sampler.wait()


if __name__ == '__main__':
    main()
