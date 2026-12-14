"""Compare eight-style rollout implementations from one exact Kage checkpoint."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

import torch


def entropy_outcomes(rows):
    totals = dict.fromkeys(('power_on_decisions', 'power_on_progress_decisions', 'power_on_ends',
                            'power_on_clears', 'power_on_stalls', 'clears', 'wins'), 0)
    for row in rows:
        if len(row['play_styles']) != 8:
            raise RuntimeError('Missing style telemetry for entropy comparison')
        for starts in (row['games'], row['level_starts']):
            if any(game['ends'].get('fault', 0) for game in starts.values()):
                raise RuntimeError('Emulator fault during the training comparison')
        for style in row['play_styles'].values():
            for key in totals:
                totals[key] += style[key]
    return totals


def ram_parity(rl, original, optimized):
    sys.path.insert(0, str(rl))
    from actions import random_legal
    from rlenv import RlEnv

    def make(lib):
        env = RlEnv({'kage': 8}, device='cuda', seed=71, sticky=True, idle_max=12, dropout=True, lib_path=lib)
        env.set_episode_limit(8)
        return env

    full = list(range(2048))
    for addresses in (full, [0x40, 0x7F8, 0, 0x40, 0x620]):
        a, b = make(original), make(optimized)
        for env in (a, b):
            env.bind_ram(addresses)
            env.start()
        gen = torch.Generator(device='cuda').manual_seed(11)
        ended = 0
        for t in range(18):
            for field in ('ram', 'obs', 'emph', 'parts', 'done', 'events', 'masks', 'timeline', 'pads', 'info'):
                if not torch.equal(getattr(a, field), getattr(b, field)):
                    raise RuntimeError(f'{field} differs at decision {t}, RAM width {len(addresses)}')
            ended += int(a.done.sum())
            moves = random_legal(a.masks, gen)
            for env in (a, b):
                env.actions.copy_(moves)
                for start, count in ((0, 3), (3, 5)):
                    env.step_range(0, start, count, env.obs, env.emph)
        if not ended:
            raise RuntimeError('RAM parity test did not exercise an episode reset')
    print('[benchmark] exact RAM and environment output parity including 2,048-byte and sparse RAM, slices and resets',
          flush=True)


def profile_training():
    """Measure single-stream activity without synchronizing inside a decision."""
    rl = Path(sys.argv[2])
    sys.path.insert(0, str(rl))
    from train import Trainer, parse

    sys.argv = [str(rl / 'train.py'), *sys.argv[3:]]
    trainer = Trainer(parse())
    events = {name: [] for name in ('emulator', 'encoder', 'rollout_stream')}

    def timed(name, function):
        def wrapped(*args, **kwargs):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = function(*args, **kwargs)
            end.record()
            events[name].append((start, end))
            return result
        return wrapped

    # The rollout uses a single game stream. These callbacks run within that stream.
    trainer.env.step_range = timed('emulator', trainer.env.step_range)
    trainer.encode_chunks = timed('encoder', trainer.encode_chunks)
    # The outer event is on the caller stream and includes the trainer's explicit wait for the game stream.
    trainer.rollout_per_game = timed('rollout_stream', trainer.rollout_per_game)
    log = trainer.log

    def profile_log(row):
        row['cuda_phase_s'] = {
            name: sum(start.elapsed_time(end) for start, end in samples) / 1000
            for name, samples in events.items()
        }
        for samples in events.values():
            samples.clear()
        print('[profile]', json.dumps({k: row[k] for k in
                                      ('it', 'sps', 'rollout_s', 'learn_s', 'cuda_phase_s', 'mem_gb', 'power_w')}),
              flush=True)
        log(row)

    trainer.log = profile_log
    trainer.train()


def profile_native(rl, library, output):
    """Measure the native step with and without rendering at fixed game actions."""
    sys.path.insert(0, str(rl))
    from actions import random_legal
    from rlenv import RlEnv

    results = {}
    for count in (4096, 8192, 16384):
        case = {}
        reference = None
        for pictures in (True, False):
            env = RlEnv({'kage': count}, device='cuda', seed=71, sticky=False, idle_max=0,
                        dropout=False, lib_path=library, pictures=pictures)
            env.bind_ram(range(2048))
            env.start()
            gen = torch.Generator(device='cuda').manual_seed(71)
            events = []
            for i in range(13):
                env.actions.copy_(random_legal(env.masks, gen))
                if i >= 3:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    env.step()
                    end.record()
                    events.append((start, end))
                else:
                    env.step()
            torch.cuda.synchronize()
            step_ms = median(start.elapsed_time(end) for start, end in events)
            case['render' if pictures else 'no_render'] = dict(step_ms=step_ms, decisions_per_s=1000 * count / step_ms)
            outputs = tuple(getattr(env, field).cpu() for field in ('ram', 'parts', 'pads', 'done', 'masks'))
            if pictures:
                reference = outputs
            elif not all(torch.equal(a, b) for a, b in zip(reference, outputs)):
                raise RuntimeError(f'Rendering changed the nondisplay outputs at {count} environments')
            del env
            torch.cuda.empty_cache()
        results[count] = case
        print('[native profile]', count, json.dumps(case), flush=True)
    (output / 'native_profile.json').write_text(json.dumps(results, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'candidate', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--profile-inference', action='store_true')
    parser.add_argument('--profile-native', action='store_true')
    parser.add_argument('--profile-scale', action='store_true')
    parser.add_argument('--profile-ceiling', action='store_true')
    parser.add_argument('--verify-progress-reward', action='store_true')
    parser.add_argument('--compare-entropy', action='store_true',
                        help='compare PPO entropy bonuses from identical weights and fresh starts')
    a = parser.parse_args()
    source, resume = a.root / 'rl', a.root / 'resume.pt'
    original = Path(os.environ['RL_CUDA_LIB'])
    optimized = a.candidate / original.name
    if a.profile_native:
        a.output.mkdir(parents=True, exist_ok=True)
        profile_native(source, optimized, a.output)
        return
    checkpoint = torch.load(resume, map_location='cpu', weights_only=False, mmap=True)
    cfg, initial = checkpoint['cfg'], checkpoint['it']
    initial_decisions = checkpoint['decisions']
    del checkpoint
    if cfg['play_styles'] != 'kage-v2' or cfg['envs_per_game'] != 4096 or cfg['steps'] != 32:
        raise ValueError('The benchmark requires the production eight-style checkpoint and rollout shape')
    corrected_reward = a.verify_progress_reward or a.compare_entropy
    if not corrected_reward:
        ram_parity(source, original, optimized)
    # The stage-entrance slots are shared within a game. Use a single stream for the candidate
    # until simultaneous level arrivals from multiple streams have a dedicated correctness gate.
    cases = (('baseline', original, False, 1, 6, cfg['infer_chunk']),
             ('optimized_pinned', optimized, True, 1, 1, cfg['infer_chunk']),
             ('optimized_vram', optimized, True, 0, 1, cfg['infer_chunk']))
    if a.profile_inference:
        cases = tuple((f'chunk_{chunk}', optimized, True, 0, 1, chunk) for chunk in (1024, 2048, 4096))
    if a.profile_scale:
        cases = tuple((str(count), optimized, True, 0, 1, cfg['infer_chunk'])
                      for count in (4096, 8192, 16384))
    ceiling = {
        'control': (16384, 8, 128, 0),
        'larger_minibatch': (16384, 8, 256, 0),
        'overlap': (16384, 8, 128, 1),
        'wider': (32768, 4, 512, 0),
        'wider_overlap': (32768, 4, 512, 1),
    }
    if a.profile_ceiling:
        cases = tuple((name, optimized, True, 0, 1, cfg['infer_chunk']) for name in ceiling)
    if a.verify_progress_reward:
        cases = (('progress-reward', original, False, 0, 1, cfg['infer_chunk']),)
    if a.compare_entropy:
        cases = [(name, original, False, 0, 1, 256) for name in ('control', 'double_entropy')]
    fresh = a.profile_scale or a.profile_ceiling or a.compare_entropy
    updates = 6 if a.profile_ceiling or a.verify_progress_reward else 3
    if a.compare_entropy:
        updates = 72  # 2,304 decisions per environment spans a full opening attempt
    a.output.mkdir(parents=True, exist_ok=True)
    baseline = a.candidate / 'baseline.json'
    report = {'baseline': json.loads(baseline.read_text())} if (
        baseline.is_file() and not a.profile_inference and not fresh and not a.verify_progress_reward) else {}
    for name, library, patches, host, split, chunk in cases:
        if name in report:
            continue
        print(f'[benchmark] starting {name}', flush=True)
        with tempfile.TemporaryDirectory(prefix=f'{name}-') as tmp:
            work = Path(tmp)
            rl = work / 'rl'
            shutil.copytree(source, rl, ignore=shutil.ignore_patterns('__pycache__'))
            if patches:
                for file in ('play_styles.py', 'coverage.py'):
                    shutil.copyfile(a.candidate / file, rl / file)
            if corrected_reward:
                for file in ('train.py', 'play_styles.py', 'progress_reward.py'):
                    shutil.copyfile(a.candidate / file, rl / file)
            run_dir = work / 'ppo'
            run_dir.mkdir()
            counts, steps, minibatch = cfg['envs_per_game'], cfg['steps'], cfg['minibatch_envs']
            lag = 0
            if a.compare_entropy:
                counts = 256
            elif a.profile_ceiling:
                counts, steps, minibatch, lag = ceiling[name]
            elif a.profile_scale:
                counts = int(name)
                steps = cfg['envs_per_game'] * cfg['steps'] // counts
                minibatch = cfg['minibatch_envs'] * cfg['steps'] // steps
            else:
                (run_dir / 'ckpt_rank0_latest.pt').symlink_to(resume)
            env = dict(os.environ, RL_CUDA_LIB=str(library))
            entry = [Path(__file__), '--trace-worker', rl] if a.profile_inference else [rl / 'train.py']
            args = [sys.executable, '-u', *entry, '--run', run_dir,
                    '--device', 'cuda', '--obs-host', host, '--obs-pack6', host,
                    '--infer-chunk', chunk,
                    '--envs-per-game', counts, '--steps', steps, '--minibatch-envs', minibatch,
                    '--rollout-split', split, '--lag', lag, '--eval-every-minutes', 0, '--ckpt-minutes', 999,
                    '--entrances', a.root / 'seeds' / 'entrances.npy',
                    '--place-seeds', a.root / 'seeds' / 'places.npz',
                    '--total-iters', initial + updates]
            if fresh:
                args += ['--init-from', resume]
            keys = ('games', 'play_styles', 'seed', 'epochs', 'core', 'compile',
                    'gamma', 'lam', 'ret_beta', 'lr', 'sticky', 'dropout', 'idle_max', 'places',
                    'place_share', 'place_per_level', 'level_starts', 'attempt_limit',
                    'obs_slots')
            for key in keys:
                args += ['--' + key.replace('_', '-'), cfg[key]]
            if a.compare_entropy:
                coefficient = cfg['ent_coef'] * (2 if name == 'double_entropy' else 1)
                args += ['--ent-coef', coefficient]
            place_k = cfg['place_k'] * cfg['rollout_split'] * cfg['steps'] // (split * steps)
            args += ['--place-k', place_k]
            clock = time.monotonic()
            p = subprocess.run(list(map(str, args)), env=env, check=False)
            wall = time.monotonic() - clock
            case = dict(returncode=p.returncode, wall_seconds=wall, place_k=place_k,
                        environments=counts, steps=steps, minibatch_envs=minibatch, lag=lag)
            if p.returncode == 0:
                rows = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
                decisions = updates * counts * steps
                if len(rows) != updates or rows[-1]['decisions'] != initial_decisions + decisions:
                    raise RuntimeError(f'Benchmark did not advance {updates} complete updates')
                if not all(math.isfinite(row[k]) for row in rows for k in ('sps', 'gnorm', 'reward_mean', 'kl')):
                    raise RuntimeError(f'{name} produced nonfinite training metrics')
                # Lagged runs drain the last rollout before saving the checkpoint.
                timed = rows[2:-1] if a.profile_ceiling else rows[1:]
                if lag and not all(row['overlap'] for row in timed):
                    raise RuntimeError(f'{name} did not overlap the steady updates')
                case.update({k: median(row[k] for row in timed)
                             for k in ('sps', 'rollout_s', 'learn_s', 'power_w') if rows[-1][k] is not None})
                case.update(peak_torch_gb=max(row['mem_gb'] for row in rows), end_to_end_sps=decisions / wall)
                if a.profile_inference:
                    case['cuda_phase_s'] = {k: median(row['cuda_phase_s'][k] for row in rows[1:])
                                            for k in rows[-1]['cuda_phase_s']}
                if a.verify_progress_reward:
                    assert all(len(row['play_styles']) == 8 for row in rows)
                    assert sum(s['progress_decisions'] for row in rows for s in row['play_styles'].values()) > 0
                    shutil.copyfile(run_dir / 'metrics.jsonl', a.output / 'metrics.jsonl')
                if a.compare_entropy:
                    case.update(entropy_outcomes(rows))
                    case['ent_coef'] = coefficient
                    shutil.copyfile(run_dir / 'metrics.jsonl', a.output / f'{name}.jsonl')
            report[name] = case
            (a.output / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
            print('[benchmark]', name, json.dumps(case), flush=True)
            if a.compare_entropy:
                p.check_returncode()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--trace-worker']:
        profile_training()
    else:
        main()
