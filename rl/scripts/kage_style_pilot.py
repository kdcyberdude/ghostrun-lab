"""Small warm-started Kage pilot with one bounded search handoff if every style stalls."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread


RL = Path(__file__).resolve().parents[1]
PRO6000_LAYOUT = ('--minibatch-envs', 32, '--obs-slots', 2, '--infer-chunk', 1024)
PACKED_HOST = ('--obs-host', 1, '--obs-pack6', 1)
PPO_LAYOUTS = {
    'portable': (128, ('--minibatch-envs', 8, '--obs-host', 0, '--infer-chunk', 128)),
    'pro6000': (4096, (*PRO6000_LAYOUT, *PACKED_HOST, '--rollout-split', 6)),
    'pro6000-pinned-single': (4096, (*PRO6000_LAYOUT, *PACKED_HOST, '--rollout-split', 1)),
    'pro6000-vram-single': (4096, (*PRO6000_LAYOUT, '--rollout-split', 1, '--obs-host', 0, '--obs-pack6', 0)),
}


def run(script, *args):
    subprocess.run([sys.executable, '-u', str(RL / script), *map(str, args)], check=True)


def metrics(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or not all(math.isfinite(row[key]) for row in rows
                           for key in ('reward_mean', 'pg', 'v', 'kl', 'gnorm', 'sps')):
        raise RuntimeError('Missing or non-finite PPO metrics')
    return rows


def stalled(rows):
    """Each style finished a recent full attempt and no style improved its clear frontier recently."""
    names = rows[0]['play_styles']
    middle = len(rows) // 2
    if not middle:
        return False
    earlier, recent = rows[:middle], rows[middle:]
    return all(sum(row['play_styles'][name]['decisions'] for row in rows) >= 256
               and any(row['play_styles'][name]['power_on_ends']
                       or row['play_styles'][name]['entrance_ends'] for row in recent)
               and max(row['play_styles'][name]['full_start_clear_frontier'] for row in recent)
               <= max(row['play_styles'][name]['full_start_clear_frontier'] for row in earlier)
               for name in names)


def report(path, stop):
    printed = 0
    while not stop.wait(20):
        if not path.exists():
            continue
        try:
            last = json.loads(path.read_text().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            continue
        if last['decisions'] > printed:
            printed = last['decisions']
            fields = ('it', 'decisions', 'sps', 'rollout_s', 'learn_s', 'mem_gb', 'power_w',
                      'reward_mean', 'pg', 'v', 'kl', 'gnorm', 'play_styles', 'places')
            print('[pilot live]', json.dumps({k: last[k] for k in fields}), flush=True)


def train_args(a, seed_dir, saved_share=.5, checkpoint_minutes=2):
    place_k = 6 if a.profile.endswith('-single') else 1
    return [
        '--run', a.output / 'ppo', '--games', 'kage', '--play-styles', 'kage-v2', '--device', a.device,
        '--envs-per-game', a.envs, '--steps', 32, '--epochs', 1,
        '--core', a.core, '--compile', 0, '--gamma', .999, '--lam', .99, '--ret-beta', .98,
        '--lr', 0.00005, '--sticky', 0, '--dropout', 0, '--idle-max', 0, '--seed', a.seed,
        '--places', 256, '--place-k', place_k, '--place-share', 1, '--place-per-level', 16,
        '--level-starts', saved_share, '--entrances', seed_dir / 'entrances.npy',
        '--place-seeds', seed_dir / 'places.npz', '--attempt-limit', 2048,
        '--style-weights', a.weights, '--eval-every-minutes', 0, '--ckpt-minutes', checkpoint_minutes,
        *PPO_LAYOUTS[a.profile][1],
    ]


def search_seeds(a):
    search = a.output / 'search'
    run('ramexplore.py', '--game', 'kage', '--device', a.device, '--out', search,
        '--resume', a.route, '--seed', a.seed + 1, '--seconds', a.search_seconds,
        '--envs', a.envs, '--archive', 512, '--target', 15, '--explore-steps', 32,
        '--rewind-on-dead-end', '--diagnostic-replay')
    candidate = search / 'diagnostic.npz'
    out = a.output / 'search-seeds'
    run('scripts/split_route.py', 'kage', candidate if candidate.exists() else search / 'route.npz',
        out, '--spacing', 128, '--replay-states', '--kage-places')
    if not (out / 'places.npz').exists():
        raise ValueError('Search produced no replay-verified places')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'seeds', 'route', 'weights'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--profile', choices=PPO_LAYOUTS, default='portable')
    p.add_argument('--envs', type=int, help='override the profile environment count')
    p.add_argument('--core', type=int, default=512)
    p.add_argument('--seed', type=int, default=71)
    p.add_argument('--seconds', type=float, default=600)
    p.add_argument('--first-seconds', type=float, default=120)
    p.add_argument('--search-seconds', type=float, default=45)
    p.add_argument('--eval-steps', type=int, default=900)
    a = p.parse_args()
    if a.envs is None:
        a.envs = PPO_LAYOUTS[a.profile][0]
    if not 0 < a.first_seconds < a.seconds or a.search_seconds < 0:
        p.error('expected 0 < first-seconds < seconds, and nonnegative search-seconds')
    if a.envs < 8 or (a.profile.startswith('pro6000') and a.device != 'cuda'):
        p.error('expected at least eight environments and CUDA for the RTX PRO 6000 profiles')
    a.output.mkdir(parents=True, exist_ok=True)
    log = a.output / 'ppo' / 'metrics.jsonl'
    if log.exists():
        raise FileExistsError(log)
    stop = Event()
    reporter = Thread(target=report, args=(log, stop), daemon=True)
    reporter.start()
    try:
        print(f'[pilot] warm-start training with shared verified starts, profile={a.profile}, '
              f'envs={a.envs}, rollout_decisions={a.envs * 32}, options={PPO_LAYOUTS[a.profile][1]}', flush=True)
        run('train.py', *train_args(a, a.seeds), '--time-limit', a.first_seconds)
        first = metrics(log)
        search_result = 'disabled' if not a.search_seconds else 'threshold not met'
        seed_dir = a.seeds
        if a.search_seconds and stalled(first):
            print('[pilot] every style stalled at full starts; searching from the existing replay frontier', flush=True)
            try:
                seed_dir = search_seeds(a)
                search_result = 'verified for import'
            except (subprocess.CalledProcessError, ValueError) as e:
                search_result = f'rejected: {e}'
                print(f'[pilot] {search_result}', flush=True)
        print(f'[pilot] search: {search_result}; continuing shared training', flush=True)
        run('train.py', *train_args(a, seed_dir), '--time-limit', a.seconds - a.first_seconds)
    finally:
        stop.set()
        reporter.join()
    final = metrics(log)
    if final[-1]['decisions'] <= first[-1]['decisions']:
        raise RuntimeError('Second training window did not advance')
    ckpt = a.output / 'ppo' / 'ckpt_rank0_latest.pt'
    result = dict(first=first[-1]['decisions'], final=final[-1]['decisions'], search=search_result,
                  latest_styles=final[-1]['play_styles'])
    (a.output / 'pilot.json').write_text(json.dumps(result, indent=2) + '\n')
    print('[pilot summary]', json.dumps(result), flush=True)
    if a.eval_steps:
        for study, snapshot in (('before', a.weights), ('after', ckpt)):
            run('evaluate.py', snapshot, a.output / study, '--games', 'kage', '--device', a.device,
                '--threads', 4, '--steps', a.eval_steps, '--seed', a.seed + 10_000, '--no-video')


if __name__ == '__main__':
    main()
