"""Resume Kage PPO as one training process for the rest of the Kaggle session."""

import argparse
import json
from pathlib import Path
import shutil
from subprocess import CalledProcessError
from threading import Event, Thread
import time

from kage_style_pilot import PPO_LAYOUTS, metrics, report, run, search_seeds, train_args


# Kaggle gives GPU notebooks up to 12 hours. Leave time to save and publish the final checkpoint.
TRAINING_BUDGET = 11 * 3600 + 45 * 60


def progress(styles):
    return max((trial['end'] == 'won', max(trial['level'], len(trial['clear_snapshots'])))
               for style in styles.values() for trials in style.values() for trial in trials)


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'seeds', 'route', 'weights', 'resume'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--resume-decisions', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--profile', choices=PPO_LAYOUTS, default='pro6000')
    parser.add_argument('--envs', type=int)
    parser.add_argument('--core', type=int, default=512)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--seconds', type=float, default=TRAINING_BUDGET)
    parser.add_argument('--search-seconds', type=float, default=90)
    a = parser.parse_args()
    if a.seconds <= 0:
        parser.error('training time must be positive')
    a.envs = a.envs or PPO_LAYOUTS[a.profile][0]
    history = json.loads(a.history.read_text()) if a.history else []
    recent = history[-2:]
    stalled = len(recent) == 2 and progress(recent[1]['styles']) <= progress(recent[0]['styles'])

    ppo = a.output / 'ppo'
    ppo.mkdir(parents=True)
    shutil.copyfile(a.resume, ppo / 'ckpt_rank0_latest.pt')
    seed_dir = a.seeds
    if stalled and a.search_seconds:
        search = argparse.Namespace(**vars(a))
        search.output = a.output / 'search'
        search.seed += len(history)
        try:
            seed_dir = search_seeds(search)
            print('[campaign] adding replay-verified search seeds', flush=True)
        except (ValueError, OSError, CalledProcessError) as e:
            print(f'[campaign] search failed: {e}', flush=True)

    budget = a.seconds - (time.monotonic() - started) if a.seconds == TRAINING_BUDGET else a.seconds
    print(f'[campaign] continuous training from {a.resume_decisions} decisions, '
          f'{a.envs} environments, up to {budget:.0f} seconds', flush=True)
    log = ppo / 'metrics.jsonl'
    stop = Event()
    reporter = Thread(target=report, args=(log, stop), daemon=True)
    reporter.start()
    try:
        run('train.py', *train_args(a, seed_dir, .25, checkpoint_minutes=10),
            '--time-limit', budget)
    finally:
        stop.set()
        reporter.join()
    last = metrics(log)[-1]
    if last['decisions'] <= a.resume_decisions:
        raise RuntimeError('Training did not advance')
    print(f'[campaign] final checkpoint at {last["decisions"]} decisions', flush=True)


if __name__ == '__main__':
    main()
