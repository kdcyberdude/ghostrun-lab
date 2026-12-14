"""Offline eight-style PPO research using complete, pre-enrolled power-on cohorts."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

STYLES = ('fast', 'careful', 'equipped', 'explorer', 'collector', 'boss', 'attacker', 'low-attacker')
# Each seed starts with a balanced cohort. Censored attempts remain in the denominator.
COUNT = 512
LIMIT = 4800
TARGET = 0.90


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def train(a):
    import torch
    from train import Config, Trainer

    class StageOneTrainer(Trainer):
        def start(self):
            self.env.set_episode_limit(LIMIT)
            super().start()
            self.initial = self.div.mood.clone()
            self.result = torch.full_like(self.initial, -1)
            self.enrolled = self.initial.bincount(minlength=8).tolist()
            assert self.enrolled == [self.N // 8] * 8

        def collect_episodes(self, b):
            super().collect_episodes(b)
            end = b.b_info[..., 2]
            if (b.b_done & (end == 5)).any():
                raise RuntimeError('Emulator fault invalidates the trial')
            first = b.b_done.long().argmax(0)
            env = torch.arange(self.N, device=self.dev)
            completed = b.b_done.any(0) & (self.result < 0)
            if (completed & ((b.b_mood[first, env] != self.initial) | (b.b_slvl[first, env] != -1))).any():
                raise RuntimeError('Training attempt has an unexpected style or origin')
            clear = (end[first, env] == 6) & (b.b_info[first, env, 4] == 1)
            self.result[completed] = clear[completed].long()
            self.clears = self.initial[self.result == 1].bincount(minlength=8).tolist()
            self.failed = self.initial[self.result == 0].bincount(minlength=8).tolist()
            self.passed = all(c >= math.ceil(TARGET * n) for c, n in zip(self.clears, self.enrolled))
            progress = dict(seed=a.seed, updates=self.it+1, decisions=self.decisions, passed=self.passed,
                            enrolled=self.enrolled, clears=self.clears, failed=self.failed, styles=STYLES)
            write(a.output / 'live.json', progress)
            if self.it % 8 == 0 or self.passed:
                print('[cohort]', json.dumps(progress), flush=True)

        def stop_requested(self):
            impossible = any(n-f < math.ceil(TARGET*n) for n, f in zip(self.enrolled, self.failed))
            return super().stop_requested() or self.passed or impossible

    cfg = Config(run=str(a.output), games='kage', play_styles='kage-v2', device=a.device,
                 style_weights=str(a.weights) if not a.resume else '', init_from=str(a.resume or ''),
                 episode_level_end=0, level_starts=0, places=0, core=512, envs_per_game=a.envs,
                 steps=32, minibatch_envs=min(32, a.envs), infer_chunk=a.envs, rollout_split=1,
                 epochs=1, compile=0, obs_host=0, obs_pack6=0, lag=0,
                 sticky=0, idle_max=0, dropout=a.dropout, seed=a.seed, lr=a.lr, gamma=.999,
                 lam=.99, ret_beta=.98, ckpt_minutes=10, eval_every_minutes=0)
    if a.output.exists():
        raise FileExistsError(a.output)
    worker = StageOneTrainer(cfg)
    if tuple(worker.style_names) != STYLES:
        raise ValueError('Unexpected style roster')
    worker.train()


def campaign(a):
    import torch
    gpu = torch.cuda.get_device_properties(0)
    if 'RTX PRO 6000' not in gpu.name or (gpu.major, gpu.minor) != (12, 0):
        raise RuntimeError(f'Unexpected worker: {gpu.name}')
    print('[research] GPU', gpu.name, flush=True)
    archive = next(Path('/kaggle/input').rglob('stage1-runtime.tar.gz'), None)
    from tempfile import TemporaryDirectory
    import tarfile
    with TemporaryDirectory() as scratch:
        if archive:
            with tarfile.open(archive) as tar:
                tar.extractall(scratch, filter='data')
            root = Path(scratch)
        else:
            root = next(Path('/kaggle/input').rglob('stage1-runtime-id')).parent
        rom = next(Path('/kaggle/input').rglob('Kage (Japan).nes'))
        env = dict(os.environ, RL_ROM_DIR=str(rom.parent), RL_BOOT_DIR=str(root / 'boot'),
                   RL_CPU_LIB=str(root / 'librlenv_cpu.so'), RL_CUDA_LIB=str(root / 'librlenv_cuda_sm120.so'),
                   PYTHONPATH=str(root / 'rl'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        out = a.output
        out.mkdir(parents=True, exist_ok=True)
        recipes = [('preserve-opening', 1, 1e-6), ('gentler-updates', 1, 1e-7),
                   ('unmasked-controls', 0, 1e-6), ('faster-adaptation', 1, 1e-5)]
        for name, dropout, lr in recipes:
            previous = None
            for seed in (71, 179):
                run = out / f'{name}-{seed}'
                cmd = [sys.executable, __file__, '--train', '--weights', root / 'warm.pt',
                       '--output', run, '--seed', seed, '--dropout', dropout, '--lr', lr]
                if previous:
                    cmd += ['--resume', previous / 'ckpt_rank0_latest.pt']
                print('[recipe]', name, 'seed', seed, 'lr', lr, 'controller dropout', dropout, flush=True)
                subprocess.run(list(map(str, cmd)), env=env, check=True)
                result = json.loads((run / 'live.json').read_text())
                if not result['passed']:
                    print('[research] rejected', name, result, flush=True)
                    break
                previous = run
            else:
                write(out / 'selected.json', dict(recipe=name, lr=lr, dropout=dropout, threshold=TARGET,
                      seeds=[71, 179], checkpoint=str(previous.relative_to(out) / 'ckpt_rank0_latest.pt'),
                      results=[json.loads((out / f'{name}-{s}/live.json').read_text()) for s in (71,179)]))
                print('[research] reliability gate met', name, flush=True)
                return
        write(out / 'needs-next-recipe.json', dict(reason='All initial recipes fell below the per-style threshold'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/stage1'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--dropout', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--envs', type=int, default=COUNT)
    args = parser.parse_args()
    (train if args.train else campaign)(args)
