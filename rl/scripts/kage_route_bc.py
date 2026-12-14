"""Offline behaviour cloning of a verified Kage route into a training run's policy (all styles).

usage: kage_route_bc.py RUN_TRAINING_DIR ROUTE.npz [--lr 1e-4] [--minutes 12] [--target 0.3] [--batch 8]
Run on a GPU while the run is stopped (launch with the runtime env of rl/scripts/kage_local_start.py).
Writes the cloned weights into every ckpt_rank*_latest.pt (the originals are kept as *.before_bc).
"""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kage_obstacle_teacher import KageObstacleTeacher  # noqa: E402
from model import Policy  # noqa: E402  (runtime rl/ on PYTHONPATH)

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
p.add_argument('route')
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--minutes', type=float, default=12)
p.add_argument('--target', type=float, default=0.3)
p.add_argument('--batch', type=int, default=8)
p.add_argument('--skip-levels', default='', help='zero-based stages the policy already clears its own way: not imitated')
p.add_argument('--focus-levels', default='', help='zero-based stages, e.g. 1: half of each epoch repeats their windows')
a = p.parse_args()

dev = torch.device('cuda')
ckpts = sorted(a.run.glob('ckpt_rank*_latest.pt'))
first = torch.load(ckpts[0], map_location='cpu', mmap=True, weights_only=False)
cfg = first['cfg']
model = Policy(core=cfg['core'], moods=cfg['moods'], ram=bool(cfg['ram_io'])).to(dev)
model.load_state_dict(first['model'])
del first
teacher = KageObstacleTeacher.full_route(a.route, 32, windows_per_loss=1)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16)  # noqa: E731
n = len(teacher.targets)
t0, epoch = time.time(), 0
while True:
    epoch += 1
    skip = {int(x) for x in a.skip_levels.split(',')} if a.skip_levels else set()
    order = [w for w in range(n) if teacher.targets[w]['level'] not in skip]
    if a.focus_levels:
        focus = [w for w in order if teacher.targets[w]['level'] in {int(x) for x in a.focus_levels.split(',')}]
        order += focus * max(1, n // max(1, len(focus)))
    random.shuffle(order)
    by_stage = defaultdict(list)
    for i in range(0, len(order), a.batch):
        opt.zero_grad(set_to_none=True)
        total = 0.
        for w in order[i:i + a.batch]:
            # index = w + n * style picks window w with that style (see window_loss)
            loss = teacher.window_loss(model, dev, autocast, w + n * random.randrange(8))
            (loss / len(order[i:i + a.batch])).backward()
            by_stage[teacher.targets[w]['level']].append(float(loss))
            total += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
    mean = sum(sum(v) for v in by_stage.values()) / len(order)
    print(f'[bc] epoch {epoch} {time.time() - t0:.0f}s mean {mean:.3f} by stage ' +
          ' '.join(f'{s}:{sum(v) / len(v):.2f}' for s, v in sorted(by_stage.items())), flush=True)
    if mean < a.target or time.time() - t0 > a.minutes * 60:
        break

state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
for path in ckpts:
    s = torch.load(path, map_location='cpu', weights_only=False)
    path.rename(path.with_suffix('.pt.before_bc'))
    s['model'] = state
    torch.save(s, path)
    print('[bc] wrote', path, flush=True)
