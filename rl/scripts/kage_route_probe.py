"""Where does the policy lose a verified route? Start it from route states k decisions before a stage clear.

usage: kage_route_probe.py MODEL.pt ROUTE.npz STAGE [--before 30,100,200,400] [--n 16] [--limit 900]
MODEL.pt: a training checkpoint or an eval model.pt. CPU only (inference). Prints, per start point,
how many of n sampled plays (styles rotate) clear the stage, die, or run out of time, and how far they got.
"""
import argparse
import json

import numpy as np
import torch

from actions import pack
from model import Policy
from rlenv import RlEnv
import slots

p = argparse.ArgumentParser()
p.add_argument('model')
p.add_argument('route')
p.add_argument('stage', type=int)
p.add_argument('--before', default='30,100,200,400')
p.add_argument('--n', type=int, default=16)
p.add_argument('--limit', type=int, default=900)
p.add_argument('--hp', type=int, default=0, help='set health (0x6F0) of the start state, e.g. 16 as in training')
a = p.parse_args()

saved = torch.load(a.model, map_location='cpu', weights_only=False, mmap=True)
cfg = saved['cfg']
model = Policy(core=cfg['core'], moods=cfg['moods'], ram=bool(cfg['ram_io']))
model.load_state_dict(saved['model'])
model.eval()
del saved
route = np.load(a.route, allow_pickle=False)
levels, steps = route['levels'], route['steps']
clear_step = int(steps[levels == a.stage + 1].min()) if (levels == a.stage + 1).any() else int(steps.max())
gen = torch.Generator().manual_seed(1)
for k in map(int, a.before.split(',')):
    mine = np.flatnonzero((levels == a.stage) & (steps <= clear_step - k))
    if not len(mine):
        print(json.dumps(dict(before=k, note='no route state that early in this stage')))
        continue
    j = int(mine[-1])
    env = RlEnv({'kage': a.n}, device='cpu', seed=7, sticky=False, idle_max=0, dropout=False, level_cap=64)
    env.set_restore_exact()
    rec = {f: route[f'state_{f}'][j:j + 1].copy() for f in slots.FIELDS}
    if a.hp:
        rec['mem'][0, 144 + 0x6F0] = a.hp
    slots.write(env, 0, [0], rec)
    env.set_level_plan(0, 1.0, np.eye(1, 64)[0])
    env.bind_ram(range(2048))
    env.start()
    h = torch.zeros(a.n, model.core)
    prev = [torch.zeros(a.n, dtype=torch.long) for _ in range(5)]
    mood = torch.arange(a.n) % max(1, cfg['moods'])
    outcome = ['time'] * a.n
    lasted = np.full(a.n, a.limit)
    open_ = np.ones(a.n, bool)
    camx = np.zeros(a.n)
    camy = np.full(a.n, 1e9)
    for t in range(a.limit):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            z = model.encode(env.obs, env.emph, env.timeline, prev, mood if cfg['moods'] else None)
        with torch.no_grad():
            h = model.gru(z.float(), h)
            parts, _ = model.act(h, env.masks, greedy=False, generator=gen)
        env.actions.copy_(pack(parts))
        env.step()
        prev = parts
        ram = env.ram.numpy()
        for i in np.flatnonzero(open_):
            camx[i] = max(camx[i], int(ram[i, 0x22]) + 256 * int(ram[i, 0x23]))
            camy[i] = min(camy[i], int(ram[i, 0x24]) + 256 * int(ram[i, 0x25]))
            if int(ram[i, 0x40]) > a.stage or (bool(env.done[i]) and int(env.info[i, 2]) in (2, 6)):
                outcome[i], lasted[i], open_[i] = 'clear', t + 1, False
            elif (int(env.events[i]) & 4) or bool(env.done[i]):
                outcome[i], lasted[i], open_[i] = 'death' if int(env.events[i]) & 4 else f'end{int(env.info[i, 2])}', t + 1, False
        if not open_.any():
            break
    counts = {o: outcome.count(o) for o in sorted(set(outcome))}
    print(json.dumps(dict(stage=a.stage, before=k, route_step=int(steps[j]), clear_step=clear_step, outcomes=counts,
                          median_decisions=int(np.median(lasted)), max_camera_x=int(camx.max()),
                          median_camera_x=int(np.median(camx)), camera_y_reached=sorted((camy // 16).astype(int).tolist()))),
          flush=True)
