"""Split a whole-game route (rl/explore.py --whole-game, any game) into the per-level routes the trainer's backward
curriculum reads (train.py --routes DIR --entrances DIR/entrances.npy, rl/routes.py).

Level 0's entrance is the route's power-on state; level L's entrance is the first route state at level L (just
after the level event). The route states after an entrance, at least --spacing decisions apart, become that level's
route L<L>.npz. Only levels the route starts are written; the route's last level has no clear, but its states still
give the policy starts deep in the level.

usage: python rl/scripts/split_route.py GAME runs/routes/GAME-game/route.npz OUTDIR [--spacing 24]
Use --replay-states to sample an exact route's controller replay at regular intervals, including the action tail
after its last archive state.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402
from play_styles import KAGE_BOSSES, kage_place_keys  # noqa: E402


def sample_replay(env, archive, meta, spacing, place_keys=None):
    if not meta.get('exact_restore') or (meta.get('search') == 'ramexplore' and not meta.get('stop_on_death')):
        raise ValueError('--replay-states requires an exact route that ends attempts at death')
    boot = {k: archive[f'boot_{k}'] for k in slotlib.FIELDS}
    slotlib.write(env, 0, [0], boot)
    weights = np.zeros(env.level_cap)
    weights[0] = 1.0
    env.set_level_plan(0, 1.0, weights)
    env.set_restore_exact()
    if place_keys is not None:
        env.bind_ram(range(2048))
        bosses = torch.tensor(KAGE_BOSSES)
    if meta.get('episode_limit'):
        env.set_episode_limit(meta['episode_limit'])
    if meta.get('search') == 'ramexplore':
        env.set_attempts(1 << 30)
        env.set_attempt_through(True)
    env.start()
    entrances, states = {0: (0, boot)}, {0: []}
    last = {0: 0}
    source = torch.zeros(1, dtype=torch.int32)
    scratch = torch.tensor([env.level_slots], dtype=torch.int32)
    buttons = archive['buttons']
    for step, action in enumerate(buttons, 1):
        env.actions[0] = int(action)
        env.step()
        if env.done[0]:
            if step != len(buttons):
                raise ValueError(f'Route terminated before the last recorded action at decision {step}')
            break
        level = int(env.level_now[0])
        final_place = place_keys is not None and step == len(buttons)
        if not 0 <= level < env.level_slots or (not final_place and step - last.get(level, -spacing) < spacing):
            continue
        env.place_save(0, source, scratch)
        snapshot = slotlib.read(env, 0, [env.level_slots])
        if level not in entrances:
            entrances[level], states[level] = (step, snapshot), []
        else:
            states[level].append((step, snapshot))
            if place_keys is not None:
                key = int(kage_place_keys(env.ram, bosses)[0])
                if key >= 0:
                    place_keys[level, step] = key
        last[level] = step
    if max(entrances) < meta['level']:
        raise ValueError(f'Replay reached level {max(entrances)} and search reached {meta["level"]}')
    return entrances, states


ap = argparse.ArgumentParser()
ap.add_argument('game')
ap.add_argument('route')
ap.add_argument('out')
ap.add_argument('--spacing', type=int, default=24)
ap.add_argument('--replay-states', action='store_true', help='sample saved states at regular intervals on an exact replay')
ap.add_argument('--kage-places', action='store_true', help='export coordinate-keyed Kage snapshots for the shared archive')
a = ap.parse_args()
if a.spacing < 1:
    ap.error('--spacing must be at least one decision')
if a.kage_places and (a.game != 'kage' or not a.replay_states):
    ap.error('--kage-places needs kage --replay-states')
r = np.load(a.route)
meta = json.loads(str(r['meta']))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
env = RlEnv({a.game: 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=65 if a.replay_states else 64, level_slots=64, pictures=False)
lay = env.level_layout(0)
assert all(meta['layout'][k] == lay[k] for k in ('stride', 'key_cap', 'st')), 'route saved with another env build'
if a.replay_states:
    place_keys = {} if a.kage_places else None
    entrances, states = sample_replay(env, r, meta, a.spacing, place_keys)
    for lv, (step, snapshot) in sorted(entrances.items()):
        slotlib.write(env, 0, [lv], snapshot)
        samples = states[lv]
        rec = {k: np.concatenate([s[k] for _, s in samples]) if samples else snapshot[k][:0]
               for k in slotlib.FIELDS}
        np.savez_compressed(out / f'L{lv}.npz', steps=np.array([t - step for t, _ in samples], np.int64), **rec,
                            meta=json.dumps(dict(game=a.game, layout=lay, from_route=a.route, entrance_step=step,
                                                 exact_restore=True)))
        print(f'level {lv}: entrance at decision {step}, {len(samples)} route states')
    np.save(out / 'entrances.npy', slotlib.tail(env, 0, env.level_slots))
    if a.kage_places:
        # At most two different deep snapshots per stage. Learner-generated places get the other slots.
        places = []
        for lv, samples in sorted(states.items()):
            unique = {}
            for step, snap in reversed(samples):
                key = place_keys.get((lv, step))
                if key is not None and key not in unique:
                    unique[key] = snap
                if len(unique) == 2:
                    break
            places.extend((lv, key, snap) for key, snap in unique.items())
        if places:
            np.savez_compressed(out / 'places.npz', region_keys=np.array([key for _, key, _ in places], np.int64),
                                levels=np.array([lv for lv, _, _ in places], np.int64),
                                **{k: np.concatenate([snap[k] for _, _, snap in places]) for k in slotlib.FIELDS})
    sys.exit(0)

levels, steps = r['levels'], r['steps']
entr = {0: (-1, 0)}                                  # level -> (route index of its entrance, -1 = power-on), step
for i, lv in enumerate(levels.tolist()):
    if lv not in entr:
        entr[lv] = (i, int(steps[i]))
slotlib.write(env, 0, [0], {k: r[f'boot_{k}'] for k in slotlib.FIELDS})
for lv, (i, _) in entr.items():
    if i >= 0:
        slotlib.write(env, 0, [lv], {k: r[f'state_{k}'][i:i + 1] for k in slotlib.FIELDS})
np.save(out / 'entrances.npy', slotlib.tail(env, 0, env.level_slots))
for lv, (i0, s0) in sorted(entr.items()):
    idx, last = [], s0
    for i in np.flatnonzero(levels == lv):
        if i == i0 or steps[i] - last < a.spacing:
            continue
        idx.append(i)
        last = int(steps[i])
    rec = {k: r[f'state_{k}'][idx] for k in slotlib.FIELDS}
    np.savez_compressed(out / f'L{lv}.npz', steps=steps[idx] - s0, **rec,
                        meta=json.dumps(dict(game=a.game, layout=lay, from_route=a.route, entrance_step=s0)))
    print(f'level {lv}: entrance at decision {s0}, {len(idx)} route states')
