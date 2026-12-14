"""Style-conditioned imitation at the first two Stage 2 crate stacks.

The immutable pilot frontier.npz provides buttons[663:1234]. The entrance-only
CPU preflight has the same entrance archive but no frontier file, so keep this
lossless run-length encoding of that slice with the notebook.
"""

# (packed action id, decisions); little-endian int16 SHA-256 of the 571 buttons:
# 7a684c16f4ff2842b4326c08ee6e833e532e360e69d902127f9f64ae560521ed
_STAGE_TWO_MOVES = (
    (47, 40), (29, 10), (47, 44), (38, 2), (12, 13), (21, 41), (48, 5),
    (17, 1), (13, 17), (12, 14), (39, 11), (48, 9), (53, 2), (12, 4),
    (17, 4), (37, 29), (46, 2), (37, 2), (40, 26), (44, 15), (17, 1),
    (16, 9), (19, 2), (61, 14), (62, 11), (8, 10), (7, 3), (8, 6),
    (34, 13), (30, 6), (39, 4), (40, 2), (44, 5), (70, 2), (41, 6),
    (37, 3), (46, 2), (37, 15), (44, 2), (17, 3), (8, 3), (3, 3),
    (21, 12), (75, 40), (12, 12), (65, 18), (74, 11), (2, 48),
    (1, 4), (0, 2), (27, 8),
)


class KageObstacleTeacher:
    """Use the ordinary PPO teacher loss hook with the policy's real style input."""

    def __init__(self, seeds, steps):
        from pathlib import Path
        import numpy as np
        import torch
        from rlenv import RlEnv
        import slots

        seed_dir = Path(seeds)
        buttons = np.repeat(*np.asarray(_STAGE_TWO_MOVES, dtype=np.int16).T)
        frontier = seed_dir.parent / 'frontier.npz'
        if frontier.is_file():
            with np.load(frontier, allow_pickle=False) as archive:
                recorded = archive['buttons'][663:1234]
                if not np.array_equal(buttons, recorded):
                    raise ValueError('Mounted frontier disagrees with the verified Stage 2 actions')
                buttons = recorded

        env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False,
                    level_cap=64, guide_discount=.999)
        slots.load_entrances(env, 0, seed_dir / 'entrances.npy')
        env.bind_ram([0x22, 0x23, 0x24, 0x25])
        env.set_attempts(2048)
        env.set_restore_exact()
        env.set_level_plan(0, 1., np.eye(64)[1])
        env.start()

        # Context warms the recurrent state. Only relative decisions 51..150
        # (approach, first crate pile and guarded gap) contribute to the loss.
        first, last = 51, 150
        begin = max(1, first - steps)
        frames = []
        for step, action in enumerate(buttons, 1):
            if begin <= step <= last:
                frames.append((env.obs[0].clone(), env.emph[0].clone(), env.timeline[0].clone(),
                               env.masks[0].clone()))
            env.actions.fill_(int(action))
            env.step()
            if (bool(env.done[0]) != (step == len(buttons))) or (int(env.events[0]) & 4):
                raise ValueError(f'Stage 2 demonstration diverged at decision {step}')
            if step in (112, 129):
                lo_x, hi_x, lo_y, hi_y = env.ram[0].tolist()
                tile = ((lo_x + 256 * hi_x) // 512, (lo_y + 256 * hi_y) // 512)
                if tile != ((93, 16) if step == 112 else (94, 16)):
                    raise ValueError(f'Stage 2 demonstration missed the crate gap at decision {step}')
        if (int(env.start_level[0]), int(env.info[0, 2]), int(env.info[0, 4])) != (1, 6, 2):
            raise ValueError('Stage 2 entrance replay failed to clear into Stage 3')

        self.set_windows(frames, buttons, begin, first, last, steps, 1, len(buttons))

    def set_windows(self, frames, buttons, begin, first, last, steps, stage, clear_step):
        import numpy as np
        import torch
        from actions import PARTS, unpack
        self.frames = tuple(torch.stack(values) for values in zip(*frames))
        self.actions = torch.from_numpy(buttons[begin - 1:last].copy())
        previous = np.concatenate(([0], buttons[:-1]))
        self.previous = torch.as_tensor(previous[begin - 1:last].copy())
        masks = self.frames[3]
        for (a, b), part in zip(PARTS, unpack(self.actions)):
            if not masks[:, a:b].gather(1, part[:, None]).all():
                raise ValueError('Teacher action was unavailable during its recorded decision')
        self.targets = []
        self.ranges = []
        for start in range(first, last + 1, steps):
            end = min(start + steps - 1, last)
            self.targets.append(dict(level=stage, first_step=start, last_step=end, clear_step=clear_step))
            self.ranges.append((max(begin, start - steps) - begin, start - begin, end - begin + 1))

    @classmethod
    def full_route(cls, path, steps, windows_per_loss=16):
        """Supervise every decision of a verified power-on route (frontier.npz from the ramexplore search).

        The route is replayed from its own boot state on the CPU emulator; a death or an early ending
        rejects it. Windows are labelled with the stage the player is in. One loss call averages
        windows_per_loss windows, cycling through the route, each with a rotating style input.
        """
        import json
        import numpy as np
        import torch
        from rlenv import RlEnv
        import slots

        with np.load(path, allow_pickle=False) as route:
            meta = json.loads(str(route['meta']))
            buttons = route['buttons'].astype(np.int16)
            boot = {k: route[f'boot_{k}'] for k in slots.FIELDS}
        if meta['game'] != 'kage' or not meta.get('exact_restore') or not meta.get('stop_on_death'):
            raise ValueError('full-route teacher needs an exact, death-free Kage route')
        env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64)
        env.set_episode_limit(meta.get('episode_limit') or 100000)
        env.set_attempts(1 << 30)
        env.set_attempt_through(True)
        env.set_restore_exact()
        slots.write(env, 0, [0], boot)
        env.set_level_plan(0, 1.0, np.eye(1, env.level_cap)[0])
        env.start()
        frames, levels = [], []
        for step, action in enumerate(buttons, 1):
            frames.append((env.obs[0].clone(), env.emph[0].clone(), env.timeline[0].clone(), env.masks[0].clone()))
            levels.append(int(env.level_now[0]))
            env.actions.fill_(int(action))
            env.step()
            if int(env.events[0]) & 4:
                raise ValueError(f'full route died at decision {step}')
            if bool(env.done[0]) and not (int(env.info[0, 2]) == 2):
                raise ValueError(f'full route ended at decision {step} (end {int(env.info[0, 2])})')
        obj = cls.__new__(cls)
        obj.set_windows(frames, buttons, 1, 1, len(buttons), steps, 0, None)
        for target in obj.targets:
            target['level'] = levels[target['first_step'] - 1]
        obj.windows_per_loss = windows_per_loss
        obj.discovery = None
        obj.full = True
        print(f'[full route] {len(buttons)} decisions, {len(obj.targets)} windows, stages '
              f'{sorted(set(levels))}, final stage {levels[-1]}', flush=True)
        return obj

    @classmethod
    def from_discovery(cls, seeds, steps, stage, buttons, target, game='kage'):
        """Replay from the intended entrance. Teach only the lead-in to a verified gain or clear."""
        from collections import deque
        from pathlib import Path
        import numpy as np
        from rlenv import RlEnv, PART_NAMES
        import slots

        env = RlEnv({game: 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64,
                    guide_discount=.999)
        slots.load_entrances(env, 0, Path(seeds) / 'entrances.npy')
        env.bind_cur_start()
        env.set_restore_exact()
        env.set_attempts(2048)
        env.set_level_plan(0, 1., np.eye(64)[stage])
        env.start()
        if int(env.cur_start[0]) != stage:
            raise ValueError('Search replay started at the wrong stage')
        recent = deque(maxlen=3 * steps)
        gain = 0.
        buttons = np.asarray(buttons, dtype=np.int16)
        for end, action in enumerate(buttons[:2048], 1):
            recent.append(tuple(tensor[0].clone() for tensor in (env.obs, env.emph, env.timeline, env.masks)))
            env.actions.fill_(int(action))
            env.step()
            done = bool(env.done[0])
            clear = done and int(env.start_level[0]) == stage and (
                (int(env.info[0, 2]) == 6 and int(env.info[0, 4]) == stage + 1) or
                int(env.info[0, 2]) == 2)
            if (int(env.events[0]) & 4) or (done and not clear):
                break
            gain += float(env.parts[0, PART_NAMES.index('progress')])
            if clear or (int(env.level_now[0]) == stage and gain >= target):
                obj = cls.__new__(cls)
                first = max(1, end - 2 * steps + 1)
                obj.set_windows(recent, buttons, end - len(recent) + 1, first, end, steps, stage, end if clear else None)
                obj.discovery = dict(stage=stage, buttons=buttons[:end].tolist(), target=target,
                                     gain=gain, clear=clear)
                return obj
        return None

    @classmethod
    def discover(cls, seeds, steps, stage, target, seed, seconds=90, game='kage'):
        """Use the existing general-purpose console search. Only a successful independent replay becomes a lesson."""
        from pathlib import Path
        import time
        import numpy as np
        from ramexplore import search
        from rlenv import RlEnv
        import slots

        env = RlEnv({game: 24}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                    level_cap=4160, level_slots=64, pictures=False)
        env.set_attempts(1 << 30, kill=True)
        env.set_attempt_through(True)
        env.set_restore_exact()
        env.bind_ram(range(2048))
        env.set_no_render()
        env.drop_obs_buffers()
        record = slots.parse(np.load(Path(seeds) / 'entrances.npy'), env.level_layout(0), 64)
        roots = [({key: value[stage:stage + 1] for key, value in record.items()}, np.empty(0, np.int16))]
        best, decisions, tries = -1., 0, 0
        deadline = time.monotonic() + seconds
        teacher = None
        while time.monotonic() < deadline:
            # Most tries extend the best route. Rewind periodically in case the farthest spot is a trap.
            index = 0 if tries % 5 == 4 else -2 if tries % 3 == 2 and len(roots) > 1 else -1
            root, prefix = roots[index]
            slots.write(env, 0, [0], root)
            buttons, chain, _, _, stats = search(env, min(10., max(0., deadline - time.monotonic())),
                                                  change=(.04, .15, .5), start_p=0., seed=seed + tries,
                                                  start_level=stage, target=stage + 1)
            tries += 1
            decisions += stats['decisions']
            route = np.concatenate((prefix, buttons))
            progress = stats['progress']
            if stats['goal_reached'] or (progress is not None and progress >= target - 1e-5):
                teacher = cls.from_discovery(seeds, steps, stage, route, target, game)
                if teacher is not None:
                    break
            if chain and len(route) < 2048 and progress is not None and progress > best + .001:
                best = progress
                roots.append((slots.read(env, 0, [chain[-1]]), route))
        return teacher, dict(decisions=decisions, tries=tries)

    def window_index(self, index):
        w = getattr(self, 'window_weights', None)
        if w is None:
            return index % len(self.targets)
        import numpy as np
        return int(np.random.default_rng(index).choice(len(w), p=w))

    def loss(self, model, device, autocast, index):
        k = getattr(self, 'windows_per_loss', 1)
        if k == 1:
            return self.window_loss(model, device, autocast, index)
        return sum(self.window_loss(model, device, autocast, index * k + j) for j in range(k)) / k

    def window_loss(self, model, device, autocast, index):
        import torch
        from actions import unpack

        window = self.window_index(index)
        lo, first, hi = self.ranges[window]
        obs, emph, timeline, masks = (frames[lo:hi].to(device) for frames in self.frames)
        previous = unpack(self.previous[lo:hi].to(device))
        # Rotate all eight styles through every window over consecutive passes.
        style = (window + index // len(self.targets)) % 8
        mood = torch.full((hi - lo,), style, dtype=torch.long, device=device)
        with autocast():
            encoded = model.encode(obs, emph, timeline, previous, mood=mood)
        starts = torch.zeros((hi - lo, 1), dtype=torch.bool, device=device)
        hidden, _ = model.recur(encoded[:, None], encoded.new_zeros((1, model.core), dtype=torch.float32), starts)
        actions = unpack(self.actions[first:hi].to(device))
        logp, _ = model.evaluate(hidden[first - lo:, 0], masks[first - lo:], actions)
        return -logp.mean()
