"""Imitation targets from successful, replayed search trajectories."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

from actions import PARTS, unpack
from rlenv import RlEnv
import slots


class RouteTeacher:
    def __init__(self, game, path, steps, full_stage=False, ram=False):
        self.ram = ram
        self.windows = []
        self.targets = []
        self.loss_starts = []
        location = Path(path)
        routes = sorted(location.glob('*.npz')) if location.is_dir() else [location]
        if not routes:
            raise ValueError('teacher directory has no replay archives')
        for route in routes:
            self.add_route(game, route, steps, full_stage)
        self.order = range(len(self.windows))
        if full_stage:
            stages = {}
            for index, target in enumerate(self.targets):
                stages.setdefault(target['level'], []).append(index)
            # Spread each stage across a pass through the data without repeating its windows.
            positions = [((rank + 0.5) / len(indices), index) for indices in stages.values()
                         for rank, index in enumerate(indices)]
            self.order = [index for _, index in sorted(positions)]

    def add_route(self, game, path, steps, full_stage):
        initial_windows = len(self.windows)
        recent = deque(maxlen=2 * steps)
        stage_frames = []
        with np.load(path, allow_pickle=False) as route:
            meta = json.loads(str(route['meta']))
            buttons = torch.from_numpy(route['buttons'])
            supervise_after = meta.get('supervise_after', 0)
            if not isinstance(supervise_after, int) or not 0 <= supervise_after <= len(buttons):
                raise ValueError('supervise_after must be the number of decisions before the teacher takes over')
            if supervise_after and not full_stage:
                raise ValueError('recovery routes require full-stage teacher windows')
            ram_search = meta.get('search') == 'ramexplore'
            if (meta['game'] != game or not meta.get('exact_restore')
                    or (ram_search and not meta.get('stop_on_death'))):
                raise ValueError('teacher requires an exact live route for this game')
            env = RlEnv({game: 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64)
            if self.ram:
                env.bind_ram(range(2048))
            if meta.get('episode_limit'):
                env.set_episode_limit(meta['episode_limit'])
            has_controls = 'teacher_masks' in route or 'teacher_timeline' in route
            if has_controls:
                if 'teacher_masks' not in route or 'teacher_timeline' not in route:
                    raise ValueError('recorded controller inputs require both masks and timelines')
                original_masks = torch.from_numpy(route['teacher_masks'])
                original_timeline = torch.from_numpy(route['teacher_timeline'])
                n = len(buttons) - supervise_after
                if (original_masks.shape != (n, *env.masks.shape[1:])
                        or original_timeline.shape != (n, *env.timeline.shape[1:])
                        or original_masks.dtype != torch.uint8 or original_timeline.dtype != torch.uint8):
                    raise ValueError('recorded controller inputs do not match the supervised decisions')
                parts = unpack(buttons[supervise_after:])
                if any((original_masks[:, a:b].gather(1, p[:, None]) == 0).any()
                       for (a, b), p in zip(PARTS, parts)):
                    raise ValueError('recorded replay uses an unavailable controller input')
            if ram_search:
                env.set_attempts(1 << 30)
                env.set_attempt_through(True)
            env.set_restore_exact()
            slots.write(env, 0, [0], {k: route[f'boot_{k}'] for k in slots.FIELDS})
            env.set_level_plan(0, 1.0, np.eye(1, env.level_cap)[0])
            env.start()
            prev = torch.zeros((), dtype=torch.int16)
            level, won = 0, False
            progress_window = None
            for step, action in enumerate(buttons, 1):
                if has_controls and step > supervise_after:
                    row = step - supervise_after - 1
                    timeline, masks = original_timeline[row], original_masks[row]
                else:
                    timeline, masks = env.timeline[0].clone(), env.masks[0].clone()
                frame = (env.obs[0].clone(), env.emph[0].clone(), timeline, masks, prev, action)
                if self.ram:
                    frame += (env.ram[0].clone(),)
                if full_stage:
                    stage_frames.append(frame)
                else:
                    recent.append(frame)
                env.actions[0] = action
                env.step()
                if int(env.events[0]) & 4:
                    raise ValueError('teacher route encountered a death')
                reached = int(env.level_now[0])
                won = bool(env.done[0]) and int(env.info[0, 2]) == 2
                if reached > level or won:
                    if full_stage:
                        frames = tuple(torch.stack(items) for items in zip(*stage_frames))
                        stage_start = step - len(stage_frames)
                        first_supervised = max(0, supervise_after - stage_start)
                        for first in range(first_supervised, len(stage_frames), steps):
                            end = min(first + steps, len(stage_frames))
                            context = max(0, first - steps)
                            self.windows.append(tuple(v[context:end] for v in frames))
                            self.loss_starts.append(first - context)
                            self.targets.append(dict(level=level, first_step=stage_start + first + 1,
                                                     last_step=stage_start + end, clear_step=step,
                                                     recorded_controls=has_controls))
                        stage_frames.clear()
                    else:
                        signal_step, frames = progress_window or (step, recent)
                        self.windows.append(tuple(torch.stack(items) for items in zip(*frames)))
                        self.loss_starts.append(len(frames) // 2)
                        self.targets.append(dict(level=level, signal_step=signal_step, clear_step=step,
                                                 recorded_controls=has_controls))
                    level = max(level, reached)
                    recent.clear()
                    progress_window = None
                elif not full_stage and env.parts[0, 0] > 0:
                    # A transition can follow a long animation with no control.
                    # Keep the lead-in to the last progress event until a clear verifies it.
                    progress_window = step, tuple(recent)
                if bool(env.done[0]):
                    if not won:
                        raise ValueError('teacher route reached an unsuccessful episode ending')
                    break
                prev = action
            if level < meta['level'] or (meta['won'] and not won) or len(self.windows) == initial_windows:
                raise ValueError('teacher route did not reproduce a stage clear')

    def window_index(self, index):
        return self.order[index % len(self.order)]

    def policy_window(self, model, device, autocast, window):
        obs, emph, timeline, masks, prev, actions, *ram = (v.to(device) for v in self.windows[window])

        def legal_parts(buttons):
            # Replay disables dropout. The emulator releases disallowed Start/Select.
            return [torch.where(masks[:, a:b].gather(1, p[:, None]).squeeze(1) > 0, p, 0)
                    for (a, b), p in zip(PARTS, unpack(buttons))]

        steps = len(actions)
        starts = torch.zeros(steps, 1, dtype=torch.bool, device=device)
        # The previous action was legal at its own decision, before the current mask took effect.
        previous = unpack(prev) if self.targets[window]['recorded_controls'] else legal_parts(prev)
        with autocast():
            z = model.encode(obs, emph, timeline, previous, ram=ram[0] if ram else None)
        h, _ = model.recur(z[:, None], z.new_zeros((1, model.core), dtype=torch.float32), starts)
        first = self.loss_starts[window]
        return h[first:, 0], masks[first:], [p[first:] for p in legal_parts(actions)]

    def log_distributions(self, model, device, autocast, window):
        hidden, masks, parts = self.policy_window(model, device, autocast, window)
        return [
            model.head_logits(hidden, k, parts).float().masked_fill(masks[:, a:b] == 0, -1e9).log_softmax(-1)
            for k, (a, b) in enumerate(PARTS)
        ]

    def loss(self, model, device, autocast, index):
        h, masks, actions = self.policy_window(model, device, autocast, self.window_index(index))
        logp, _ = model.evaluate(h, masks, actions)
        return -logp.mean()
