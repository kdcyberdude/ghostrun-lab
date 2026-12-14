"""Extract all 15 exact per-stage entrance slices + mid-stage recovery slices from kage_win_route.npz.

Replays kage_win_route.npz (14,982 decisions, won=True, 0 deaths) once on CPU (~22s) and writes:
- `runs/rl/kage-3gpu/base_stages/full_win_route.npz` (with exact `entry_steps` and `entry_*` for all 15 stages!)
- `runs/rl/kage-3gpu/base_stages/stage_00.npz .. stage_14.npz` (each stage entrance -> clear/win)
- `runs/rl/kage-3gpu/base_stages/entrances_15.npz` (all 15 exact stage entrance states)
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

RAM_OFFSET = 144


def main():
    src = REPO / 'runs/rl/kage-3gpu/routes/win15_garuda/kage_win_route.npz'
    out = REPO / 'runs/rl/kage-3gpu/base_stages'
    out.mkdir(parents=True, exist_ok=True)

    with np.load(src, allow_pickle=False) as d:
        buttons = d['buttons'].astype(np.int16)
        boot = {k: d[f'boot_{k}'].copy() for k in slotlib.FIELDS}

    env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=128, level_slots=64)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30)
    env.set_attempt_through(True)
    env.set_episode_limit(100000)
    env.bind_ram([0x02, 0x40, 0x6F0, 0x680, 0x662])
    slotlib.write(env, 0, [0], boot)
    w = np.zeros(128)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()

    entries = [boot]
    entry_steps = [0]
    cur_lvl = 0
    won = False
    t0 = time.time()

    for step, act in enumerate(buttons, 1):
        env.actions.fill_(int(act))
        env.step()
        if int(env.events[0]) & 4:
            raise RuntimeError(f'Died at decision {step}')
        lv = int(env.level_now[0])
        if lv > cur_lvl and lv < 15:
            # Save exact state at entrance to stage `lv`
            env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64 + lv], dtype=torch.int32))
            st = slotlib.read(env, 0, [64 + lv])
            entries.append(st)
            entry_steps.append(step)
            cur_lvl = lv
            print(f'[extract] Stage {lv+1:2d} entrance at step {step:5d}, HP={st["mem"][0, RAM_OFFSET+0x6F0]:2d}', flush=True)
        if bool(env.done[0]):
            end = int(env.info[0, 2])
            if end == 2:
                won = True
                buttons = buttons[:step]
                print(f'[extract] WON at step {step} in {time.time()-t0:.1f}s!', flush=True)
                break
            raise RuntimeError(f'Ended early at step {step}: {END_NAMES.get(end, end)}')

    assert won and len(entries) == 15, f'Expected won & 15 entries, got won={won}, entries={len(entries)}'
    del env

    # Save complete route with all 15 entries
    np.savez_compressed(
        out / 'full_win_route.npz',
        buttons=buttons,
        entry_steps=np.asarray(entry_steps, dtype=np.int64),
        **{f'entry_{k}': np.concatenate([e[k] for e in entries], axis=0) for k in slotlib.FIELDS},
        **{f'boot_{k}': v for k, v in boot.items()},
        meta=json.dumps(dict(game='kage', won=True, stages=15, route_decisions=int(len(buttons)))),
    )

    # Save each stage slice separately
    for s in range(15):
        t_start = entry_steps[s]
        t_end = entry_steps[s + 1] if s + 1 < 15 else len(buttons)
        np.savez_compressed(
            out / f'stage_{s:02d}.npz',
            buttons=buttons[t_start:t_end],
            **{f'start_{k}': entries[s][k] for k in slotlib.FIELDS},
            meta=json.dumps(dict(stage=s, start_step=t_start, end_step=t_end, length=t_end - t_start)),
        )
        print(f'  saved stage_{s:02d}.npz: len={t_end - t_start:4d} (steps {t_start}..{t_end})', flush=True)


if __name__ == '__main__':
    main()
