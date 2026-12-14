"""Regression checks for native endings in one-life stage validation."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate import play  # noqa: E402


def test_one_life_counts_native_clear_and_win():
    n = 3
    env = SimpleNamespace(
        n=n, obs=torch.zeros(n), emph=torch.zeros(n), timeline=torch.zeros(n),
        masks=torch.ones(n), actions=torch.zeros(n, dtype=torch.int16),
        done=torch.zeros(n, dtype=torch.uint8), level_now=torch.full((n,), 14),
        parts=torch.zeros(n, 7), info=torch.zeros(n, 8),
    )
    steps = 0

    def step():
        nonlocal steps
        steps += 1
        if steps == 2:
            env.done.fill_(1)
            env.info[:, 2] = torch.tensor([2, 6, 1])
            env.info[:, 4] = 14
            env.parts[2, 2] = -1

    env.step = step
    model = SimpleNamespace(
        core=1, encode=lambda *_: torch.zeros(n, 1), gru=lambda _, h: h,
        act=lambda *_, **__: ([torch.zeros(n, dtype=torch.long)] * 5, None),
    )
    rows = play(model, torch.device('cpu'), env, 8, one_life=True, seed=1)
    assert [(r['passed'], r['end']) for r in rows] == [
        (True, 'won'), (True, 'level_clear'), (False, 'death'),
    ]
