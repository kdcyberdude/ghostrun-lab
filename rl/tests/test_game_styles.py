"""Unit & live-rollout witness tests for rl/game_styles.py across all 9 dedicated games."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'rl'))
sys.path.insert(0, str(ROOT / 'scripts' / 'reward10'))

import contract  # noqa: E402
from rl import game_styles as GS  # noqa: E402
from rl import rlenv  # noqa: E402


def test_registry_completeness():
    assert len(GS.DEDICATED_10) == 10
    for g in GS.DEDICATED_10:
        styles = GS.GAME_STYLES[g]
        assert len(styles) == 8, f'{g} must have 8 styles'
        assert len(set(styles)) == 8, f'{g} has duplicate style names'
        sig = GS.STYLE_SIGNATURE[g]
        assert set(sig.keys()) == set(styles)
        for s, (metric, direction) in sig.items():
            assert direction in ('max', 'min')
            assert isinstance(metric, str) and metric
        assert len(GS.OPPOSITE_PAIRS[g]) >= 2
        for hi, lo, _ in GS.OPPOSITE_PAIRS[g]:
            assert hi in styles and lo in styles and hi != lo
        assert len(GS.GAME_RAM_ADDRS[g]) > 0


def test_per_style_return_norm():
    norm = GS.PerStyleReturnNorm(n_styles=8)
    moods = torch.arange(8).repeat(32)
    # Style 0 has huge scale (100x), style 1 has tiny scale (0.1x)
    vals = torch.randn(256)
    vals[moods == 0] *= 100.0
    vals[moods == 1] *= 0.1
    norm.update(vals, moods)
    out = norm.normalize(vals, moods)
    assert out.shape == vals.shape
    assert torch.isfinite(out).all()
    assert 0.5 < out[moods == 0].std().item() < 1.5
    assert 0.5 < out[moods == 1].std().item() < 1.5


@pytest.mark.parametrize('slug', GS.DEDICATED_9)
def test_vectorized_scorer_live_rollout_all_9_games(slug):
    """Run 8 parallel envs (one per style) on CPU for 120 decisions and verify finite rewards & witness factors."""
    os.environ.setdefault('NES_ROM_DIR', '/home/kd/Desktop/roms')
    scorer = GS.GameStyleScorer(slug, count=8, device='cpu', gamma=0.995)
    env = rlenv.RlEnv(
        {slug: 8}, device='cpu', seed=7, sticky=False, idle_max=0, dropout=False,
        pictures=False, lib_path=ROOT / 'rl' / 'build' / 'librlenv_cpu.so',
    )
    env.bind_ram(scorer.ram_addrs)
    env.start()

    before = env.ram.clone()
    moods = torch.arange(8, dtype=torch.long)
    pack = lambda d, a=0, b=0: d + 9 * (a + 3 * b)
    # Give each env a slightly different action pattern (right, right+A, right+B, down, up, left, etc.)
    patterns = [
        pack(3, 0, 0), pack(3, 1, 0), pack(3, 0, 1), pack(3, 1, 1),
        pack(5, 0, 1), pack(1, 1, 0), pack(7, 0, 0), pack(0, 1, 1),
    ]
    tot_rew = torch.zeros(8)
    tot_live = torch.zeros(8)
    for t in range(120):
        for i in range(8):
            env.actions[i] = patterns[(i + (t // 15)) % 8]
        env.step()
        after = env.ram.clone()
        mile = ((env.events & 2) != 0) | ((env.events & 8) != 0)
        srew, fac = scorer.step(before, after, env.done, mile, moods)
        assert srew.shape == (8,)
        assert torch.isfinite(srew).all(), f'{slug}: non-finite style reward at step {t}'
        tot_rew += srew
        tot_live += fac['live']
        before = after

    assert float(tot_live.sum().item()) > 0.0, f'{slug}: zero live frames observed'
    # Fast style (mood 0) must receive strictly negative time pressure
    assert float(tot_rew[0].item()) < 0.0, f'{slug}: fast style should penalize elapsed decisions'
