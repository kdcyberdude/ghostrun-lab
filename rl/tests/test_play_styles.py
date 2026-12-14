"""Kage's fixed style IDs, sampled state metrics, and shared outcomes."""

from pathlib import Path
import os
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_styles import (KAGE_FAILURE_COST, KAGE_STYLES, KAGE_STYLES_V2, LEVEL, PROGRESS, WIN,  # noqa: E402
                         KageStyles, KageStylesV2, kage_failure_penalty, kage_outcome, kage_progress,
                         kage_task_reward, sampled_events)
from progress_reward import no_progress_penalty  # noqa: E402
from rlenv import NUM_PARTS  # noqa: E402
from scripts.kage_style_pilot import stalled  # noqa: E402


def test_styles_keep_clear_credit_and_failures_distinct():
    done = torch.tensor([True, True, True, False, True])
    end = torch.tensor([2, 1, 6, 0, 8])
    level = torch.tensor([False, False, True, True, False])
    milestone, failure = kage_outcome(done, end, level)
    assert milestone.tolist() == [True, False, True, True, False]
    assert failure.tolist() == [False, True, False, False, True]
    parts = torch.zeros(5, NUM_PARTS)
    parts[0, WIN] = 5
    parts[level, LEVEL] = 1
    assert (kage_task_reward(parts) - failure.float()).tolist() == [5, -1, 1, 1, -1]


@pytest.mark.parametrize('gamma', [.99, .999, 1.0])
def test_stalling_cannot_improve_failure_by_delaying_it(gamma):
    steps = 1800
    parts = torch.zeros(steps, NUM_PARTS, dtype=torch.float64)
    done = torch.arange(steps) == steps - 1
    stall = torch.where(done, 4, 0)
    failed = kage_outcome(done, stall, done & False)[1]
    terminal_penalty = kage_failure_penalty(stall, failed)
    discount = gamma ** torch.arange(steps, dtype=torch.float64)
    cost = no_progress_penalty(kage_progress(parts), done, gamma, KAGE_FAILURE_COST)
    assert float(discount @ (-cost.double() - terminal_penalty.double())) < -KAGE_FAILURE_COST
    # Repeated attacks that push the boss-damage frontier still earn progress.
    parts[50:60, PROGRESS] = .03125
    attacking = kage_task_reward(parts) - no_progress_penalty(
        kage_progress(parts), done, gamma, KAGE_FAILURE_COST)
    assert (attacking[50:60] > 0).all()
    assert float(discount @ (attacking - terminal_penalty)) > float(discount @ (-cost - terminal_penalty).double())


def test_same_gameplay_scores_differently_by_style():
    assert KAGE_STYLES == ('fast', 'careful', 'equipped', 'explorer')
    n = len(KAGE_STYLES)
    styles = KageStyles(n, 'cpu', 0.99)
    moods = torch.arange(n)
    no = torch.zeros(n, dtype=torch.bool)
    before = torch.zeros(n, 2048, dtype=torch.uint8)
    before[:, 0x6F0] = 16
    before[:, 0x680] = 12
    before[:, 0x662] = 20
    styles.visit(before, ~no)
    after = before.clone()
    after[:, 0x620] = 4
    after[:, 0x6F0] = 14
    pref, new = styles.preference(before, after, no, no, moods)
    torch.testing.assert_close(pref, torch.tensor([-styles.rate, -styles.rate / 8, 0, styles.rate]))
    assert new.all()
    pref, new = styles.preference(after, before, no, no, moods)
    assert not new.any() and pref[3] == 0
    pref, new = styles.preference(before, after, no, no, moods)
    assert not new.any() and pref[3] == 0

    # A new episode's RAM can have different HP, position, and equipment. It must not count as play.
    after[:, 0x620] = 8
    after[:, 0x6F0] = 1
    pref, new = styles.preference(before, after, ~no, no, moods)
    assert not new.any() and pref[1:].eq(0).all()
    assert not styles.visit(after, no).any()
    # Every style still scores a win, with bounded preference credit.
    pref, _ = styles.preference(before, after, ~no, ~no, moods)
    torch.testing.assert_close(pref, torch.tensor([-styles.rate, styles.budget, styles.budget, 0]))
    assert (5 + pref > 4).all()


def test_guard_against_thunder_pit_reposition_and_pause():
    styles = KageStyles(1, 'cpu', 0.99)
    no = torch.tensor([False])
    before = torch.zeros(1, 2048, dtype=torch.uint8)
    before[:, 0x6F0] = 16
    after = before.clone()
    after[:, 0x6F0] = 8
    after[:, 0x6A1] = 14
    assert styles.preference(before, after, no, no, torch.tensor([1]))[0] == 0
    after[:, 0x6A1] = 8
    after[:, 0x620] = 12
    assert not styles.visit(after, no).any()
    after[:, 0x6A1] = 0
    after[:, 0xD1] = 16
    assert not styles.visit(after, no).any()


def test_v2_terminal_potential_cancels_and_completion_is_bounded():
    n = len(KAGE_STYLES_V2)
    gamma = .999
    scorer = KageStylesV2(n, 'cpu', gamma)
    ram = torch.zeros(n, 2048, dtype=torch.uint8)
    ram[:, 0x6F0] = 16
    flags = torch.zeros(n, dtype=torch.bool)
    mood = torch.arange(n)
    scorer.visit(ram, ~flags)
    rewards = [scorer.preference(ram, ram, flags, flags, mood)[0] for _ in range(4)]
    saved = {k: v.clone() for k, v in scorer.state_dict().items()}
    failed, _ = scorer.preference(ram, ram, ~flags, flags, mood)
    torch.testing.assert_close(sum(r * gamma ** i for i, r in enumerate([*rewards, failed])),
                               torch.zeros(n), atol=1e-7, rtol=0)
    assert not scorer.potential.any() and not scorer.totals.any()
    scorer.load_state_dict(saved)
    success, _ = scorer.preference(ram, ram, ~flags, ~flags, mood)
    total = sum(r * gamma ** i for i, r in enumerate([*rewards, success]))
    torch.testing.assert_close(total, gamma ** 4 * .35 * scorer.last_score, atol=1e-7, rtol=0)
    assert (total <= .35).all()


def test_v2_combat_preferences_separate_a_bypass_from_a_kill():
    scorer = KageStylesV2(4, 'cpu', .999)
    initial = torch.zeros(4, 2048, dtype=torch.uint8)
    initial[:, [0x6F0, 0x708, 0x798, 0x7F8]] = torch.tensor([16, 7, 0x0F, 1], dtype=torch.uint8)
    after = initial.clone()
    after[[0, 2], 0x7F8] = 0
    after[[1, 3], 0x708] = 0
    no = torch.zeros(4, dtype=torch.bool)
    mood = torch.tensor([6, 6, 7, 7])
    scorer.preference(initial, after, no, no, mood)
    scorer.preference(after, after, ~no, ~no, mood)
    assert scorer.last_score[0] > scorer.last_score[1]
    assert scorer.last_score[2] < scorer.last_score[3]
    assert scorer.last_factors[:, -1].tolist() == [1, 0, 1, 0]


def test_stall_gate_needs_full_attempts_and_checks_frontier_improvement():
    first = dict(decisions=128, power_on_ends=0, entrance_ends=1, full_start_clear_frontier=2)
    older = {'play_styles': {name: first.copy() for name in KAGE_STYLES_V2}}
    recent = {'play_styles': {name: first.copy() for name in KAGE_STYLES_V2}}
    assert stalled([older, recent])  # A repeated easy clear does not keep search disabled.
    recent['play_styles']['careful']['full_start_clear_frontier'] = 3
    assert not stalled([older, recent])
    recent['play_styles']['careful'].update(full_start_clear_frontier=2, entrance_ends=0)
    assert not stalled([older, recent])  # Midstage-only results do not establish stagnation.


@pytest.mark.parametrize(('name', 'kills'), [('KAGE_ENDING_RAM', 1), ('KAGE_BYPASS_RAM', 0)])
def test_v2_optional_sentinel_replay_all_alignments(name, kills):
    path = os.environ.get(name)
    if not path:
        pytest.skip(f'{name} replay fixture unavailable')
    import numpy as np

    trace = np.load(path) if path.endswith('.npy') else np.fromfile(path, dtype=np.uint8).reshape(-1, 2048)
    for offset in range(4):
        raw = torch.from_numpy(trace[offset::4].copy())
        before, after = raw[:-1], raw[1:]
        _, seen, killed = sampled_events(before, after)
        same = ((before[:, 0x40] == after[:, 0x40]) & (before[:, 2] == 0) & (after[:, 2] == 0)
                & (before[:, 0x6F0] > 0))
        assert (seen & same).any()
        assert int((killed & same).sum()) == kills


def test_progress_recipe_pays_only_new_progress_and_bounded_style_events():
    from scripts.kage_style_signal import EventStyles, progress_reward

    scorer = EventStyles(8, 'cpu', .999)
    before = torch.zeros((8, 2048), dtype=torch.uint8)
    before[:, 0x6F0] = 16
    before[:, 0x708], before[:, 0x798], before[:, 0x7F8] = 7, 15, 1
    after = before.clone()
    after[:, 0x7F8] = 0
    playing = torch.zeros(8, dtype=torch.bool)
    scorer.visit(before, ~playing)
    scorer.preference(before, after, playing, playing, torch.arange(8))
    first = progress_reward(torch.zeros(8), scorer.last_score, scorer.event_credit)
    torch.testing.assert_close(first, torch.tensor([0., 0., 0., 0., 0., 0., .105, -.105]))
    scorer.preference(before, after, playing, playing, torch.arange(8))
    torch.testing.assert_close(scorer.event_credit, torch.zeros(8))
    scorer.preference(after, after, ~playing, ~playing, torch.arange(8))
    torch.testing.assert_close(progress_reward(torch.zeros(8), scorer.last_score, scorer.event_credit), torch.zeros(8))
    moved = progress_reward(torch.ones(8), scorer.last_score, scorer.event_credit)
    assert ((moved >= 1) & (moved <= 1.35)).all()
