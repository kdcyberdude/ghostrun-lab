"""Regression tests for the whole-game route finder."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from actions import MULT, PARTS  # noqa: E402
from explore import game_cells  # noqa: E402
import ramexplore  # noqa: E402
from ramexplore import playable_resume, search  # noqa: E402
from rlenv import PART_NAMES  # noqa: E402


def test_kage_full_health_does_not_alias_the_next_row():
    # Same stage, horizontal cell, and posture. Adjacent 32-pixel Y cells.
    ram = torch.tensor([[0, 0, 16, 0, 2, 0, 0, 5], [0, 0, 1, 0, 2, 0, 2, 5]], dtype=torch.uint8)
    cells, levels = game_cells(SimpleNamespace(ram=ram), 'kage')
    assert levels.tolist() == [0, 0]
    assert cells.unique().numel() == 2


@pytest.mark.parametrize('survival', [(0, 32, 16, 1), (0, 24, 16, 1)])
def test_playable_resume_tries_intermediate_states_and_keeps_longest_fallback(monkeypatch, survival):
    n = MULT[3]
    env = SimpleNamespace(
        level_cap=64, actions=torch.zeros(n, dtype=torch.int16), done=torch.zeros(n, dtype=torch.uint8),
        level_now=torch.full((n,), 2), info=torch.zeros(n, 8),
        set_attempts=lambda *_: None, set_attempt_through=lambda *_: None,
        set_restore_exact=lambda *_: None, set_no_render=lambda *_: None, set_level_plan=lambda *_: None,
    )
    probed = []

    def select(_, __, ___, record):
        probed.append(int(record['mem'][0]))
        env.t = 0

    def step():
        env.t += 1
        env.done.fill_(env.t > survival[probed[-1]])

    env.start, env.step = lambda: None, step
    monkeypatch.setattr(ramexplore, 'RlEnv', lambda *_, **__: env)
    monkeypatch.setattr(ramexplore.slotlib, 'write', select)
    assert playable_resume('kage', np.array([10, 100, 141, 180]), np.full(4, 2), {'mem': np.arange(4)}) == 1
    assert probed == ([3, 2, 1] if survival[1] == 32 else [3, 2, 1, 0])


@pytest.mark.parametrize('initial_cells, finished_at', [(0, 31), (140, 186)])
def test_native_frontier_returns_early_when_attempts_all_end_immediately(monkeypatch, initial_cells, finished_at):
    clock = SimpleNamespace(now=0)
    env = SimpleNamespace(
        n=1, device='cpu', level_slots=1, level_cap=256, cur_start=torch.zeros(1, dtype=torch.long),
        ram=torch.zeros(1, 2048, dtype=torch.uint8), actions=torch.zeros(1, dtype=torch.int16),
        masks=torch.ones(1, PARTS[-1][1], dtype=torch.uint8),
        kill=torch.zeros(1, dtype=torch.uint8), done=torch.ones(1, dtype=torch.uint8),
        info=torch.zeros(1, 8), level_now=torch.zeros(1, dtype=torch.long), progress_now=torch.zeros(1),
        start=lambda: None, set_level_plan=lambda *_: None, place_save=lambda *_: None,
    )
    env.info[0, 2] = 7

    def step():
        clock.now += 1
        env.done.fill_(clock.now > initial_cells)
        if clock.now <= initial_cells:
            env.ram[0, clock.now] = 1
        if clock.now == initial_cells + 1:
            env.cur_start.zero_()

    env.step = step
    monkeypatch.setattr(ramexplore, 'time', SimpleNamespace(time=lambda: clock.now))
    *_, stats = search(env, 300, target=1, native_frontier=True)
    assert clock.now == finished_at and not stats['goal_reached']
    assert stats['cells'] == initial_cells
    assert stats['ends']['death']['count'] == finished_at - initial_cells


def test_native_frontier_restarts_less_often_from_a_short_death():
    def weights(native_frontier):
        plans, steps = [], []
        env = SimpleNamespace(
            n=2, device='cpu', level_slots=1, level_cap=8, cur_start=torch.zeros(2, dtype=torch.long),
            ram=torch.zeros(2, 2048, dtype=torch.uint8), actions=torch.zeros(2, dtype=torch.int16),
            masks=torch.ones(2, PARTS[-1][1], dtype=torch.uint8),
            kill=torch.zeros(2, dtype=torch.uint8), done=torch.zeros(2, dtype=torch.uint8),
            info=torch.zeros(2, 8), level_now=torch.zeros(2, dtype=torch.long), progress_now=torch.zeros(2),
            start=lambda: None, set_level_plan=lambda _, __, w: plans.append(w.copy()),
            place_save=lambda *_: None,
        )

        def step():
            steps.append(1)
            if len(steps) == 1:
                env.ram[0].fill_(1)
                env.ram[1].fill_(2)
            elif len(steps) == 9:
                env.done.zero_()
                env.level_now[1] = 1
            else:
                env.done.fill_(1)
                env.info[:, 2] = torch.tensor([7, 8])
                env.cur_start[:] = torch.tensor([1, 2])

        env.step = step
        search(env, 5, target=1, native_frontier=native_frontier)
        return plans[-1]

    control, adjusted = weights(False), weights(True)
    assert np.isclose(control[1], control[2])
    assert 0 < adjusted[1] < adjusted[2]
    assert np.isclose(adjusted.sum(), 1.0)


@pytest.mark.parametrize('won', [False, True])
@pytest.mark.parametrize('first_death', [False, True])
@pytest.mark.parametrize('allow_system_controls', [False, True])
@pytest.mark.parametrize('dropout', [False, True])
def test_ram_search_records_goal_even_without_novel_ram(won, first_death, allow_system_controls, dropout):
    env = SimpleNamespace(
        n=1, device='cpu', level_slots=1, level_cap=8, cur_start=torch.zeros(1, dtype=torch.long),
        ram=torch.zeros(1, 2048, dtype=torch.uint8), actions=torch.zeros(1, dtype=torch.int16),
        masks=torch.ones(1, PARTS[-1][1], dtype=torch.uint8),
        kill=torch.zeros(1, dtype=torch.uint8), done=torch.zeros(1, dtype=torch.uint8),
        info=torch.zeros(1, 8), level_now=torch.zeros(1, dtype=torch.long), progress_now=torch.zeros(1),
        start=lambda: None, set_level_plan=lambda *_: None, place_save=lambda *_: None,
    )
    env.masks[:, [PARTS[3][0] + 1, PARTS[4][0] + 1]] = int(allow_system_controls)
    if dropout:
        for lo, hi in PARTS[:3]:
            env.masks[:, lo + 1:hi] = 0
    moves = []

    def step():
        moves.append(int(env.actions[0]))
        env.done[0] = 0
        env.info[0, 2] = 0
        if len(moves) == 1 and first_death:
            env.done[0] = 1
            env.info[0, 2] = 1
        if len(moves) == 2 + first_death:
            env.level_now[0] = 1
            env.progress_now[0] = 0
            if won:
                env.done[0] = 1
                env.info[0, 2] = 2
                env.info[0, 4] = 1

    env.step = step
    buttons, _, steps, _, stats = search(env, 5, target=1, start_p=1.0, dropout=dropout)
    assert [action // MULT[3] for action in moves] == [3 * int(allow_system_controls)] * len(moves)
    if dropout:
        assert all(action % MULT[3] == 0 for action in moves)
    assert buttons.tolist() == moves[int(first_death):]
    assert stats['goal_reached'] and stats['won'] == won and stats['level'] == 1
    assert steps.tolist() == ([1] if won else [1, 2])
    assert stats['ends'].get('game_over') == (dict(count=1, mean_decisions=1) if first_death else None)


@pytest.mark.parametrize('change', [(0., 1.), (0., (0., 1., 0.))])
def test_hold_rate_groups_share_restart_slots(change):
    plans, moves = [], []
    env = SimpleNamespace(
        n=2, device='cpu', level_slots=1, level_cap=8, cur_start=torch.zeros(2, dtype=torch.long),
        ram=torch.zeros(2, 2048, dtype=torch.uint8), actions=torch.zeros(2, dtype=torch.int16),
        masks=torch.ones(2, PARTS[-1][1], dtype=torch.uint8),
        kill=torch.zeros(2, dtype=torch.uint8), done=torch.zeros(2, dtype=torch.uint8),
        info=torch.zeros(2, 8), level_now=torch.zeros(2, dtype=torch.long), progress_now=torch.zeros(2),
        start=lambda: None, set_level_plan=lambda _, __, weights: plans.append(weights.copy()),
        place_save=lambda *_: None,
    )

    def step():
        moves.append(env.actions.tolist())
        env.ram[:, 0] = torch.tensor([1, 2], dtype=torch.uint8)
        env.done.zero_()
        if len(moves) in (2, 3):
            env.done[0] = 1
            env.info[0, 2] = 7
            env.cur_start[0] = 1 if len(moves) == 2 else 0
        if len(moves) == 6:
            env.level_now[1] = 1

    env.step = step
    _, _, _, _, stats = search(env, 5, target=1, change=change, start_p=0., seed=3)
    first, second = zip(*moves)
    assert len(set(first)) == 1 and len(set(second)) > 1
    if isinstance(change[1], tuple):
        assert len({action % 9 for action in second}) == 1
        assert len({action // 27 for action in second}) == 1
    assert (plans[-1][1:3] > 0).all()
    assert stats['goal_reached'] and stats['change_rates'] == change
    assert stats['ends_by_start'] == {
        'entrance': {'death': dict(count=1, mean_decisions=2)},
        'archive': {'death': dict(count=1, mean_decisions=1)},
    }


def test_damage_budget_retries_a_clear_that_exceeds_it():
    n = 2
    moves = []
    env = SimpleNamespace(
        n=n, device='cpu', level_slots=1, level_cap=8, cur_start=torch.zeros(n, dtype=torch.long),
        ram=torch.zeros(n, 2048, dtype=torch.uint8), actions=torch.zeros(n, dtype=torch.int16),
        masks=torch.ones(n, PARTS[-1][1], dtype=torch.uint8), parts=torch.zeros(n, len(PART_NAMES)),
        kill=torch.zeros(n, dtype=torch.uint8), done=torch.zeros(n, dtype=torch.uint8), info=torch.zeros(n, 8),
        level_now=torch.zeros(n, dtype=torch.long), progress_now=torch.zeros(n), start=lambda: None,
        set_level_plan=lambda *_: None, place_save=lambda *_: None,
    )

    def step():
        moves.append(int(env.actions[1]))
        env.parts.zero_()
        if len(moves) == 1:
            env.parts[0, PART_NAMES.index('damage')] = -1
            env.level_now[0] = 1
        else:
            assert env.kill.tolist() == [1, 0]
            env.done[0] = 1
            env.info[0, 2] = 8
            env.level_now[1] = 1

    env.step = step
    buttons, _, _, _, stats = search(env, 5, target=1, start_p=0, damage_budget=0)
    assert buttons.tolist() == moves and len(moves) == 2
    assert stats['goal_reached'] and stats['budget_exits'] == 1
