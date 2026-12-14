"""Analytic return/boundary checks for longer recurrent PPO rollouts (no neural updates)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Trainer
from route_teacher import RouteTeacher


def gae(reward, value, done, gamma=.999, lam=.99):
    T, N = reward.shape
    owner = SimpleNamespace(T=T, N=N, dev=reward.device, cfg=SimpleNamespace(gamma=gamma, lam=lam))
    return Trainer.gae(owner, SimpleNamespace(b_val=value, b_done=done), reward)


def test_teacher_spreads_stages_through_a_pass_without_repeating_windows(tmp_path, monkeypatch):
    stages = [0] * 7 + [1] * 2 + [2] * 4

    def add_route(teacher, *_):
        teacher.targets.extend({'level': level} for level in stages)
        teacher.windows.extend([None] * len(stages))

    monkeypatch.setattr(RouteTeacher, 'add_route', add_route)
    teacher = RouteTeacher('kage', tmp_path / 'route.npz', 64, full_stage=True)
    assert sorted(teacher.order) == list(range(len(stages)))
    assert {stages[i] for i in teacher.order[:6]} == {0, 1, 2}
    assert {stages[i] for i in teacher.order[-6:]} == {0, 1, 2}


def test_delayed_reward_can_outweigh_early_penalty_inside_longer_window():
    reward = torch.zeros(128, 1)
    reward[0] = -.02
    reward[120] = 1
    adv, _ = gae(reward, torch.zeros(129, 1), torch.zeros(128, 1, dtype=torch.bool))
    assert abs(float(adv[0]) - (-.02 + (.999 * .99)**120)) < 1e-6
    assert adv[0] > 0
    old, _ = gae(reward[:64], torch.zeros(65, 1), torch.zeros(64, 1, dtype=torch.bool), .995, .98)
    assert old[0] < 0  # zero critic here intentionally isolates actual observed reward exposure


def test_lambda_one_matches_discounted_returns_with_terminal_and_rollout_boundaries():
    gen = torch.Generator().manual_seed(17)
    reward = torch.randn(128, 3, generator=gen)
    value = torch.randn(129, 3, generator=gen)
    done = torch.zeros(128, 3, dtype=torch.bool)
    done[31, 1] = True
    done[70, 1] = True
    done[127, 2] = True
    _, actual = gae(reward, value, done, lam=1.)
    expected = torch.zeros_like(reward)
    for t in range(128):
        for n in range(3):
            discount = 1.
            for k in range(t, 128):
                expected[t, n] += discount * reward[k, n]
                discount *= .999
                if done[k, n]:
                    break
            else:
                expected[t, n] += discount * value[128, n]
    assert torch.allclose(actual, expected, atol=2e-5, rtol=2e-5)


def test_bootstrap_survives_rollout_cutoff_but_never_crosses_done():
    reward = torch.zeros(128, 2)
    value = torch.zeros(129, 2)
    value[-1] = 2
    done = torch.zeros(128, 2, dtype=torch.bool)
    done[-1, 1] = True
    adv, _ = gae(reward, value, done)
    assert abs(float(adv[-1, 0]) - 1.998) < 1e-6
    # 128 float32 recurrence steps accumulate rounding relative to the double-precision closed form.
    assert abs(float(adv[0, 0]) - 1.998 * (.999 * .99)**127) < 5e-6
    assert torch.equal(adv[:, 1], torch.zeros(128))


def test_held_moves_cut_the_trace_of_the_policy_move_before_them():
    """A policy move followed by a held (random) move bootstraps from the value there: it gets neither credit nor
    blame for what the held move did. The held moves' own trace runs on into the policy's moves after them."""
    T = 6
    reward = torch.zeros(T, 1)
    reward[3] = -1.0                                   # a held move at t=2..3 walks into a death
    reward[5] = 2.0                                    # the policy, back in control, then finds something
    value = torch.full((T + 1, 1), 0.5)
    done = torch.zeros(T, 1, dtype=torch.bool)
    forced = torch.tensor([[False], [False], [True], [True], [False], [False]])
    owner = SimpleNamespace(T=T, N=1, dev='cpu', cfg=SimpleNamespace(gamma=1.0, lam=1.0, explore_eps=0.01))
    adv, ret = Trainer.gae(owner, SimpleNamespace(b_val=value, b_done=done, b_forced=forced), reward)
    assert float(adv[1]) == 0.0                        # r 0 + V(s2) 0.5 - V(s1) 0.5: the held try's death is not its fault
    assert float(adv[0]) == 0.0                        # and nothing leaks back through it
    assert abs(float(adv[2]) - (-1.0 + 2.0 + 0.5 - 0.5)) < 1e-6   # the try's own advantage: everything after it
    plain, _ = Trainer.gae(SimpleNamespace(T=T, N=1, dev='cpu', cfg=SimpleNamespace(gamma=1.0, lam=1.0)),
                           SimpleNamespace(b_val=value, b_done=done), reward)
    assert abs(float(plain[1]) - 1.0) < 1e-6           # without held moves nothing is cut


def test_advantages_are_normalised_by_the_policys_own_moves():
    """Held (random) moves are mostly worse than the policy; they must not shift the baseline of its own moves."""
    torch.manual_seed(0)
    T, N = 48, 64
    own = torch.rand(T, N) < 0.5
    adv = torch.where(own, torch.randn(T, N), torch.randn(T, N) - 1.0)    # held moves 1 std worse
    owner = SimpleNamespace(game_of_env=torch.zeros(N, dtype=torch.long), ddp=False, dev='cpu')
    out = Trainer.per_game_norm(owner, adv, own)
    assert abs(float(out[own].mean())) < 1e-5 and abs(float(out[own].std(unbiased=False)) - 1) < 1e-4
    assert float(Trainer.per_game_norm(owner, adv)[own].mean()) > 0.3     # the old statistics: own moves biased up


def test_zero_reward_does_not_reset_the_exploration_drought():
    rewards = torch.zeros(64, 4)
    rewards[-1, 1] = 1
    rewards[-1, 3] = -0.1
    done = torch.zeros_like(rewards, dtype=torch.bool)
    done[-4, 2] = True
    buf = SimpleNamespace(b_rew=rewards, b_done=done)
    owner = SimpleNamespace(
        T=64, nb=0, bufs=[buf], dev='cpu', last=None, cuda=False,
        cfg=SimpleNamespace(explore_eps=0.1, explore_pay=0.0, explore_after=64, lag=0, per_game_rollout=False),
        styles=None, grid=None, cov=None, ramnov=None, sit=None, tryb=None, places=None, stuck=None,
        x_drought=torch.tensor([64, 64, 3, 64]), x_place=torch.zeros(4, dtype=torch.bool),
        apply_level_plan=lambda: None, rollout=lambda _: None, collect_episodes=lambda _: None, sync=lambda: None,
    )
    Trainer.collect(owner)
    assert owner.x_drought.tolist() == [64, 0, 3, 64]


def test_policy_seeded_hold_keeps_available_components_across_masks():
    owner = SimpleNamespace(
        cfg=SimpleNamespace(explore_after=0, explore_eps=1., explore_min=4, explore_max=4, explore_policy=1),
        dev='cpu', gen_roll=torch.Generator().manual_seed(1), x_hold=torch.zeros(1, dtype=torch.long),
        x_drought=torch.zeros(1, dtype=torch.long), x_parts=torch.zeros(5, 1, dtype=torch.long), x_tried=None,
        x_stuck=torch.zeros(1, dtype=torch.bool), x_explorer=torch.zeros(1, dtype=torch.bool),
        x_quiet=torch.zeros(1, dtype=torch.long), x_starts=torch.zeros((), dtype=torch.long),
    )
    model = SimpleNamespace(evaluate=lambda *_: (torch.zeros(1), None))
    masks = torch.ones(1, 19, dtype=torch.bool)

    def roll(proposal):
        parts = [torch.tensor([part]) for part in proposal]
        out, _, held = Trainer.explore(owner, model, None, masks, parts, torch.zeros(1), slice(None))
        assert held.item()
        return [x.item() for x in out]

    assert roll([8, 2, 1, 0, 0]) == [8, 2, 1, 0, 0]
    masks[:, 8] = False
    assert roll([3, 0, 2, 0, 0]) == [3, 2, 1, 0, 0]
    masks[:, 8] = True
    assert roll([3, 0, 2, 0, 0]) == [8, 2, 1, 0, 0]
    assert owner.x_hold.item() == 1 and owner.x_starts.item() == 1


def test_task_outcomes_reward_either_winning_path_and_bound_distractions():
    from train import task_return_reward
    # Two ways through, a distracting loop, a game over, and a time limit.
    T = 32
    shaping = torch.zeros(T, 5)
    shaping[:, 2] = 1000
    level = torch.zeros_like(shaping, dtype=torch.bool)
    end = torch.zeros_like(shaping)
    end[-1] = torch.tensor([2, 2, 0, 1, 4])
    level[-1, :2] = True
    done = end != 0
    reward, events = task_return_reward(shaping, level, end, done, 32, .995)
    assert events[-1].tolist() == [2, 2, 0, -1, 0]
    adv, _ = gae(reward, torch.zeros(T + 1, 5), done, .995, .98)
    assert adv[0, 0] == adv[0, 1] > adv[0, 2] > adv[0, 4] > adv[0, 3]
    assert reward[:, 2].max() <= 32 * (1 - .995) / 2
    level[-1, 0] = False
    end[-1, :2] = 6
    _, events = task_return_reward(shaping, level, end, done, 32, .995)
    assert events[-1, :2].tolist() == [1, 1]
