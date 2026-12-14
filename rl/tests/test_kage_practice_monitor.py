"""Live training guards count comparable episodes and keep improving obstacle trials alive."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from kage_practice_monitor import collect_passages, combat_difference, entrance_plateau, opening_regressed


def test_left_censored_and_midstage_starts_are_excluded():
    trainer = SimpleNamespace(N=3, dev='cpu')
    ram = torch.zeros(3, 3, 2048, dtype=torch.uint8)
    ram[..., 0x40] = 1
    ram[..., 0x23] = 3008 * 16 // 256
    ram[..., 0x25] = 512 * 16 // 256
    buf = SimpleNamespace(b_ram=ram, b_start=torch.tensor([[True, False, True], [False]*3]),
                          b_route_source=torch.tensor([[1, 1, 100]]*2), b_slvl=torch.ones(2, 3).int(),
                          b_done=torch.tensor([[False]*3, [True]*3]), b_mood=torch.tensor([[0, 0, 0]]*2))
    counts = collect_passages(trainer, buf)
    assert counts[0] == [0, 1, 0, 0]
    assert trainer.entry_depth.tolist() == [-1, -1, -1]


def test_prioritize_evidence_from_completed_starts():
    window = dict(complete_by_style=[128]*8, clears=[0]*8, from_boot=[0]*8, passed=[200, 100, 10])
    assert entrance_plateau([window, window])
    assert not entrance_plateau([window])
    for improving in (dict(passed=[200, 100, 32]), dict(complete_by_style=[127]*8), dict(clears=[1]*8),
                      dict(from_boot=[1]*8)):
        assert not entrance_plateau([window, window | improving])
    record = dict(enrolled=[64]*8, ended=[61]*8, clears=[[4]]*8)
    assert opening_regressed(record)
    assert not opening_regressed(record | dict(ended=[30]*8))


def test_matched_style_guard_requires_exposure_and_direction():
    def rates(attack, avoid, n):
        return {'attacker': dict(kills=attack, seen=n), 'low-attacker': dict(kills=avoid, seen=n)}
    assert combat_difference(rates(0, 0, 0)) == 'collecting encounters'
    assert combat_difference(rates(450, 450, 1000)).startswith('attacker advantage below')
    assert combat_difference(rates(700, 300, 1000)).startswith('attacker advantage above')
    assert combat_difference(rates(250, 200, 500)) == 'inconclusive'


def test_stage_progress_uses_full_clean_entrance_episodes_and_carries_across_rollouts():
    from kage_practice_monitor import stage_progress_table

    trainer = SimpleNamespace(N=3, dev='cpu', focus=7)
    def batch(start, done, gain):
        return SimpleNamespace(b_start=torch.tensor([start]), b_route_source=torch.tensor([[7, 7, 105]]),
                               b_done=torch.tensor([done]), b_slvl=torch.tensor([[7, 7, 105]]),
                               b_mood=torch.tensor([[5, 5, 5]]), stage_gains=torch.tensor([gain]))
    assert sum(stage_progress_table(trainer, batch([True, False, True], [False]*3, [.40, .8, .9]))[5]) == 0
    assert stage_progress_table(trainer, batch([False]*3, [True]*3, [.10, .1, .1]))[5] == [0, 0, 1, 0, 0]
    trainer.focus = 8
    assert not sum(stage_progress_table(trainer, batch([False]*3, [True]*3, [1., 1., 1.]))[5])


def test_one_stuck_style_can_trigger_search_while_other_styles_clear():
    from kage_practice_monitor import stuck_styles

    window = dict(complete_by_style=[140]*8, clears=[1]*7+[0], from_boot=[3]*7+[0],
                  passed_by_style=[[90, 30, 10, 0] for _ in range(8)])
    assert stuck_styles([window, window]) == [7]
    improved = dict(window, passed_by_style=window['passed_by_style'][:-1]+[[90, 60, 10, 0]])
    assert stuck_styles([window, improved]) == []
    assert stuck_styles([window, dict(window, complete_by_style=[40]*8)]) == []


def test_small_batches_accumulate_disjoint_evidence_before_search():
    from kage_practice_monitor import pool_entrance_counts, stuck_styles

    partial = dict(complete_by_style=[64]*8, attempts=[65]*8, clears=[1]*7+[0],
                   from_boot=[0]*8, passed_by_style=[[40, 20, 5, 0]]*8)
    first = pool_entrance_counts(None, partial)
    full = pool_entrance_counts(first, partial)
    assert first['attempts'].tolist() == [65]*8
    assert full['passed_by_style'][7].tolist() == [80, 40, 10, 0]
    assert stuck_styles([full, first]) == []
    assert stuck_styles([full, pool_entrance_counts(first, partial)]) == [7]
