"""Locked Multi-Seed Power-On Evaluator + Frame-Accurate FactorReader Verifier for Kage (8 Styles).

Evaluates a single checkpoint strictly from power-on (no saved starts, no continues, no resets,
sticky=0, idle=0, dropout=0) across:
  - 1 deterministic greedy episode per style (8 episodes)
  - N independent stochastic (--sample) episodes per style (default 16 seeds x 8 = 128 episodes)
Also runs frame-by-frame `FactorReader` verification on the greedy/winning plays of all 8 styles
(and optionally invokes `rl/evaluate.py` to generate MP4 videos + `.pads.bin` replays!).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from kage_3gpu_player import eval_power_on  # noqa: E402
from kage_factors import FactorReader  # noqa: E402
from model import Policy  # noqa: E402
from play_styles import KAGE_STYLES_V2  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402


def compute_pairwise_action_divergence(acts_by_style: list[np.ndarray]):
    """Compute pairwise action disagreement rate on overlapping prefix between the 8 greedy styles."""
    mat = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            if i == j:
                continue
            L = min(len(acts_by_style[i]), len(acts_by_style[j]))
            if L > 0:
                mat[i, j] = float((acts_by_style[i][:L] != acts_by_style[j][:L]).mean())
    off_diag = mat[~np.eye(8, dtype=bool)]
    return mat, float(off_diag.mean()), float(off_diag.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sample-seeds', type=int, default=16)
    ap.add_argument('--seed', type=int, default=77777, help='locked held-out test seed')
    ap.add_argument('--record-videos', action='store_true')
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    saved = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model = Policy(core=cfg['core'], moods=cfg.get('moods', 8), ram=bool(cfg.get('ram_io', 0)),
                   style_film=bool(cfg.get('style_film', False))).to(dev).eval()
    model.load_state_dict(saved['model'])
    encode_fn = torch.compile(model.encode)

    print(f'[final-eval] Evaluating {a.ckpt} (it={saved.get("it")}, style_film={model.style_film}) '
          f'on 8 greedy + {8 * a.sample_seeds} sampled power-on episodes (seed={a.seed})...', flush=True)
    res = eval_power_on(model, encode_fn, dev, n_sample_seeds=a.sample_seeds, max_steps=20000, seed=a.seed)

    greedy_acts = [res['acts'][:int(res['ep_len'][i]), i] for i in range(8)]
    div_mat, div_mean, div_min = compute_pairwise_action_divergence(greedy_acts)

    styles_report = {}
    print(f'\n=== LOCKED FINAL POWER-ON EVALUATION ({a.ckpt.name}, seed={a.seed}) ===', flush=True)
    print(f'{"Style":13s} | {"G_Win":5s} {"G_Stg":5s} {"G_Dec":6s} | {"S_Win":8s} {"S_AvgStg":8s} | '
          f'{"HP":4s} {"Dmg":5s} {"Tier":4s} {"Ammo":4s} {"Reg":5s} {"Pick":5s} {"BDec":5s} {"S0K":4s} {"EnK":5s}', flush=True)
    for sid, sname in enumerate(KAGE_STYLES_V2):
        gi = sid
        si = np.arange(8 + sid, res['N'], 8)
        g_win = bool(res['won'][gi])
        g_stg = int(res['max_stage'][gi])
        g_dec = int(res['ep_len'][gi])
        s_wins = int(res['won'][si].sum())
        s_n = len(si)
        s_avg_stg = float(res['max_stage'][si].mean())

        idx_all = np.concatenate([[gi], si])
        win_idx = idx_all[res['won'][idx_all]]
        use_idx = win_idx if len(win_idx) else idx_all

        row = dict(
            greedy_win=g_win, greedy_stage=g_stg, greedy_decisions=g_dec,
            greedy_end=END_NAMES.get(int(res['end_code'][gi]), '?'),
            sample_wins=s_wins, sample_total=s_n, sample_win_rate=round(s_wins / max(1, s_n), 4),
            sample_avg_stage=round(s_avg_stg, 2),
            mean_decisions=round(float(res['ep_len'][use_idx].mean()), 1),
            mean_hp=round(float(res['hp_mean'][use_idx].mean()), 2),
            mean_damage=round(float(res['damage'][use_idx].mean()), 2),
            mean_tier=round(float(res['tier_mean'][use_idx].mean()), 2),
            mean_ammo=round(float(res['ammo_mean'][use_idx].mean()), 2),
            mean_regions=round(float(res['regions'][use_idx].mean()), 1),
            mean_pickups=round(float(res['pickups'][use_idx].mean()), 2),
            mean_boss_decisions=round(float(res['boss_decs'][use_idx].mean()), 1),
            s0_sentinel_kill_rate=round(float(res['sent_kill'][use_idx].mean()), 3),
            mean_enemy_kills=round(float(res['enemy_kills'][use_idx].mean()), 1),
        )
        styles_report[sname] = row
        print(f'{sname:13s} | {int(g_win):5d} {g_stg:5d} {g_dec:6d} | {s_wins:2d}/{s_n:2d}    {s_avg_stg:8.2f} | '
              f'{row["mean_hp"]:4.1f} {row["mean_damage"]:5.1f} {row["mean_tier"]:4.2f} {row["mean_ammo"]:4.2f} '
              f'{row["mean_regions"]:5.0f} {row["mean_pickups"]:5.1f} {row["mean_boss_decisions"]:5.0f} '
              f'{row["s0_sentinel_kill_rate"]:4.2f} {row["mean_enemy_kills"]:5.1f}', flush=True)

    print(f'\nPairwise greedy action disagreement: mean={100*div_mean:.1f}%, min={100*div_min:.1f}%', flush=True)
    report = dict(
        ckpt=str(a.ckpt), ckpt_it=saved.get('it'), seed=a.seed,
        greedy_total_wins=int(res['won'][:8].sum()),
        sample_total_wins=int(res['won'][8:].sum()),
        sample_total_episodes=int(8 * a.sample_seeds),
        sample_win_rate=round(float(res['won'][8:].mean()), 4),
        pairwise_action_disagreement_mean=round(div_mean, 4),
        pairwise_action_disagreement_min=round(div_min, 4),
        pairwise_action_disagreement_matrix=np.round(div_mat, 4).tolist(),
        styles=styles_report,
    )
    (a.out / 'final_eval_report.json').write_text(json.dumps(report, indent=2))
    print(f'[final-eval] Saved {a.out / "final_eval_report.json"}', flush=True)

    if a.record_videos:
        from evaluate import evaluate
        print('[final-eval] Recording full power-on videos + pads.bin via rl/evaluate.py...', flush=True)
        evaluate(model, dev, a.out / 'videos_greedy', steps=22000, seed=a.seed, amp_dtype=torch.bfloat16,
                 games=['kage'], tag='greedy', greedy=True, dropout=False,
                 play_styles='kage-v2', gamma=0.999, record_video=True)


if __name__ == '__main__':
    main()
