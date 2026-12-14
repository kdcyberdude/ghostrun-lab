#!/usr/bin/env python3
"""Unified 9-Game Full-Game Play-Style Diversity Auditor (CPU).

Audits either:
  A) Stage 1 route files (`--routes-dir` with `<style>/route.npz` or `route_windows.npz`), OR
  B) A trained 8-style pixel checkpoint (`--ckpt` via power-on rollouts on CPU)

Computes witness-verified factors from rl/game_styles.py across all 8 styles,
prints the full contrast table, verifies opposite-pair separation and #1 rankings,
and writes a machine-readable JSON audit report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'rl'))

from rl import game_styles as GS  # noqa: E402
from rl import rlenv  # noqa: E402


def summarize_episode_factors(slug: str, acc: Dict[str, float], end_info: dict) -> Dict[str, float]:
    live = max(acc.get('live', 0.0), 1.0)
    out = dict(end_info)
    out.update({k: float(v) for k, v in acc.items()})
    # Derived normalized rates matching STYLE_SIGNATURE
    if slug == 'kage':
        out['gear_mean'] = acc.get('gear', 0.0) / live
    elif slug == 'smb':
        out['power_mean'] = acc.get('power', 0.0) / live
        out['run_frac'] = acc.get('run_time', 0.0) / live
    elif slug == 'finalmission':
        out['upper_frac'] = acc.get('upper_time', 0.0) / live
        out['left_frac'] = acc.get('left_time', 0.0) / live
    elif slug == 'adventureisland':
        out['vitality_mean'] = acc.get('vitality', 0.0) / live
        out['air_frac'] = acc.get('air_time', 0.0) / live
    elif slug == 'bomberman':
        out['near_enemy_frac'] = acc.get('time_near_enemies', 0.0) / live
    elif slug == 'chipndale':
        out['still_frac'] = acc.get('still_time', 0.0) / live
    elif slug == 'superc':
        out['special_weapon_frac'] = acc.get('special_weapon_time', 0.0) / live
        out['prone_frac'] = acc.get('prone_time', 0.0) / live
        out['score'] = acc.get('score_d', 0.0)
    elif slug == 'supertank':
        out['near_base_frac'] = acc.get('steps_near_base', 0.0) / live
        out['up_field_frac'] = acc.get('steps_up_field', 0.0) / live
        tot_k = acc.get('kills_basic', 0.0) + acc.get('kills_strong', 0.0)
        out['shots_per_kill'] = acc.get('shots_fired', 0.0) / max(tot_k, 1.0)
    elif slug == 'tinytoon':
        out['run_frac'] = acc.get('run_steps', 0.0) / live
        out['air_frac'] = acc.get('air_steps', 0.0) / live
        out['helper_frac'] = acc.get('helper_steps', 0.0) / live
    elif slug == 'snowbros':
        out['near_enemy_frac'] = acc.get('near_enemy_time', 0.0) / live
        out['potion_frac'] = acc.get('potion_time', 0.0) / live
        out['upper_frac'] = acc.get('upper_time', 0.0) / live
    return out


def replay_route(slug: str, mood_idx: int, actions: np.ndarray, max_steps: int = 100000) -> Dict[str, float]:
    scorer = GS.GameStyleScorer(slug, count=1, device='cpu', gamma=0.995)
    env = rlenv.RlEnv(
        {slug: 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
        pictures=False, lib_path=ROOT / 'rl' / 'build' / 'librlenv_cpu.so',
    )
    env.bind_ram(scorer.ram_addrs)
    env.start()

    before = env.ram.clone()
    mood_t = torch.tensor([mood_idx], dtype=torch.long)
    acc: Dict[str, float] = {}
    max_lvl = 0
    won = False
    end_reason = 'trunc'
    total_ret = 0.0
    steps = 0

    for a in actions[:max_steps]:
        env.actions[0] = int(a)
        env.step()
        steps += 1
        total_ret += float(env.reward[0].item())
        ev = int(env.events[0].item())
        done = env.done.clone()
        mile = torch.tensor([bool((ev & 2) or (ev & 8))], dtype=torch.bool)
        if ev & 8:
            won = True
        after = env.ram.clone()
        _, fac = scorer.step(before, after, done, mile, mood_t)
        for k, v in fac.items():
            acc[k] = acc.get(k, 0.0) + float(v[0].item())
        before = after
        if bool(done[0].item()):
            inf = env.info[0].numpy()
            end_reason = rlenv.END_NAMES.get(int(inf[2]), str(int(inf[2])))
            max_lvl = max(max_lvl, int(inf[4]))
            won = won or (end_reason == 'won')
            break

    return summarize_episode_factors(slug, acc, {
        'style': GS.GAME_STYLES[slug][mood_idx],
        'won': float(won),
        'end_reason': end_reason,
        'max_level': float(max_lvl),
        'decisions': float(steps),
        'return': float(total_ret),
    })


def evaluate_audit(slug: str, rows: Dict[str, Dict[str, float]]) -> dict:
    styles = GS.GAME_STYLES[slug]
    sig = GS.STYLE_SIGNATURE[slug]
    ranks = {}
    n_rank1 = 0
    for s in styles:
        if s not in rows:
            continue
        metric, direction = sig[s]
        vals = [(name, rows[name].get(metric, 0.0)) for name in styles if name in rows]
        vals.sort(key=lambda kv: kv[1], reverse=(direction == 'max'))
        rank = next(i + 1 for i, (name, _) in enumerate(vals) if name == s)
        ranks[s] = {
            'metric': metric,
            'direction': direction,
            'value': rows[s].get(metric, 0.0),
            'rank': rank,
            'best_style': vals[0][0],
            'best_value': vals[0][1],
            'worst_value': vals[-1][1],
        }
        if rank == 1:
            n_rank1 += 1

    pair_checks = []
    for hi, lo, metric in GS.OPPOSITE_PAIRS[slug]:
        if hi in rows and lo in rows:
            vh = float(rows[hi].get(metric, 0.0))
            vl = float(rows[lo].get(metric, 0.0))
            ratio = (vh / vl) if vl > 1e-6 else (float('inf') if vh > 0 else 1.0)
            pair_checks.append({
                'high_style': hi, 'low_style': lo, 'metric': metric,
                'high_val': vh, 'low_val': vl, 'ratio': ratio, 'separated': vh > vl,
            })

    return {
        'game': slug,
        'styles_audited': len(rows),
        'rank1_count': n_rank1,
        'ranks': ranks,
        'opposite_pairs': pair_checks,
        'rows': rows,
    }


def print_audit(report: dict):
    slug = report['game']
    print(f"\n=== DIVERSITY AUDIT: {slug} ({report['rank1_count']}/{report['styles_audited']} styles #1 on signature) ===")
    for s, info in report['ranks'].items():
        r = report['rows'][s]
        print(
            f"  {s:14s} | won={int(r.get('won',0))} decs={int(r.get('decisions',0)):6d} "
            f"| {info['metric']:20s} ({info['direction']}) = {info['value']:8.3f} "
            f"[rank #{info['rank']}; best={info['best_style']}:{info['best_value']:.3f}]"
        )
    print("  Opposite-pair contrast:")
    for p in report['opposite_pairs']:
        rat = 'inf' if not np.isfinite(p['ratio']) else f"{p['ratio']:.2f}x"
        print(f"    {p['high_style']:14s} vs {p['low_style']:14s} on {p['metric']:18s}: {p['high_val']:.3f} vs {p['low_val']:.3f} ({rat})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True, choices=GS.DEDICATED_9)
    ap.add_argument('--routes-dir', type=Path, required=True)
    ap.add_argument('--out-json', type=Path, default=None)
    args = ap.parse_args()

    styles = GS.GAME_STYLES[args.game]
    rows = {}
    for idx, s in enumerate(styles):
        p = None
        for cand in (
            args.routes_dir / s / 'full_win_route.npz',
            args.routes_dir / s / 'route.npz',
            args.routes_dir / f'{s}.npz',
        ):
            if cand.exists():
                p = cand
                break
        if p is None:
            continue
        data = np.load(p, allow_pickle=True)
        for key in ('buttons', 'actions', 'moves'):
            if key in data:
                acts = data[key]
                break
        else:
            raise KeyError(f'{p}: no buttons/actions/moves key in {list(data.keys())}')
        rows[s] = replay_route(args.game, idx, acts)

    report = evaluate_audit(args.game, rows)
    print_audit(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + '\n')
        print(f'Wrote {args.out_json}')


if __name__ == '__main__':
    main()
