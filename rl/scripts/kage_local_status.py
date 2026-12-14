"""Summarise local Kage arms: speed, power-on depth per style, entrance clear rate per stage.

usage: kage_local_status.py [ROWS] RUN_DIR...   (ROWS = recent power-on rows to pool, default 60)
"""
import json
import sys
from pathlib import Path

import numpy as np

args = sys.argv[1:]
rows = int(args.pop(0)) if args and args[0].isdigit() else 60
for run in map(Path, args):
    t = run / 'training'
    print(f'=== {run.name}')
    metrics = [json.loads(line) for line in (t / 'metrics.jsonl').read_text().splitlines()[-5:]] \
        if (t / 'metrics.jsonl').exists() else []
    if metrics:
        m = metrics[-1]
        print(f"it {m['it']} decisions {m['decisions']:,} sps {np.mean([x['sps'] for x in metrics]):.0f} "
              f"ent {m['ent']:.2f} kl {m['kl']:.4f} reward/dec {m['reward_mean']:.5f} "
              f"teacher_loss {m.get('route_teacher_loss')}")
    p = t / 'power-on.jsonl'
    if not p.exists():
        continue
    recent = [json.loads(line) for line in p.read_text().splitlines()[-rows:]]
    styles = recent[-1]['styles']
    trans = np.sum([r['power_on_transitions'] for r in recent], axis=0)  # [8, 15] entries into stage s
    ends = np.sum([r['power_on_ends'] for r in recent], axis=0)
    wins = np.sum([r['power_on_wins'] for r in recent], axis=0)
    print(f"power-on (last {len(recent)} rollouts, {recent[0]['decisions']:,}..{recent[-1]['decisions']:,}): "
          'games ended / reached stage 2..15 / wins')
    for i, s in enumerate(styles):
        print(f'  {s:13s} ended {ends[i]:6d} reach ' + ' '.join(f'{v:5d}' for v in trans[i, 1:]) + f' wins {wins[i]}')
    with_entr = [r for r in recent if 'entrance_attempts' in r]
    if with_entr:
        att = np.sum([r['entrance_attempts'] for r in with_entr], axis=0)
        clr = np.sum([r['entrance_clears'] for r in with_entr], axis=0)
        print('  entrance practice clear % by stage (all styles; attempts):')
        tot_a, tot_c = att.sum(0), clr.sum(0)
        print('   ' + ' '.join(f'S{s+1}:{100*tot_c[s]/max(1,tot_a[s]):.0f}%({tot_a[s]})' for s in range(15)))
        rr = [r for r in recent if 'route_attempts' in r]
        if rr:
            ra, rc = np.sum([r['route_attempts'] for r in rr], 0), np.sum([r['route_clears'] for r in rr], 0)
            print('  mid-stage route-start clear % by stage (attempts):')
            print('   ' + ' '.join(f'S{s+1}:{100*rc[s]/max(1,ra[s]):.0f}%({ra[s]})' for s in range(1, 15)))
        rs_ = [r for r in recent if 'route_attempts_style' in r]
        if rs_:
            ea = att + np.sum([r['route_attempts_style'] for r in rs_], 0)
            ec = clr + np.sum([r['route_clears_style'] for r in rs_], 0)
            print('  clear % by style x stage (entrance + mid-stage starts; . = no tries):')
            print('   ' + ' ' * 13 + ''.join(f'{"S" + str(s + 1):>5s}' for s in range(15)) + '  clr-dec')
            dec = np.sum([r['route_clear_decisions_style'] for r in rs_], 0)
            rc = np.sum([r['route_clears_style'] for r in rs_], 0).sum(1)
            for i, sname in enumerate(styles):
                cells = ''.join(f'{100 * ec[i, s] / ea[i, s]:5.0f}' if ea[i, s] else '    .' for s in range(15))
                print(f'   {sname:13s}{cells}  {dec[i] / max(1, rc[i]):7.0f}')
        print('  per style mean entrance clear % over stages with attempts:')
        rate = np.where(att > 0, clr / np.maximum(att, 1), np.nan)
        print('   ' + ' '.join(f'{s}:{100*np.nanmean(rate[i]):.0f}%' for i, s in enumerate(styles)))
