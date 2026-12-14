"""Check consecutive logged training samples and request a bounded search on a stage plateau."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def assess(rows, minimum_decisions):
    if minimum_decisions <= 0:
        raise ValueError('minimum_decisions must be positive')
    samples = {r['decisions']: r for r in rows}
    ordered = [samples[d] for d in sorted(samples)]
    if not ordered:
        return dict(status='waiting')
    last = ordered[-1]
    start = next((i for i in reversed(range(len(ordered))) if
                  last['decisions'] - ordered[i]['decisions'] >= minimum_decisions), None)
    window = ordered[start or 0:]
    keys = ('reward_mean', 'gnorm', 'pg', 'v', 'sps')
    if not all(math.isfinite(r[k]) for r in window for k in keys):
        return dict(status='nonfinite', decisions=last['decisions'])
    depth = [r['coverage']['ever_levels'] for r in window]
    report = dict(decisions=last['decisions'], window_decisions=last['decisions']-window[0]['decisions'],
                  stages_reached=depth[-1], sampled_positive=sum(r['task_events']['positive'] for r in window),
                  medians={k: median(r[k] for r in window) for k in keys})
    report['status'] = ('collecting' if start is None else
                        'search' if min(depth) == max(depth) else 'progress')
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log', type=Path)
    ap.add_argument('--minimum-decisions', type=int, default=5_000_000)
    args = ap.parse_args()
    rows = []
    for line in args.log.read_text().splitlines():
        payload = line if line.startswith('{') else line.partition('] ')[2]
        if payload.startswith('{'):
            try:
                row = json.loads(payload)
            except json.JSONDecodeError:
                continue  # the reporter can still be writing the last line
            if isinstance(row, dict) and row.get('coverage') and 'task_events' in row:
                rows.append(row)
    print(json.dumps(assess(rows, args.minimum_decisions)))
