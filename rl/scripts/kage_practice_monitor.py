"""Evidence for revising a Kage curriculum trial, counted on live training episodes."""


def opening_regressed(record):
    # Even if every unfinished enrolled episode subsequently clears Stage 1,
    # the cohort cannot recover half the opening clears (reference was ~83%).
    enrolled, ended = sum(record['enrolled']), sum(record['ended'])
    cleared = sum(style[0] for style in record['clears'])
    return min(record['enrolled']) >= 64 and (cleared + enrolled - ended) * 2 < enrolled


def entrance_plateau(windows):
    """Two disjoint samples; preserve a trial that is getting farther inside Stage 2."""
    if len(windows) < 2:
        return False
    old, new = windows[-2:]
    if any(min(w['complete_by_style']) < 128 or sum(w['clears']) or sum(w['from_boot'])
           for w in (old, new)):
        return False
    old_n, new_n = sum(old['complete_by_style']), sum(new['complete_by_style'])
    return all(b / new_n <= a / old_n + .02 for a, b in zip(old['passed'], new['passed']))


def collect_passages(trainer, b):
    """Follow exact-entrance episodes observed from reset. Count each landmark once per ending."""
    import torch
    if not hasattr(trainer, 'entry_depth'):
        trainer.entry_depth = torch.full((trainer.N,), -1, dtype=torch.int8, device=trainer.dev)
    state = trainer.entry_depth
    ram = b.b_ram[:-1]
    x = (ram[..., 0x22].int() + 256 * ram[..., 0x23].int()) // 16
    y = (ram[..., 0x24].int() + 256 * ram[..., 0x25].int()) // 16
    live = (ram[..., 0x40] == 1) & (b.b_route_source == 1)
    # Landmarks on the verified camera trace: beyond the gap, in the shaft, near its top.
    depth = ((x >= 3008) & (y >= 240) & (y <= 512)).to(torch.int8)
    depth += ((x >= 3296) & (y >= 240) & (y <= 448)).to(torch.int8)
    depth += ((x >= 3296) & (y >= 240) & (y <= 288)).to(torch.int8)
    results = torch.empty_like(depth)
    for t in range(len(depth)):
        state = torch.where(b.b_start[t], torch.where(b.b_route_source[t] == 1, 0, -1).to(state.dtype), state)
        state = torch.where(live[t] & (state >= 0), torch.maximum(state, depth[t]), state)
        results[t] = state
        state = state.masked_fill(b.b_done[t], -1)
    trainer.entry_depth = state
    valid = b.b_done & (b.b_slvl == 1) & (results >= 0)
    table = (4 * b.b_mood[valid] + results[valid]).bincount(minlength=32).reshape(8, 4)
    return table.tolist()


def combat_difference(rates):
    """Conservative interval for the difference in optional kills among exposed opening clears."""
    import math
    intervals = []
    for name in ('attacker', 'low-attacker'):
        seen = rates[name]['seen']
        if seen < 128:
            return 'collecting encounters'
        p = rates[name]['kills'] / seen
        # Two Wilson intervals at 97.5% give >=95% simultaneous nominal coverage.
        z = 2.242
        center, denom = p + z*z/(2*seen), 1 + z*z/seen
        radius = z * math.sqrt(p*(1-p)/seen + z*z/(4*seen*seen))
        intervals.append(((center-radius)/denom, (center+radius)/denom))
    low, high = intervals[0][0] - intervals[1][1], intervals[0][1] - intervals[1][0]
    if high < .10:
        return 'attacker advantage below 10 percentage points'
    if low > .10:
        return 'attacker advantage above 10 percentage points'
    return 'inconclusive'


def stage_progress_table(trainer, b):
    """Furthest native route/boss gain accumulated since a witnessed, unassisted entrance reset."""
    import torch
    stage = trainer.focus
    if getattr(trainer, 'gain_stage', None) != stage:
        trainer.gain_stage = stage
        trainer.entrance_gain = torch.full((trainer.N,), -1., device=trainer.dev)
    gain = trainer.entrance_gain
    ends = torch.empty_like(b.stage_gains)
    for t, delta in enumerate(b.stage_gains):
        gain = torch.where(b.b_start[t], torch.where(b.b_route_source[t] == stage, 0., -1.), gain)
        gain = torch.where((gain >= 0) & (b.b_route_source[t] == stage), gain + delta, gain)
        ends[t] = gain
        gain = gain.masked_fill(b.b_done[t], -1.)
    trainer.entrance_gain = gain
    valid = b.b_done & (b.b_slvl == stage) & (ends >= 0)
    buckets = torch.bucketize(ends[valid], ends.new_tensor([.25, .5, .75, .95]), right=True)
    return (5 * b.b_mood[valid] + buckets).bincount(minlength=40).reshape(8, 5).tolist()


def stuck_styles(windows):
    """A strong style must not hide another style's failure to advance."""
    if len(windows) != 2:
        return []
    old, new = windows
    stalled = []
    for style in range(8):
        a, b = old['complete_by_style'][style], new['complete_by_style'][style]
        if min(a, b) < 128 or any(w['clears'][style] or w['from_boot'][style] for w in windows):
            continue
        if all(y / b <= x / a + .02 for x, y in zip(old['passed_by_style'][style], new['passed_by_style'][style])):
            stalled.append(style)
    return stalled


def pool_entrance_counts(previous, window):
    """Collect disjoint entrance samples across reporting intervals, including small CPU batches."""
    import numpy as np
    keys = ('complete_by_style', 'attempts', 'clears', 'from_boot', 'passed_by_style')
    pooled = {key: np.asarray(window[key]) for key in keys}
    if previous is not None:
        for key in keys:
            pooled[key] = pooled[key] + previous[key]
    return pooled
