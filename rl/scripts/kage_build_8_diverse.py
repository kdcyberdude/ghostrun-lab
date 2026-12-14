"""Build 8 genuinely diverse, sharp, CPU-verified power-on -> won=True full-game routes into diverse_routes/.

Improvements over v1 kage_style_routes.py:
- Dedicated style-specific search tuning (sharp separation on pace, HP/damage, tier+ammo, regions,
  pickups, boss speed, Stage 0 sentinel kill + enemy kills, and low-attacker bypass).
- Generous per-stage timeouts (420s for S5/S12/S14/S15, 210s for others) so chaining completes cleanly
  through all 15 stages -> won=True!
- Per-stage caching (stage_XX_sols.npz + stage_XX_end.npz) for instant resume.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from kage_gpu_search import RAM_OFFSET, solve_stage  # noqa: E402
from kage_route_windows import build_windows  # noqa: E402
from kage_style_routes import (BOSS_STAGES, BOX_STAGES, STAGE_MAX_STEPS,  # noqa: E402
                               evaluate_route_factors_cpu, get_boot_state)
from play_styles import KAGE_STYLES_V2  # noqa: E402
import slots as slotlib  # noqa: E402


def sharp_score(style, stage, m):
    hp = m['hp']
    dmg = m['damage']
    decs = m['decisions']
    tier = m['tier']
    ammo = m['ammo']
    pickups = m['pickups']
    regions = m['regions']
    bdec = m['boss_decisions']
    skill = m['sentinel_kill']
    ekill = m['enemy_kills']
    hp_guard = 0.0 if stage == 14 else (1.5 * min(hp, 12) / 12.0)
    # Never starve HP right before a boss stage (or drop to 1-2 HP mid-run)
    if stage < 14:
        min_safe_hp = 6 if (stage + 1) in BOSS_STAGES else 3
        if hp < min_safe_hp:
            return -1000.0 + hp + 0.01 * regions

    if style == 'fast':
        return -decs / 40.0 + 0.3 * hp_guard
    if style == 'careful':
        return 5.0 * (hp / 16.0) - 1.2 * dmg + 1.5 * hp_guard
    if style == 'equipped':
        return 10.0 * tier + 0.8 * min(ammo, 20) + 2.0 * pickups + hp_guard
    if style == 'explorer':
        return 0.5 * regions + 0.5 * pickups + hp_guard
    if style == 'collector':
        return 10.0 * pickups + 2.0 * tier + 0.3 * min(ammo, 20) + hp_guard
    if style == 'boss':
        if stage in BOSS_STAGES:
            return -bdec / 20.0 + 3.0 * (hp / 16.0) + 2.0 * tier
        return 3.0 * (hp / 16.0) + 3.0 * tier + 0.3 * min(ammo, 20) - decs / 250.0
    if style == 'attacker':
        return 25.0 * skill + 4.0 * ekill + hp_guard - decs / 500.0
    if style == 'low-attacker':
        return -30.0 * skill - 4.0 * ekill + 3.0 * (hp / 16.0) + hp_guard
    return hp_guard - decs / 500.0


def build_one(style, out_dir: Path, envs=20, archive=25000, seed=1, device='cpu'):
    sdir = out_dir / style
    sdir.mkdir(parents=True, exist_ok=True)
    final_p = sdir / 'full_win_route.npz'
    if final_p.exists():
        print(f'[div:{style}] Already complete: {final_p}', flush=True)
        build_windows(final_p, stride=500, window_len=1100, force=False)
        return

    boot = get_boot_state()
    cur = boot
    all_btns = []
    entries = [boot]
    entry_steps = [0]
    t_all = time.time()

    for stg in range(15):
        sol_c = sdir / f'stage_{stg:02d}_sols.npz'
        end_c = sdir / f'stage_{stg:02d}_end.npz'
        if sol_c.exists() and (stg == 14 or end_c.exists()):
            with np.load(sol_c, allow_pickle=False) as d:
                b0 = d['btns_0'].astype(np.int16)
            all_btns.append(b0)
            if stg < 14:
                with np.load(end_c, allow_pickle=False) as d:
                    cur = {k: d[k].copy() for k in slotlib.FIELDS}
                entries.append(cur)
                entry_steps.append(sum(len(b) for b in all_btns))
            print(f'[div:{style}] Resumed S{stg+1}/15 ({len(b0)} decs)', flush=True)
            continue

        hp_in = int(cur['mem'][0, RAM_OFFSET + 0x6F0])
        tier_in = int((cur['mem'][0, RAM_OFFSET + 0x680] >> 2) & 3)
        print(f'[div:{style}] === Stage {stg+1}/15 (in HP={hp_in}, tier={tier_in}) ===', flush=True)

        want_sent = 1 if (stg == 0 and style == 'attacker') else (0 if (stg == 0 and style == 'low-attacker') else None)
        min_pick = (2 if (stg == 0 and style == 'collector')
                    else (1 if (stg in BOX_STAGES and style == 'collector')
                          else (1 if (stg == 0 and style == 'equipped') else 0)))
        min_hp = 10 if (stg < 14 and style == 'careful') else 1
        min_tier = (2 if tier_in >= 2 else 1) if (style == 'equipped' and stg < 14) else 0
        sec = 360 if stg == 14 else (300 if stg in (4, 11, 13) else 150)
        max_st = int(STAGE_MAX_STEPS[stg] * (0.90 if (style == 'fast' and stg != 4) else (1.15 if style in ('explorer', 'collector') else 1.0)))

        attempts = [
            dict(min_hp=min_hp, min_pickups=min_pick, min_tier=min_tier, want_sentinel_kill=want_sent, sec=sec, st=style, mst=max_st),
            dict(min_hp=1, min_pickups=0, min_tier=0, want_sentinel_kill=want_sent, sec=300, st=('win15' if stg == 14 else 'base'), mst=max(max_st, STAGE_MAX_STEPS[stg] + 400)),
            dict(min_hp=1, min_pickups=0, min_tier=0, want_sentinel_kill=None, sec=360, st='win15' if stg == 14 else 'base', mst=STAGE_MAX_STEPS[stg] + 800),
        ]
        # Optional guide_buttons from base_stages/stage_XX.npz on S5..S15
        g_btns, g_prog, g_xy = None, None, None
        if stg >= 4:
            suffix = '_tier0' if (stg == 4 and tier_in == 0 and (REPO / 'runs/rl/kage-3gpu/base_stages/stage_04_tier0.npz').exists()) else ''
            bp = REPO / f'runs/rl/kage-3gpu/base_stages/stage_{stg:02d}{suffix}.npz'
            pp = REPO / f'runs/rl/kage-3gpu/base_stages/stage_{stg:02d}{suffix}_prog.npy'
            xp = REPO / f'runs/rl/kage-3gpu/base_stages/stage_{stg:02d}{suffix}_xy.npy'
            if bp.exists():
                with np.load(bp, allow_pickle=False) as bd:
                    g_btns = bd['buttons'].astype(np.int16)
            if pp.exists():
                g_prog = np.load(pp).astype(np.float32)
            if xp.exists():
                g_xy = np.load(xp).astype(np.float32)

        sols = []
        for ai, kw in enumerate(attempts):
            sols = solve_stage(
                cur, start_stage=stg, target_stage=stg + 1,
                seconds=kw['sec'], envs=envs, archive=archive,
                seed=seed * 100 + stg * 11 + ai,
                style=kw['st'], max_stage_steps=kw['mst'],
                min_hp=kw['min_hp'], min_pickups=kw['min_pickups'], min_tier=kw['min_tier'],
                want_sentinel_kill=kw['want_sentinel_kill'],
                device=device, guide_buttons=g_btns, guide_prog=g_prog, guide_xy=g_xy,
            )
            if sols:
                break
            print(f'[div:{style}] S{stg+1} attempt {ai} got 0 sols, relaxing...', flush=True)

        if not sols:
            raise RuntimeError(f'[div:{style}] Failed Stage {stg+1}!')

        ranked = sorted(sols, key=lambda x: sharp_score(style, stg, x[2]), reverse=True)
        b0, end0, m0 = ranked[0]
        print(f'[div:{style}] S{stg+1} SELECTED best of {len(ranked)}: {m0}', flush=True)
        np.savez_compressed(
            sol_c, **{f'start_{k}': v for k, v in cur.items()},
            n_sols=len(ranked), **{f'btns_{i}': r[0] for i, r in enumerate(ranked)},
            metrics=json.dumps([r[2] for r in ranked]),
        )
        all_btns.append(b0)
        if stg < 14:
            np.savez_compressed(end_c, **end0)
            cur = end0
            entries.append(end0)
            entry_steps.append(sum(len(b) for b in all_btns))

    full_btns = np.concatenate(all_btns).astype(np.int16)
    full_btns, summary = evaluate_route_factors_cpu(boot, full_btns)
    assert summary['won'] and summary['stages_cleared'] == 15, f'[div:{style}] Verify failed: {summary}'
    summary['style'] = style
    summary['build_seconds'] = round(time.time() - t_all, 1)
    np.savez_compressed(
        final_p, buttons=full_btns, entry_steps=np.asarray(entry_steps, dtype=np.int64),
        **{f'entry_{k}': np.concatenate([e[k] for e in entries], axis=0) for k in slotlib.FIELDS},
        **{f'boot_{k}': v for k, v in boot.items()},
        meta=json.dumps(summary),
    )
    (sdir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'[div:{style}] === COMPLETE 15/15 WIN VERIFIED in {summary["build_seconds"]}s! ===', flush=True)
    print(f'[div:{style}] decs={summary["total_decisions"]} hp={summary["mean_hp"]:.1f} dmg={summary["total_damage"]:.0f} '
          f'tier={summary["mean_tier"]:.2f} ammo={summary["mean_ammo"]:.1f} reg={summary["total_regions"]:.0f} '
          f'pickups={summary["total_pickups"]:.0f} boss_decs={summary["total_boss_decisions"]:.0f} '
          f's0_kill={summary["s0_sentinel_kill"]:.0f}', flush=True)
    build_windows(final_p, stride=500, window_len=1100, force=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', required=True)
    ap.add_argument('--out', default='runs/rl/kage-3gpu/diverse_routes')
    ap.add_argument('--envs', type=int, default=20)
    ap.add_argument('--archive', type=int, default=30000)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--seed', type=int, default=101)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(a.styles.split(',')):
        build_one(st.strip(), out, envs=a.envs, archive=a.archive, seed=a.seed + i * 19, device=a.device)
