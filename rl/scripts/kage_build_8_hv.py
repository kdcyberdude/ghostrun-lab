"""Build 8 EXTREME-CONTRAST, CPU-verified power-on -> won=True full-game Kage routes.

Supports multi-worker parallel best-of-K search per stage (`--workers 4`) so 8 styles x 4 workers
= 32 parallel CPU workers saturate all 24 cores / 48 threads (~32k+ dec/s, 0% GPU!) and select
the most extreme style-winning clear across 4 independent searches on every single stage!
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from kage_gpu_search import RAM_OFFSET, default_sol_quality, solve_stage  # noqa: E402
from kage_route_windows import build_windows  # noqa: E402
from kage_style_routes import (BOSS_STAGES, BOX_STAGES, STAGE_MAX_STEPS,  # noqa: E402
                               evaluate_route_factors_cpu, get_boot_state)
from play_styles import KAGE_STYLES_V2  # noqa: E402
import slots as slotlib  # noqa: E402


def _run_stage_worker(args):
    """Single CPU worker process running one independent search seed on a stage."""
    (cur, stg, style, kw, envs, archive, seed, device, g_btns, g_prog, g_xy, wid, omp_threads, shared_done) = args
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(min(2, omp_threads))
    scorer = lambda m, _st=style, _stg=stg: default_sol_quality(_st, _stg, m)
    def wlog(msg):
        if 'NEW BEST' in msg or wid == 0:
            print(f'[w{wid}] {msg}', flush=True)
    sols = solve_stage(
        cur, start_stage=stg, target_stage=stg + 1,
        seconds=kw['sec'], envs=envs, archive=archive,
        seed=seed, style=kw['st'], max_stage_steps=kw['mst'],
        min_hp=kw['min_hp'], min_pickups=kw['min_pickups'], min_tier=kw['min_tier'],
        want_sentinel_kill=kw['want_sentinel_kill'],
        max_enemy_kills=kw['max_enemy_kills'],
        device=device, guide_buttons=g_btns, guide_prog=g_prog, guide_xy=g_xy,
        opt_seconds=kw['opt_s'], guide_frac=kw['gf'], sol_scorer=scorer,
        max_sols=12, shared_done_path=shared_done, log=wlog,
    )
    return sols


def build_one(style, out_dir: Path, envs=48, archive=25000, seed=201, device='cpu',
              opt_seconds=40.0, max_stages=15, workers=2, omp_threads=3):
    sdir = out_dir / style
    sdir.mkdir(parents=True, exist_ok=True)
    final_p = sdir / 'full_win_route.npz'
    if max_stages == 15 and final_p.exists():
        print(f'[hv:{style}] Already complete: {final_p}', flush=True)
        build_windows(final_p, stride=500, window_len=1100, force=False)
        return

    boot = get_boot_state()
    cur = boot
    all_btns = []
    entries = [boot]
    entry_steps = [0]
    t_all = time.time()

    for stg in range(max_stages):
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
            print(f'[hv:{style}] Resumed S{stg+1}/15 ({len(b0)} decs)', flush=True)
            continue

        hp_in = int(cur['mem'][0, RAM_OFFSET + 0x6F0])
        tier_in = int((cur['mem'][0, RAM_OFFSET + 0x680] >> 2) & 3)
        ammo_in = int(cur['mem'][0, RAM_OFFSET + 0x662])
        print(f'[hv:{style}] === Stage {stg+1}/15 (in HP={hp_in}, tier={tier_in}, ammo={ammo_in}, workers={workers}) ===', flush=True)

        want_sent = 1 if (stg == 0 and style == 'attacker') else (0 if (stg == 0 and style == 'low-attacker') else None)

        if style == 'fast':
            mult = 0.88 if stg != 4 else 1.0
        elif style == 'explorer':
            mult = 1.65 if stg not in BOSS_STAGES else 1.20
        elif style in ('attacker', 'collector'):
            mult = 1.35 if stg not in BOSS_STAGES else 1.15
        elif style == 'careful':
            mult = 1.25
        else:
            mult = 1.10
        max_st = int(STAGE_MAX_STEPS[stg] * mult)

        sec_base = 480 if stg == 14 else (420 if stg in (4, 11, 13) else 240)
        opt_s = min(opt_seconds, 90.0) if (stg == 14 and style in ('boss', 'careful', 'fast')) else (min(opt_seconds, 45.0) if stg == 14 else opt_seconds)

        if style in ('attacker', 'low-attacker', 'explorer', 'collector', 'careful', 'equipped'):
            gf0 = 0.10 if stg not in (4, 11, 13, 14) else 0.30
        else:
            gf0 = 0.18 if stg not in (4, 11, 13, 14) else 0.35

        # Deterministic style-specific seed offset so separate CLI runs NEVER collide on RNG!
        st_idx = KAGE_STYLES_V2.index(style) if style in KAGE_STYLES_V2 else 0
        style_seed = seed + st_idx * 137

        attempts = [
            dict(min_hp=1, min_pickups=0, min_tier=0, want_sentinel_kill=want_sent,
                 max_enemy_kills=None, sec=sec_base, opt_s=opt_s, st=style, mst=max_st, gf=gf0),
            # Attempt 1: KEEP style intact, stronger guide safety net!
            dict(min_hp=1, min_pickups=0, min_tier=0, want_sentinel_kill=want_sent,
                 max_enemy_kills=None, sec=sec_base + 60, opt_s=opt_s * 0.75, st=style,
                 mst=max(max_st, STAGE_MAX_STEPS[stg] + 400), gf=0.40),
            # Attempt 2: last-resort safety fallback
            dict(min_hp=1, min_pickups=0, min_tier=0, want_sentinel_kill=None,
                 max_enemy_kills=None, sec=480, opt_s=25.0, st=('win15' if stg == 14 else 'base'),
                 mst=STAGE_MAX_STEPS[stg] + 800, gf=0.45),
        ]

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
        scorer = lambda m, _st=style, _stg=stg: default_sol_quality(_st, _stg, m)
        for ai, kw in enumerate(attempts):
            t_stg = time.time()
            sd_path = sdir / f'.s{stg:02d}_a{ai}_done'
            if sd_path.exists():
                sd_path.unlink()
            if workers > 1 and device == 'cpu':
                # Launch `workers` independent parallel search trees (varying seed & guide_frac spread!)
                jobs = []
                for wid in range(workers):
                    kw_w = dict(kw)
                    if wid == 0 and stg not in (4, 11, 13, 14):
                        kw_w['gf'] = 0.0
                    elif wid == workers - 2 and g_btns is not None:
                        kw_w['gf'] = min(0.36, kw['gf'] + 0.14)
                    elif wid == workers - 1 and g_btns is not None:
                        kw_w['gf'] = min(0.45, kw['gf'] + 0.24)
                    w_seed = style_seed * 1000 + stg * 37 + ai * 11 + wid * 7 + 1
                    jobs.append((cur, stg, style, kw_w, envs, archive, w_seed, device, g_btns, g_prog, g_xy, wid, omp_threads, str(sd_path)))
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as ex:
                    for w_sols in ex.map(_run_stage_worker, jobs):
                        sols.extend(w_sols)
            else:
                sols = _run_stage_worker((cur, stg, style, kw, envs, archive, style_seed * 100 + stg * 13 + ai,
                                          device, g_btns, g_prog, g_xy, 0, omp_threads, None))
            if sd_path.exists():
                sd_path.unlink()
            if sols:
                print(f'[hv:{style}] S{stg+1} gathered {len(sols)} clears across {workers} workers in {time.time()-t_stg:.1f}s', flush=True)
                break
            print(f'[hv:{style}] S{stg+1} attempt {ai} got 0 sols, relaxing...', flush=True)

        if not sols:
            raise RuntimeError(f'[hv:{style}] Failed Stage {stg+1}!')

        ranked = sorted(sols, key=lambda x: scorer(x[2]), reverse=True)[:24]
        b0, end0, m0 = ranked[0]
        print(f'[hv:{style}] S{stg+1} SELECTED best of {len(sols)} (q={scorer(m0):.1f}): {m0}', flush=True)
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

    if max_stages < 15:
        print(f'[hv:{style}] Smoke test complete through S{max_stages} in {time.time()-t_all:.1f}s', flush=True)
        return

    full_btns = np.concatenate(all_btns).astype(np.int16)
    full_btns, summary = evaluate_route_factors_cpu(boot, full_btns)
    assert summary['won'] and summary['stages_cleared'] == 15, f'[hv:{style}] Verify failed: {summary}'
    summary['style'] = style
    summary['build_seconds'] = round(time.time() - t_all, 1)
    np.savez_compressed(
        final_p, buttons=full_btns, entry_steps=np.asarray(entry_steps, dtype=np.int64),
        **{f'entry_{k}': np.concatenate([e[k] for e in entries], axis=0) for k in slotlib.FIELDS},
        **{f'boot_{k}': v for k, v in boot.items()},
        meta=json.dumps(summary),
    )
    (sdir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'[hv:{style}] === COMPLETE 15/15 WIN VERIFIED in {summary["build_seconds"]}s! ===', flush=True)
    print(f'[hv:{style}] decs={summary["total_decisions"]} hp={summary["mean_hp"]:.1f} dmg={summary["total_damage"]:.0f} '
          f'tier={summary["mean_tier"]:.2f} ammo={summary["mean_ammo"]:.1f} reg={summary["total_regions"]:.0f} '
          f'pickups={summary["total_pickups"]:.0f} boss_decs={summary["total_boss_decisions"]:.0f} '
          f's0_kill={summary["s0_sentinel_kill"]:.0f}', flush=True)
    build_windows(final_p, stride=500, window_len=1100, force=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', required=True)
    ap.add_argument('--out', default='runs/rl/kage-3gpu/diverse_routes_hv')
    ap.add_argument('--envs', type=int, default=48)
    ap.add_argument('--archive', type=int, default=25000)
    ap.add_argument('--workers', type=int, default=2, help='Parallel CPU workers per style')
    ap.add_argument('--omp-threads', type=int, default=3, help='OpenMP threads per worker')
    ap.add_argument('--opt-seconds', type=float, default=40.0)
    ap.add_argument('--max-stages', type=int, default=15)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--seed', type=int, default=201)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(a.styles.split(',')):
        build_one(st.strip(), out, envs=a.envs, archive=a.archive, seed=a.seed + i * 29,
                  device=a.device, opt_seconds=a.opt_seconds, max_stages=a.max_stages,
                  workers=a.workers, omp_threads=a.omp_threads)
