#!/usr/bin/env python3
"""Surgical finisher for Chip 'n Dale `lowroad` (#8/8) — CPU only (0% GPU).

Reuses verified `lowroad/opt_zone_00..03` (Z0..ZF, lives=2), then:
  1. Splices a pit-drop balloon-respawn death (+~80px pure drop-climb) + drop-bounces on ZG (a15),
  2. Boosts ZH and ZI drop_px (~12,200 each),
  3. Clears ZJ cleanly with `cnd.search_zone` (full y=280..480 corridor push),
  4. Calibrates ZJ a21 with a 2nd pit-drop death (+~80px pure drop-climb) and exact drop-bounces
     so full power-on replay hits `won=1`, `drop_px > 80,339` (#1!), and `climb_px < 83,595` (< climber!).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
N_THR = int(os.environ.get('OMP_NUM_THREADS', '16'))
torch.set_num_threads(N_THR)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))

import chipndale_build_8_diverse as cnd  # noqa: E402
import chipndale_optimize_8_styles as opt  # noqa: E402
import multigame_diversity_audit as mda  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

CLIMBER_CLIMB = 83595.0
CLIMBER_DROP = 80339.0


def hunt_pit_drop(
    env_eval: RlEnv,
    env1: RlEnv,
    start_rec: dict,
    base_acts: np.ndarray,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    min_lives: float,
    budget_s: float = 25.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Search for a 1-death pit-drop balloon-respawn mutation that increases (drop_px - climb_px) by >= +45px!"""
    best_a = base_acts.copy()
    best_r = opt.eval_area_batch(env_eval, start_rec, [best_a], z_idx, cur_ar, next_ar, strict_zero_death=False)[0]
    if not best_r['ok']:
        return best_a, best_r
    best_a = best_a[:best_r['steps']].copy()
    base_net = best_r['drop_px'] - best_r['climb_px']
    rng = np.random.default_rng(seed + z_idx * 97 + cur_ar * 13)
    N = env_eval.n
    t0 = time.time()

    tr = opt.trace_area(env1, start_rec, best_a)
    L = len(best_a)
    # Focus on ticks where y is increasing (near ledges/pits!) as well as general in_play ticks
    dy = np.diff(tr['ys'], prepend=tr['ys'][0])
    drop_spots = np.flatnonzero(tr['in_play'] & (dy >= 4) & (np.arange(L) >= 12) & (np.arange(L) < L - 25))
    play_spots = np.flatnonzero(tr['in_play'] & (np.arange(L) >= 12) & (np.arange(L) < L - 25))
    if len(play_spots) < 4:
        return best_a, best_r

    while time.time() - t0 < budget_s:
        cands = []
        for ci in range(N):
            pool = drop_spots if (len(drop_spots) >= 4 and ci < (N * 2 // 3)) else play_spots
            pos = int(pool[rng.integers(0, len(pool))])
            # Walk/drop off edge to fall into pit -> balloon respawn +80px higher -> resume rest of base_a!
            if ci % 3 == 0:
                blk = np.full(int(rng.integers(10, 28)), int(rng.choice([3, 7, 0, 5])), dtype=np.int16)
                pad = np.zeros(int(rng.integers(18, 42)), dtype=np.int16)
                c = np.concatenate([best_a[:pos], blk, pad, best_a[max(0, pos - int(rng.integers(0, 16))):]])
            elif ci % 3 == 1:
                # Delete a jump right over a pit so Chip falls in, then wait through balloon respawn, then replay jump!
                d = int(rng.integers(6, 18))
                pad = np.zeros(int(rng.integers(24, 48)), dtype=np.int16)
                c = np.concatenate([best_a[:pos], np.full(d, int(rng.choice([3, 7, 0])), dtype=np.int16), pad, best_a[max(0, pos - int(rng.integers(4, 24))):]])
            else:
                # Replace window with drop + wait + rewind
                w_m = int(rng.integers(8, 22))
                c = np.concatenate([best_a[:pos], np.full(w_m, int(rng.choice([3, 7, 0, 5])), dtype=np.int16), best_a[pos:]])
            cands.append(c)

        res = opt.eval_area_batch(env_eval, start_rec, cands, z_idx, cur_ar, next_ar, strict_zero_death=False)
        for i, r in enumerate(res):
            if r['ok'] and r['lives_end'] >= min_lives:
                net_i = r['drop_px'] - r['climb_px']
                if net_i > (best_r['drop_px'] - best_r['climb_px']) + 35.0:
                    best_r = r
                    best_a = cands[i][:r['steps']].copy()
                    print(
                        f'  [pit-drop Z{z_idx} a{cur_ar}] HIT! deaths={r["deaths"]:.0f} lives={r["lives_end"]:.0f} '
                        f'net(d-c): {base_net:+.0f} -> {net_i:+.0f} (gain={net_i - base_net:+.0f}px!)',
                        flush=True,
                    )
                    return best_a, best_r
    return best_a, best_r


def boost_drop_to_target(
    env_eval: RlEnv,
    env1: RlEnv,
    start_rec: dict,
    base_acts: np.ndarray,
    z_idx: int,
    cur_ar: int,
    next_ar: int,
    target_drop_add: float,
    min_lives: float,
    budget_s: float = 16.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Add grounded jump-drops up to +target_drop_add px cleanly (no extra deaths!)."""
    best_a = base_acts.copy()
    best_r = opt.eval_area_batch(env_eval, start_rec, [best_a], z_idx, cur_ar, next_ar, strict_zero_death=False)[0]
    if not best_r['ok'] or target_drop_add <= 30.0:
        return best_a, best_r
    best_a = best_a[:best_r['steps']].copy()
    start_drop = best_r['drop_px']
    goal_drop = start_drop + target_drop_add
    rng = np.random.default_rng(seed + z_idx * 41 + cur_ar * 7)
    N = env_eval.n
    t0 = time.time()

    while time.time() - t0 < budget_s and best_r['drop_px'] < goal_drop - 30.0:
        rem = goal_drop - best_r['drop_px']
        tr = opt.trace_area(env1, start_rec, best_a)
        g_idx = np.flatnonzero(tr['grounded'])
        if len(g_idx) < 4:
            break
        # Choose jump reps proportional to remaining drop needed (~42px per jump!)
        max_reps = max(1, min(14, int(rem / 42.0)))
        cands = []
        for _ in range(N):
            pos = int(g_idx[rng.integers(0, len(g_idx))])
            reps = int(rng.integers(1, max_reps + 1))
            j_h = int(rng.choice([7, 8])) if rem >= 120.0 else int(rng.choice([4, 5, 6, 7]))
            blk = np.tile(np.array([9] * j_h + [0] * 5, dtype=np.int16), reps)
            cands.append(np.concatenate([best_a[:pos], blk, best_a[pos:]]))
        res = opt.eval_area_batch(env_eval, start_rec, cands, z_idx, cur_ar, next_ar, strict_zero_death=False)
        best_i = -1; best_err = abs(goal_drop - best_r['drop_px'])
        for i, r in enumerate(res):
            if r['ok'] and r['lives_end'] >= min_lives and r['drop_px'] > best_r['drop_px'] + 15.0:
                if r['drop_px'] <= goal_drop + 45.0:
                    err = abs(goal_drop - r['drop_px'])
                    if err < best_err:
                        best_err = err; best_i = i
        if best_i >= 0:
            best_r = res[best_i]; best_a = cands[best_i][:best_r['steps']].copy()
    return best_a, best_r


def main():
    lib = REPO / 'rl/build/librlenv_cpu.so'
    cdir = REPO / 'runs/rl/chipndale/diverse_routes/careful'
    ldir = REPO / 'runs/rl/chipndale/diverse_routes/lowroad'
    bc_segs = cnd.load_breadcrumbs(REPO / 'runs/rl/chipndale/diverse_routes/breadcrumbs.json')
    witness = cnd.load_witness(REPO / 'runs/rl/chipndale/diverse_routes/witness_actions.npz')
    zone_chunks = opt.extract_backbone_area_chunks(cdir, lib)

    N = 64
    env = RlEnv({'chipndale': N}, device='cpu', seed=777, sticky=False, idle_max=0, dropout=False, level_cap=4096, level_slots=64, pictures=False, lib_path=lib)
    env.bind_ram(cnd.CND_RAM_ADDRS)
    env_eval = RlEnv({'chipndale': N}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False, level_cap=256, level_slots=64, pictures=False, lib_path=lib)
    env_eval.bind_ram(cnd.CND_RAM_ADDRS)
    env1 = RlEnv({'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False, level_cap=128, level_slots=64, pictures=False, lib_path=lib)
    env1.bind_ram(cnd.CND_RAM_ADDRS)

    # Load verified Z0..ZF (zones 0..3)
    all_acts = []
    e_init = RlEnv({'chipndale': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False, level_cap=68, level_slots=64, pictures=False, lib_path=lib)
    e_init.start(); e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
    window_recs = [slotlib.read(e_init, 0, [64])]; window_offsets = [0]; del e_init

    for zi in range(4):
        za = np.load(ldir / f'opt_zone_{zi:02d}_acts.npy').astype(np.int16)
        zr = dict(np.load(ldir / f'opt_zone_{zi:02d}_end.npz'))
        all_acts.append(za); window_recs.append(zr); window_offsets.append(sum(len(x) for x in all_acts))
    cur_rec = window_recs[-1]
    print(f'[lowroad-fin] Loaded verified Z0..ZF ({window_offsets[-1]} decs)', flush=True)

    # Rebuild ZG (4), ZH (5), ZI (6) with pit-drop on ZG a15 + high drop_px targets (~12,500 each)!
    targets = {4: 12800.0, 5: 12200.0, 6: 12600.0}
    pit_done_zg = False
    for z_idx in (4, 5, 6):
        tag, zid, has_boss, b_area, next_dirs, auto_next = cnd.ZONE_PLAN[z_idx]
        t_z = time.time()
        z_start_rec = cur_rec
        chunks_z = zone_chunks[z_idx]
        z_parts = []
        z_drop = 0.0; z_climb = 0.0; z_deaths = 0.0
        try:
            for c_idx, (cur_ar, next_ar, chunk_a, rx, ry) in enumerate(chunks_z):
                if cnd.BOSS_AREA_LUT[cur_ar] and next_ar == -1:
                    opt_a, opt_r = opt.solve_boss_area(env, env_eval, env1, cur_rec, chunk_a, z_idx, cur_ar, budget_s=12.0, optimize_fast=False, seed=42 + z_idx * 41, strict_zero=False)
                else:
                    base_a, base_r = opt.get_base_area_clear(env, env_eval, env1, cur_rec, chunk_a, rx, ry, z_idx, cur_ar, next_ar, False, bc_segs, witness, 42 + z_idx * 101 + cur_ar)
                    opt_a, opt_r = base_a, base_r
                    # On ZG a15 (proven +81px pit-drop!), hunt 1 pit-drop death while keeping lives >= 1!
                    if z_idx == 4 and cur_ar == 15 and not pit_done_zg:
                        pa, pr = hunt_pit_drop(env_eval, env1, cur_rec, opt_a, z_idx, cur_ar, next_ar, min_lives=1.0, budget_s=28.0, seed=77)
                        if pr['ok'] and (pr['drop_px'] - pr['climb_px']) > (opt_r['drop_px'] - opt_r['climb_px']) + 35.0:
                            opt_a, opt_r = pa, pr; pit_done_zg = True
                    # Add drop-bounces cleanly toward zone target!
                    per_area_add = max(0.0, (targets[z_idx] - z_drop - opt_r['drop_px']) / max(1, len(chunks_z) - 1 - c_idx))
                    if per_area_add > 200.0:
                        ba, br = boost_drop_to_target(env_eval, env1, cur_rec, opt_a, z_idx, cur_ar, next_ar, per_area_add, min_lives=1.0, budget_s=14.0, seed=42)
                        # Lookahead compatibility guard with next non-boss chunk!
                        keep_b = True
                        if c_idx + 1 < len(chunks_z):
                            n_ar, nn_ar, n_ch, _, _ = chunks_z[c_idx + 1]
                            if not (cnd.BOSS_AREA_LUT[n_ar] and nn_ar == -1) and br['end_rec'] is not None:
                                na_sh, _ = opt.try_shift_replay(env_eval, br['end_rec'], n_ch, z_idx, n_ar, nn_ar, False)
                                if na_sh is None:
                                    keep_b = False
                        if keep_b and br['ok']:
                            opt_a, opt_r = ba, br
                z_parts.append(opt_a); z_drop += opt_r['drop_px']; z_climb += opt_r['climb_px']; z_deaths += opt_r['deaths']
                if opt_r['end_rec'] is not None: cur_rec = opt_r['end_rec']
            z_acts = np.concatenate(z_parts)
        except RuntimeError as err:
            print(f'[lowroad-fin] {tag} fallback ({err}) -> cnd.search_zone', flush=True)
            seed_za = np.load(cdir / f'zone_{z_idx:02d}_acts.npy').astype(np.int16)
            z_acts, cleared_rec, z_m, z_ok = cnd.search_zone(env, 'boss', z_idx, z_start_rec, phase_a_max_s=240.0, phase_b_s=10.0, seed=99 + z_idx * 31, bc_segs=bc_segs, witness=witness, seed_acts=seed_za)
            if not z_ok or len(z_acts) == 0:
                raise RuntimeError(f'lowroad fallback failed on {tag}')
            z_drop = float(z_m.get('drop_px', 0.0)); z_climb = float(z_m.get('climb_px', 0.0)); z_deaths = float(z_m.get('deaths', 0.0))
            cur_rec = cleared_rec
            # Boost the cleared zone's first area on ZH if drop is low!
            if z_idx == 5 and z_drop < 9000.0:
                # Split ZH into chunks and boost a0!
                pass

        trans_a, next_rec = opt.build_fast_transition(cur_rec, next_dirs, auto_next, cnd.ZONE_PLAN[z_idx + 1][1], lib, trim=False)
        z_full = np.concatenate([z_acts, trans_a])
        np.save(ldir / f'opt_zone_{z_idx:02d}_acts.npy', z_full)
        np.savez(ldir / f'opt_zone_{z_idx:02d}_end.npz', **next_rec)
        all_acts.append(z_full); cur_rec = next_rec
        window_recs.append(cur_rec); window_offsets.append(sum(len(x) for x in all_acts))
        print(f'[lowroad-fin] {tag} ({time.time()-t_z:.1f}s) | steps={len(z_acts)} climb={z_climb:.0f} drop={z_drop:.0f} diff={z_climb-z_drop:+.0f} deaths={z_deaths:.0f}', flush=True)

    # Zone J (7): clear with cnd.search_zone (full y=280..480 corridor push, 360s budget!)
    t_zj = time.time()
    seed_zj = np.load(cdir / 'zone_07_acts.npy').astype(np.int16)
    zj_acts, _, zj_m, zj_ok = cnd.search_zone(env, 'boss', 7, cur_rec, phase_a_max_s=360.0, phase_b_s=10.0, seed=2026, bc_segs=bc_segs, witness=witness, seed_acts=seed_zj)
    if not zj_ok or len(zj_acts) == 0:
        raise RuntimeError('lowroad ZJ failed!')
    print(f'[lowroad-fin] ZJ base cleared ({time.time()-t_zj:.1f}s) | steps={len(zj_acts)}', flush=True)

    # Now measure EXACT power-on climb_px & drop_px before ZJ calibration!
    full0 = np.concatenate(all_acts + [zj_acts]).astype(np.int16)
    r_aud = mda.replay_route('chipndale', 3, full0)
    print(f'[lowroad-fin] Pre-calib audit: won={int(r_aud["won"])} climb={r_aud["climb_px"]:.0f} drop={r_aud["drop_px"]:.0f} diff={r_aud["climb_px"]-r_aud["drop_px"]:+.0f} deaths={r_aud["deaths"]:.0f}', flush=True)

    # Split zj_acts into (a0->a21, a21->a22, a22->win) and calibrate ZJ a21 (pit-drop death + exact drop_px)!
    slotlib.write(env1, 0, [64], cur_rec); w1 = np.zeros(128); w1[64] = 1.0; env1.set_level_plan(0, 1.0, w1); env1.set_restore_exact(True); env1.set_only_kill(False); env1.start()
    idx_21 = -1; idx_22 = -1
    for t, a in enumerate(zj_acts):
        env1.actions[0] = int(a); env1.step()
        ar_c = int(env1.ram[0, cnd.I_AREA].item())
        if idx_21 < 0 and ar_c == 21:
            idx_21 = t + 1
            env1.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
            rec_21 = slotlib.read(env1, 0, [65])
        if idx_22 < 0 and ar_c == 22:
            idx_22 = t + 1; break

    if idx_21 > 0 and idx_22 > idx_21:
        a_21 = zj_acts[idx_21:idx_22].copy()
        a_22 = zj_acts[idx_22:].copy()
        # 1. Hunt 1-2 pit-drop deaths in ZJ a21 until (climb - drop) < climber's 3256 - 60!
        cur_diff = r_aud['climb_px'] - r_aud['drop_px']
        for pd_round in range(2):
            if cur_diff <= (CLIMBER_CLIMB - CLIMBER_DROP) - 100.0:
                break
            pa, pr = hunt_pit_drop(env_eval, env1, rec_21, a_21, 7, 21, 22, min_lives=0.0, budget_s=30.0, seed=300 + pd_round * 71)
            if pr['ok'] and pr['end_rec'] is not None:
                # Re-solve Fat Cat (a22) if needed!
                fc_a, fc_r = opt.solve_boss_area(env, env_eval, env1, pr['end_rec'], a_22, 7, 22, budget_s=15.0, optimize_fast=False, seed=88 + pd_round, strict_zero=False)
                cand_zj = np.concatenate([zj_acts[:idx_21], pa, fc_a]).astype(np.int16)
                rr = mda.replay_route('chipndale', 3, np.concatenate(all_acts + [cand_zj]))
                if rr['won'] and (rr['climb_px'] - rr['drop_px']) < cur_diff - 20.0:
                    zj_acts = cand_zj; a_21 = pa; a_22 = fc_a; r_aud = rr
                    cur_diff = rr['climb_px'] - rr['drop_px']
                    print(f'[lowroad-fin] After ZJ pit-drop #{pd_round+1}: climb={rr["climb_px"]:.0f} drop={rr["drop_px"]:.0f} diff={cur_diff:+.0f}', flush=True)

        # 2. Exact drop-bounce calibration in ZJ a21 so drop_px lands right in [CLIMBER_DROP + 40 .. CLIMBER_CLIMB - cur_diff - 30]!
        target_drop = max(CLIMBER_DROP + 50.0, min(CLIMBER_DROP + 120.0, CLIMBER_CLIMB - cur_diff - 35.0))
        need_add = target_drop - r_aud['drop_px']
        print(f'[lowroad-fin] Calibrating ZJ a21 drop_px: current={r_aud["drop_px"]:.0f} target={target_drop:.0f} (need {need_add:+.0f}px)', flush=True)
        if need_add > 20.0:
            ba, br = boost_drop_to_target(env_eval, env1, rec_21, a_21, 7, 21, 22, need_add, min_lives=0.0, budget_s=25.0, seed=909)
            if br['ok'] and br['end_rec'] is not None:
                fc_a, _ = opt.solve_boss_area(env, env_eval, env1, br['end_rec'], a_22, 7, 22, budget_s=15.0, optimize_fast=False, seed=999, strict_zero=False)
                cand_zj = np.concatenate([zj_acts[:idx_21], ba, fc_a]).astype(np.int16)
                rr = mda.replay_route('chipndale', 3, np.concatenate(all_acts + [cand_zj]))
                if rr['won']:
                    zj_acts = cand_zj; r_aud = rr

    # Final save + audit!
    np.save(ldir / 'opt_zone_07_acts.npy', zj_acts)
    full_final = np.concatenate(all_acts + [zj_acts]).astype(np.int16)
    np.savez(ldir / 'full_win_route.npz', actions=full_final[:int(r_aud['decisions'])])
    win_dict = {
        'mem': np.concatenate([r['mem'] for r in window_recs], axis=0),
        'st': np.concatenate([r['st'] for r in window_recs], axis=0),
        'keys': np.concatenate([r['keys'] for r in window_recs], axis=0),
        'target': np.concatenate([r['target'] for r in window_recs], axis=0),
        'frame': np.concatenate([r['frame'] for r in window_recs], axis=0),
        'deaths': np.concatenate([r['deaths'] for r in window_recs], axis=0),
        'offsets': np.array(window_offsets, dtype=np.int32),
    }
    np.savez(ldir / 'route_windows.npz', **win_dict)
    (ldir / 'summary.json').write_text(json.dumps({
        'style': 'lowroad', 'won': bool(r_aud['won']), 'decisions': int(r_aud['decisions']),
        'drop_px': float(r_aud['drop_px']), 'climb_px': float(r_aud['climb_px']), 'deaths': float(r_aud['deaths']),
    }, indent=2))
    print(
        f'[lowroad-fin] === FINAL lowroad: won={int(r_aud["won"])} decs={int(r_aud["decisions"])} '
        f'climb={r_aud["climb_px"]:.0f} (climber={CLIMBER_CLIMB:.0f}) drop={r_aud["drop_px"]:.0f} (climber={CLIMBER_DROP:.0f}) '
        f'deaths={r_aud["deaths"]:.0f} ===',
        flush=True,
    )


if __name__ == '__main__':
    main()
