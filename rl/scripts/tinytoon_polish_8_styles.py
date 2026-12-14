#!/usr/bin/env python3
"""Tiny Toon Adventures Pass-3 Pure Trajectory-Surgery Polish (100% CPU, zero Go-Explore).

Starts from each style's ALREADY power-on verified `opt_area_00..22_acts.npy`, cross-seeds
with the best valid area from sibling styles when compatible, and runs aggressive targeted
parallel mutation surgery (32 envs/batch) to guarantee 8/8 #1 with huge opposite-pair contrast!
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))

import tinytoon_build_8_diverse as tt  # noqa: E402
import tinytoon_optimize_8_styles as tto  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

TT_STYLES = tt.TT_STYLES
TT_RAM_ADDRS = tt.TT_RAM_ADDRS
N_AREAS = tt.N_AREAS


def polish_score(style: str, steps: int, M: np.ndarray) -> float:
    live = max(1.0, float(M[tt.M_LIVE]))
    air_f = float(M[tt.M_AIR]) / live
    carrots = float(M[tt.M_CARROTS])
    stomps = float(M[tt.M_STOMPS])
    run_f = float(M[tt.M_RUN]) / live
    back = float(M[tt.M_BACK])
    hlp_f = float(M[tt.M_HELPER]) / live
    hlp_s = float(M[tt.M_HELPER])
    lives_end = float(M[tt.M_LIVES])

    if style == 'fast':
        # Minimize steps + strip unnecessary air time to widen jumper vs fast contrast!
        return -4.0 * float(steps) - 600.0 * air_f + 10.0 * min(lives_end, 3.0)
    if style == 'low-attacker':
        # Aggressively minimize stomps!
        return -1500.0 * stomps - 0.05 * float(steps) + 10.0 * min(lives_end, 3.0)
    if style == 'attacker':
        return 600.0 * stomps - 0.05 * float(steps) + 10.0 * min(lives_end, 3.0)
    if style == 'jumper':
        return 25000.0 * air_f + 6.0 * float(M[tt.M_AIR]) - 0.04 * float(steps) + 10.0 * min(lives_end, 3.0)
    if style == 'helper':
        # Maximize helper_steps when helper is active; minimize non-helper steps!
        return 30000.0 * hlp_f + 12.0 * hlp_s - 6.0 * (live - hlp_s) + 10.0 * min(lives_end, 3.0)
    if style == 'explorer':
        # Maximize backward_pixels & strip B-sprint (widens sprinter vs explorer too!)
        return 6.0 * back - 4.0 * float(M[tt.M_RUN]) - 0.04 * float(steps) + 10.0 * min(lives_end, 3.0)
    if style == 'sprinter':
        return 25000.0 * run_f + 5.0 * float(M[tt.M_RUN]) - 0.05 * float(steps) + 10.0 * min(lives_end, 3.0)
    return tt.style_score(style, steps, M)


def mutate_polish(base: np.ndarray, style: str, rng: np.random.Generator, is_boss: bool, hlp_frac_cur: float) -> np.ndarray:
    a = base.copy()
    L = len(a)
    if L < 16:
        return a
    mode = int(rng.integers(0, 6))

    if style == 'fast':
        if mode in (0, 1, 2):
            i0 = int(rng.integers(0, max(1, L - 6)))
            span = int(rng.integers(1, min(48, max(2, L // 6))))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        elif mode == 3:
            # Two simultaneous deletions
            for _ in range(2):
                if len(a) > 20:
                    i0 = int(rng.integers(0, len(a) - 6))
                    sp = int(rng.integers(1, min(20, len(a) // 10 + 2)))
                    a = np.concatenate([a[:i0], a[min(len(a), i0 + sp):]])
        elif mode == 4:
            # Strip A (reduces air_frac) on short grounded segments
            i0 = int(rng.integers(0, max(1, L - 10)))
            i1 = min(L, i0 + int(rng.integers(4, 24)))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg % 27) >= 9, seg - 9, seg)
        else:
            # Upgrade walk to sprint
            i0 = int(rng.integers(0, max(1, L - 16)))
            i1 = min(L, i0 + int(rng.integers(16, max(20, L // 3))))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg == 3) | (seg == 12), seg + 27, seg)
    elif style == 'low-attacker':
        # Jump OVER enemies instead of stomping, or pause briefly to let enemy walk past, or splice
        i0 = int(rng.integers(0, max(1, L - 14)))
        if mode in (0, 1):
            # Hold A longer (high jump over enemy!)
            i1 = min(L, i0 + int(rng.integers(6, 20)))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg % 27) < 9, seg + 9, seg)
        elif mode == 2:
            # Short wait so enemy moves out of stomp landing spot
            w = int(rng.integers(2, 12))
            a = np.concatenate([a[:i0], np.zeros(w, dtype=np.int16), a[i0:]])
        elif mode == 3:
            # Short delete to change timing past enemy
            sp = int(rng.integers(2, 12))
            a = np.concatenate([a[:i0], a[min(L, i0 + sp):]])
        elif mode == 4:
            # Replace small window with sprint-jump (39) to clear enemy horizontally
            i1 = min(L, i0 + int(rng.integers(6, 16)))
            a[i0:i1] = 39
        else:
            # Strip A (run under flying enemy instead of jumping into it)
            i1 = min(L, i0 + int(rng.integers(4, 16)))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg % 27) >= 9, seg - 9, seg)
    elif style == 'helper':
        if hlp_frac_cur >= 0.45 and not is_boss and mode in (0, 1, 2, 3):
            # Safely extend time in Plucky Duck form!
            i0 = int(rng.integers(max(1, L // 5), max(2, L - 12)))
            k = int(rng.integers(2, 10))
            if mode in (0, 1):
                burst = np.zeros(k * 6, dtype=np.int16)
            else:
                burst = np.tile(np.array([0, 0, 0, 0, 0, 9, 9, 0, 0, 0], dtype=np.int16), int(rng.integers(1, 5)))
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            # When NOT in helper form, aggressively trim steps to shrink non-helper denominator!
            i0 = int(rng.integers(0, max(1, L - 8)))
            sp = int(rng.integers(2, min(32, max(3, L // 8))))
            a = np.concatenate([a[:i0], a[min(L, i0 + sp):]])
    elif style == 'explorer':
        if mode == 0:
            a = np.where(a >= 27, a - 27, a)
        elif mode in (1, 2, 3, 4) and not is_boss:
            i0 = int(rng.integers(8, max(9, L - 12)))
            d = int(rng.integers(8, 28))
            reps = int(rng.integers(1, 5))
            if mode in (1, 2):
                burst = np.tile(np.array([7]*d + [3]*d, dtype=np.int16), reps)
            else:
                burst = np.tile(np.array([16]*6 + [7]*6 + [12]*6 + [3]*6, dtype=np.int16), reps)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            i0 = int(rng.integers(0, max(1, L - 20)))
            i1 = min(L, i0 + int(rng.integers(20, max(25, L // 2))))
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg >= 27, seg - 27, seg)
    elif style == 'jumper':
        if mode in (0, 1, 2) and not is_boss:
            i0 = int(rng.integers(6, max(7, L - 10)))
            k = int(rng.integers(2, 10))
            burst = np.tile(np.array([9, 9, 9, 9, 9, 9, 9, 0, 0], dtype=np.int16), k)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            i0 = int(rng.integers(0, max(1, L - 16)))
            i1 = min(L, i0 + int(rng.integers(16, max(20, L // 3))))
            for t in range(i0, i1):
                if (t - i0) % 8 < 7:
                    if (a[t] % 27) < 9 and a[t] not in (1, 5):
                        a[t] += 9
                else:
                    if (a[t] % 27) >= 9:
                        a[t] -= 9
    else:
        return tto.mutate_for_style(base, style, rng, is_boss)
    return a.astype(np.int16)


def run_polish_worker(args_tuple):
    style, out_root, mut_s, seed, omp_threads = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    root = Path(out_root)
    style_dir = root / style
    rng = np.random.default_rng(seed + TT_STYLES.index(style) * 1337)

    try:
        # Load existing verified area actions (strip transition tail via eval_area_batch!)
        e_init = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        env_e = RlEnv(
            {'tinytoon': 32}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
            level_cap=128, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_e.bind_ram(TT_RAM_ADDRS)

        all_acts = []
        area_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for area in range(N_AREAS):
            is_boss = area in (2, 5, 7, 9, 12, 14, 17, 19, 22)
            # Gather own cached route + sibling styles' cached routes as cross-seeds!
            seeds = []
            own_p = style_dir / f'opt_area_{area:02d}_acts.npy'
            if own_p.exists():
                seeds.append(np.load(own_p).astype(np.int16))
            for sib in (('sprinter',) if style == 'fast' else TT_STYLES):
                if sib == style:
                    continue
                sp = root / sib / f'opt_area_{area:02d}_acts.npy'
                if sp.exists():
                    seeds.append(np.load(sp).astype(np.int16))
            # Add phase-shifted copies of own route in case earlier area edits shifted frame phase
            if own_p.exists():
                own_a = seeds[0]
                for d in range(1, 20):
                    seeds.append(np.concatenate([np.zeros(d, dtype=np.int16), own_a]))

            best = None
            for chunk_i in range(0, len(seeds), env_e.n):
                chunk = seeds[chunk_i:chunk_i + env_e.n]
                for r in tto.eval_area_batch(env_e, cur_rec, chunk, area, style):
                    if r['ok']:
                        ps = polish_score(style, r['steps'], r['M'])
                        if best is None or ps > best['ps']:
                            r['ps'] = ps
                            best = r

            # Extra phase shifts across all seeds if desynced
            if best is None:
                for base_s in seeds[:2]:
                    for base_d in (20, 52, 84):
                        c2 = [np.concatenate([np.zeros(d, dtype=np.int16), base_s]) for d in range(base_d, base_d + env_e.n)]
                        for r in tto.eval_area_batch(env_e, cur_rec, c2, area, style):
                            if r['ok']:
                                ps = polish_score(style, r['steps'], r['M'])
                                if best is None or ps > best['ps']:
                                    r['ps'] = ps
                                    best = r
                        if best is not None:
                            break
                    if best is not None:
                        break

            if best is None:
                env_fb = RlEnv(
                    {'tinytoon': 64}, device='cpu', seed=seed + area * 31, sticky=False, idle_max=0, dropout=False,
                    level_cap=6144, level_slots=64, pictures=False, lib_path=lib_path
                )
                env_fb.bind_ram(TT_RAM_ADDRS)
                if area == 22:
                    ga = tto.solve_a22_boss_fallback(cur_rec, lib_path, seed=seed + 77)
                    gok = ga is not None and len(ga) > 0
                elif area in (8, 21):
                    rm_plan = (
                        [(0x0B, 0x24, 90.0), (0x24, 0x28, 150.0), (0x28, 0, 180.0)]
                        if area == 8 else
                        [(0x1D, 0x2B, 150.0), (0x2B, 0x2C, 300.0), (0x2C, 0x2D, 180.0), (0x2D, 0x2E, 180.0), (0x2E, 0, 180.0)]
                    )
                    cur_r = cur_rec; rm_parts = []; ok_ch = True
                    for src_r, dst_r, ms in rm_plan:
                        sa, er, _, rok = tt.search_area(env_fb, 'fast', area, cur_r, phase_a_max_s=ms, phase_b_s=2.0, seed=seed + src_r, target_rm_exit=dst_r)
                        if not rok:
                            ok_ch = False; break
                        if dst_r > 0:
                            e_tr = RlEnv({'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False, level_cap=68, level_slots=64, pictures=False, lib_path=lib_path)
                            e_tr.bind_ram(TT_RAM_ADDRS); slotlib.write(e_tr, 0, [64], er); w_tr = np.zeros(68); w_tr[64] = 1.0
                            e_tr.set_level_plan(0, 1.0, w_tr); e_tr.set_restore_exact(True); e_tr.set_only_kill(True); e_tr.start()
                            ta = []
                            for _ in range(240):
                                rr = e_tr.ram[0].numpy()
                                if int(rr[tt.I_MODE]) == 8 and int(rr[tt.I_PAUSE]) == 0 and int(rr[tt.I_RMID]) == dst_r:
                                    break
                                e_tr.actions[0] = 0; e_tr.step(); ta.append(0)
                            e_tr.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([65], dtype=torch.int32))
                            cur_r = slotlib.read(e_tr, 0, [65]); del e_tr
                            rm_parts.append(np.concatenate([sa, np.array(ta, dtype=np.int16)]))
                        else:
                            rm_parts.append(sa)
                    ga = np.concatenate(rm_parts).astype(np.int16) if (ok_ch and rm_parts) else np.zeros(0, dtype=np.int16)
                    gok = ok_ch and len(ga) > 0
                else:
                    pa_fb = 480.0 if area == 20 else (360.0 if area == 13 else 220.0)
                    ga, _, _, gok = tt.search_area(env_fb, 'fast', area, cur_rec, phase_a_max_s=pa_fb, phase_b_s=4.0, seed=seed + 999)
                del env_fb
                if gok and len(ga) > 0:
                    r = tto.eval_area_batch(env_e, cur_rec, [ga], area, style)[0]
                    if r['ok']:
                        r['ps'] = polish_score(style, r['steps'], r['M'])
                        best = r

            if best is None:
                raise RuntimeError(f'[{style}] A{area:02d} desynced during polish!')

            # Parallel trajectory surgery!
            t0 = time.time()
            # Keep total episode length bounded so explorer/helper don't bloat excessively
            max_area_len = 5200 if style in ('explorer', 'helper', 'jumper') else 3600
            while (time.time() - t0) < mut_s:
                hlp_f_cur = float(best['M'][tt.M_HELPER]) / max(1.0, float(best['M'][tt.M_LIVE]))
                cands = []
                for _ in range(env_e.n):
                    ca = mutate_polish(best['acts'], style, rng, is_boss, hlp_f_cur)
                    if len(ca) > max_area_len:
                        ca = best['acts']
                    cands.append(ca)
                for r in tto.eval_area_batch(env_e, cur_rec, cands, area, style):
                    if r['ok']:
                        ps = polish_score(style, r['steps'], r['M'])
                        if ps > best['ps'] + 1e-6:
                            r['ps'] = ps
                            best = r

            M = best['M']
            lv = max(1.0, float(M[tt.M_LIVE]))
            z_info = dict(
                area=area, steps=int(best['steps']), score=float(best['ps']), live=lv,
                carrots=float(M[tt.M_CARROTS]), stomps=float(M[tt.M_STOMPS]),
                run_frac=float(M[tt.M_RUN] / lv), air_frac=float(M[tt.M_AIR] / lv),
                helper_frac=float(M[tt.M_HELPER] / lv), backward_pixels=float(M[tt.M_BACK]),
                lives_end=float(M[tt.M_LIVES]),
            )
            print(
                f'[tt-pol:{style:12s}] A{area:02d} | steps={z_info["steps"]:4d} stmp={z_info["stomps"]:2.0f} '
                f'run={z_info["run_frac"]:.2f} air={z_info["air_frac"]:.2f} hlp={z_info["helper_frac"]:.2f} back={z_info["backward_pixels"]:4.0f}',
                flush=True,
            )
            if area < N_AREAS - 1:
                trans_acts, next_start_rec = tt.build_transition_actions(best['end_rec'], area + 1, style, lib_path)
                z_full = np.concatenate([best['acts'], trans_acts])
                all_acts.append(z_full)
                area_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                all_acts.append(best['acts'])
                area_summaries.append(z_info)

        del env_e
        full_route = np.concatenate(all_acts).astype(np.int16)

        ev_chk = RlEnv(
            {'tinytoon': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        ev_chk.bind_ram([0x4C, 0x53])
        ev_chk.set_allow_skip(False)
        ev_chk.start()
        won_v = False
        used = 0
        for a in full_route:
            ev_chk.actions[0] = int(a)
            ev_chk.step()
            used += 1
            rm_chk = ev_chk.ram[0].numpy()
            if int(rm_chk[0]) == 16 or (int(ev_chk.events[0].item()) & 8):
                won_v = True
                break
            if bool(ev_chk.done[0].item()):
                if int(ev_chk.info[0].numpy()[2]) == 2:
                    won_v = True
                break
        del ev_chk

        if not won_v:
            raise RuntimeError(f'[{style}] Polish power-on verify FAILED (kept old route untouched!)')

        full_route = full_route[:used]
        np.savez(style_dir / 'full_win_route.npz', actions=full_route)
        win_dict = {
            'mem': np.concatenate([r['mem'] for r in window_recs], axis=0),
            'st': np.concatenate([r['st'] for r in window_recs], axis=0),
            'keys': np.concatenate([r['keys'] for r in window_recs], axis=0),
            'target': np.concatenate([r['target'] for r in window_recs], axis=0),
            'frame': np.concatenate([r['frame'] for r in window_recs], axis=0),
            'deaths': np.concatenate([r['deaths'] for r in window_recs], axis=0),
            'offsets': np.array(window_offsets, dtype=np.int32),
        }
        np.savez(style_dir / 'route_windows.npz', **win_dict)
        summary = dict(style=style, won=True, decisions=int(len(full_route)), areas=area_summaries)
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f'[tt-pol:{style:12s}] === POLISHED! power-on won=True decs={len(full_route)} ===', flush=True)
        return style, True, len(full_route)
    except Exception:
        traceback.print_exc()
        return style, False, 0


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', type=Path, default=REPO / 'runs/rl/tinytoon/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=['fast', 'low-attacker', 'helper', 'explorer', 'jumper'])
    ap.add_argument('--max-workers', type=int, default=5)
    ap.add_argument('--threads-per-worker', type=int, default=3)
    ap.add_argument('--mut-s', type=float, default=14.0)
    ap.add_argument('--seed', type=int, default=500)
    args = ap.parse_args()

    nw = min(args.max_workers, len(args.styles))
    print(f'Launching {len(args.styles)} Tiny Toon Pass-3 polish workers ({nw}x{args.threads_per_worker} = {nw*args.threads_per_worker} CPU threads, 0% GPU)...', flush=True)
    work = [(s, str(args.out_root), args.mut_s, args.seed, args.threads_per_worker) for s in args.styles]
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(run_polish_worker, work)
    print('\n=== TINY TOON PASS-3 POLISH FINISHED ===', flush=True)
    for st, ok, decs in results:
        print(f'  {st:14s} | won={ok} | {decs}', flush=True)


if __name__ == '__main__':
    main()
