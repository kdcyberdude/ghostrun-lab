#!/usr/bin/env python3
"""Hudson's Adventure Island (NES, 32 Rounds 1-1..8-4) Pass-2 Backbone-Seeded High-Contrast 8-Style Optimizer (100% CPU).

Takes the power-on verified `fast` backbone (`runs/rl/adventureisland/diverse_routes/fast/round_00..31_acts.npy`)
and optimizes all 8 genuinely opposite styles in parallel on CPU (0% GPU):
  0. fast         : minimum total decisions (shortcutting + full B-sprint)
  1. careful      : maximum vitality_mean & 0 deaths (strict zero-death + fruit grabs + no idle drain)
  2. collector    : maximum food_eaten (fruit-grabbing hop/detour surgery + short style Go-Explore)
  3. attacker     : maximum axes_thrown (nonstop rising-edge B-pulsing across every round)
  4. low-attacker : minimum axes_thrown (strip B-presses on normal rounds; only throw on bosses!)
  5. jumper       : maximum air_frac (pulsed A-hopping & pogo bursts across all safe stretches)
  6. grounded     : minimum air_frac (strip unnecessary A-jumps across all flat stretches)
  7. explorer     : maximum backtrack_px (safe left-right screen sweeps while maintaining vitality)

Every style is cached round-by-round (`opt_round_XX_acts.npy` + `opt_round_XX_end.npz`), power-on
verified (`$0046 != 0` / `ev & 8`), and written to `full_win_route.npz`, `route_windows.npz`, and `summary.json`.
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

import adventureisland_build_8_diverse as ai  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

AI_STYLES = ai.AI_STYLES
AI_RAM_ADDRS = ai.AI_RAM_ADDRS
N_ROUNDS = ai.N_ROUNDS


def eval_round_batch(
    env: RlEnv,
    start_rec: dict,
    cand_list: list[np.ndarray],
    round_ord: int,
    style: str,
) -> list[dict]:
    """Evaluate up to `env.n` candidate action sequences in parallel from `start_rec`."""
    N = env.n
    n_c = len(cand_list)
    assert 1 <= n_c <= N
    ROOT = 64
    is_final = (round_ord == N_ROUNDS - 1)
    strict_zero_death = (style == 'careful')

    slotlib.write(env, 0, [ROOT], start_rec)
    w = np.zeros(env.level_cap, dtype=np.float64)
    w[ROOT] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.set_restore_exact(True)
    env.set_allow_skip(False)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_only_kill(not strict_zero_death)
    env.set_episode_level_end(-1)
    env.start()

    max_len = max((len(a) for a in cand_list), default=0)
    mat = np.zeros((N, max_len), dtype=np.int16)
    lens = np.zeros(N, dtype=np.int32)
    for i, a in enumerate(cand_list):
        if len(a):
            mat[i, :len(a)] = a
        lens[i] = len(a)

    alive = np.zeros(N, dtype=bool)
    alive[:n_c] = True
    won = np.zeros(N, dtype=bool)
    won_step = np.full(N, -1, dtype=np.int32)
    prev_ram = env.ram.numpy().copy()
    M = np.zeros((N, ai.N_M), dtype=np.float32)
    M[:n_c, ai.M_LIVES] = prev_ram[:n_c, ai.I_LIVES].astype(np.float32)
    end_recs: dict[int, dict] = {}

    for st in range(max_len):
        if not np.any(alive):
            break
        env.actions[:] = torch.from_numpy(mat[:, st])
        env.step()

        ram = env.ram.numpy()
        done_np = env.done.numpy().astype(bool)
        ev_np = env.events.numpy()
        ord_c = ram[:, ai.I_AREA].astype(np.int32) * 4 + ram[:, ai.I_ROUND].astype(np.int32)
        half_c = ram[:, ai.I_HALF].astype(np.int32)
        busy_c = ram[:, ai.I_BUSY].astype(np.int32)
        lives_c = ram[:, ai.I_LIVES].astype(np.int32)

        live0 = (prev_ram[:, ai.I_PAGE] >= 1) & ((prev_ram[:, ai.I_D0] | prev_ram[:, ai.I_D1]) == 0) & (prev_ram[:, ai.I_BUSY] == 0)
        live1 = (ram[:, ai.I_PAGE] >= 1) & ((ram[:, ai.I_D0] | ram[:, ai.I_D1]) == 0) & (busy_c == 0)
        same = alive & (~done_np) & live0 & live1 & (prev_ram[:, ai.I_LIVES] == ram[:, ai.I_LIVES])

        air0 = (prev_ram[:, ai.I_AIR] != 0)
        air1 = (ram[:, ai.I_AIR] != 0)
        dx_b = prev_ram[:, ai.I_X].astype(np.int32) - ram[:, ai.I_X].astype(np.int32)
        vit0, vit1 = prev_ram[:, ai.I_VIT].astype(np.int32), ram[:, ai.I_VIT].astype(np.int32)
        food_d = same & ((vit1 - vit0) > 0) & ((vit1 - vit0) < 16)

        axes_d = np.zeros(N, dtype=np.float32)
        for k_i in range(3):
            act0 = (prev_ram[:, ai.I_A56[k_i]] != 0) & (prev_ram[:, ai.I_A57[k_i]] == 66)
            act1 = (ram[:, ai.I_A56[k_i]] != 0) & (ram[:, ai.I_A57[k_i]] == 66)
            t0_i, t1_i = prev_ram[:, ai.I_A5E[k_i]], ram[:, ai.I_A5E[k_i]]
            axes_d += (same & act1 & ((~act0) | (t1_i <= t0_i))).astype(np.float32)

        died_step = alive & live0 & (busy_c == 1)

        M[:, ai.M_LIVE] += (alive & live1).astype(np.float32)
        M[:, ai.M_VIT] += (np.clip(vit1, 0, 16).astype(np.float32) / 16.0) * (alive & live1).astype(np.float32)
        M[:, ai.M_FOOD] += food_d.astype(np.float32)
        M[:, ai.M_AXES] += axes_d
        M[:, ai.M_AIR] += (same & air1).astype(np.float32)
        M[:, ai.M_JUMPS] += (same & air1 & (~air0)).astype(np.float32)
        M[:, ai.M_BACK] += np.where(same & (dx_b > 0) & (dx_b < 40), dx_b, 0).astype(np.float32)
        M[:, ai.M_DEATHS] += died_step.astype(np.float32)
        M[:, ai.M_LIVES] = np.where(alive, lives_c.astype(np.float32), M[:, ai.M_LIVES])

        game_over = (busy_c == 1) & (lives_c <= 1)
        bad_now = alive & (game_over | (strict_zero_death & died_step))

        if is_final:
            won_now = alive & (~bad_now) & (((ev_np & 8) != 0) | (ram[:, ai.I_WIN] != 0))
        else:
            won_now = alive & (~bad_now) & ((ord_c > round_ord) | ((ram[:, ai.I_GOAL] == 1) & (half_c >= 60)))

        if np.any(won_now):
            w_idx = np.flatnonzero(won_now)
            for idx in w_idx:
                won[idx] = True
                won_step[idx] = st + 1
            if not is_final:
                s_slots = [ROOT + 1 + int(idx) for idx in w_idx]
                env.place_save(0, torch.tensor(w_idx.tolist(), dtype=torch.int32), torch.tensor(s_slots, dtype=torch.int32))
                for idx, sl in zip(w_idx, s_slots):
                    end_recs[int(idx)] = slotlib.read(env, 0, [sl])
            alive[won_now] = False

        alive &= (~bad_now) & (~done_np) & ((st + 1) < lens)
        prev_ram = ram.copy()

    out = []
    for i in range(n_c):
        ok = bool(won[i])
        st_v = int(won_step[i]) if ok else int(lens[i])
        sc = ai.style_score(style, st_v, M[i]) if ok else -1e12
        out.append(dict(
            ok=ok, steps=st_v, score=float(sc), M=M[i].copy(),
            acts=cand_list[i][:st_v].copy(), end_rec=end_recs.get(i),
        ))
    return out


def mutate_for_style(base: np.ndarray, style: str, rng: np.random.Generator, is_boss: bool) -> np.ndarray:
    """High-contrast trajectory surgery tailored to each of the 8 Adventure Island styles."""
    a = base.copy()
    L = len(a)
    if L < 24:
        return a
    mode = int(rng.integers(0, 5))

    if style == 'fast':
        if mode in (0, 1, 2):
            i0 = int(rng.integers(0, max(1, L - 10)))
            span = int(rng.integers(1, min(30, max(2, L // 10))))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        else:
            i0 = int(rng.integers(0, max(1, L - 20)))
            i1 = min(L, i0 + int(rng.integers(20, max(25, L // 3))))
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg == 3) | (seg == 12), seg + 27, seg)
    elif style == 'attacker':
        # Nonstop rising-edge B pulsing (throws an axe every 2 ticks!) across random/full segments!
        i0 = int(rng.integers(0, max(1, L - 24)))
        i1 = min(L, i0 + int(rng.integers(32, max(40, L // 2))))
        if mode == 4:
            i0, i1 = 0, L
        for t in range(i0, i1):
            if (t - i0) % 2 == 0:
                if a[t] < 27:
                    a[t] += 27
            else:
                if a[t] >= 27:
                    a[t] -= 27
    elif style == 'low-attacker':
        # Strip B (zero axe throws!) or hold B continuously without rising edges (except final boss stretch)
        end_lim = int(L * 0.72) if is_boss else L
        if mode in (0, 1, 2):
            i0 = int(rng.integers(0, max(1, end_lim - 20)))
            i1 = min(end_lim, i0 + int(rng.integers(24, max(30, end_lim // 2))))
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg >= 27, seg - 27, seg)
        elif mode == 3:
            # Make B continuous (no rising edges -> no new axe throws!) over a sprint segment
            i0 = int(rng.integers(0, max(1, end_lim - 20)))
            i1 = min(end_lim, i0 + int(rng.integers(30, max(40, end_lim // 2))))
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg < 27, seg + 27, seg)
        else:
            a[:end_lim] = np.where(a[:end_lim] >= 27, a[:end_lim] - 27, a[:end_lim])
    elif style == 'jumper':
        # Inject pulsed A-jumps (hold A 7 ticks, release 1) & safe pogo hops -> massive air_frac!
        i0 = int(rng.integers(0, max(1, L - 20)))
        i1 = min(L, i0 + int(rng.integers(20, max(28, L // 3))))
        if mode in (0, 1, 2):
            for t in range(i0, i1):
                if (t - i0) % 8 < 7:
                    if (a[t] % 27) < 9:
                        a[t] += 9
                else:
                    if (a[t] % 27) >= 9:
                        a[t] -= 9
        elif mode == 3:
            k = int(rng.integers(2, 6))
            burst = np.tile(np.array([9, 9, 9, 9, 9, 9, 9, 0, 0], dtype=np.int16), k)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            seg = a[i0:i1]
            a[i0:i1] = np.where(seg == 3, 12, np.where(seg == 30, 39, seg))
    elif style == 'grounded':
        # Strip A-jumps in surgical 3-20 tick windows so Higgins stays grounded without falling in pits!
        i0 = int(rng.integers(0, max(1, L - 8)))
        i1 = min(L, i0 + int(rng.integers(3, 22)))
        if mode in (0, 1, 2):
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg % 27) >= 9, seg - 9, seg)
        elif mode == 3:
            # Two simultaneous short jump-strips
            for _ in range(2):
                j0 = int(rng.integers(0, max(1, L - 6)))
                j1 = min(L, j0 + int(rng.integers(3, 16)))
                seg = a[j0:j1]
                a[j0:j1] = np.where((seg % 27) >= 9, seg - 9, seg)
        else:
            seg = a[i0:i1]
            a[i0:i1] = np.where((seg % 27) >= 9, 30, seg)
    elif style == 'explorer':
        # Inject safe left-right sweeps (backtrack_px++) without running out of vitality!
        i0 = int(rng.integers(12, max(13, L - 20)))
        d = int(rng.integers(5, 16))
        if mode in (0, 1, 2):
            burst = np.array([7]*d + [3]*d, dtype=np.int16)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        elif mode == 3:
            burst = np.tile(np.array([7]*6 + [3]*6, dtype=np.int16), int(rng.integers(2, 5)))
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            burst = np.array([16]*min(d, 7) + [7]*max(0, d - 7) + [12]*min(d, 7) + [3]*max(0, d - 7), dtype=np.int16)
            a = np.concatenate([a[:i0], burst, a[i0:]])
    else:
        # careful, collector: fruit-grabbing hops + local splices + idle trimming
        i0 = int(rng.integers(0, max(1, L - 16)))
        if mode in (0, 1):
            span = int(rng.integers(4, 18))
            seg = a[i0:min(L, i0 + span)]
            a[i0:min(L, i0 + span)] = np.where((seg % 27) < 9, seg + 9, seg)
        elif mode == 2:
            span = int(rng.integers(2, 14))
            a = np.concatenate([a[:i0], a[min(L, i0 + span):]])
        elif mode == 3:
            burst = np.array([12]*6 + [3]*4, dtype=np.int16)
            a = np.concatenate([a[:i0], burst, a[i0:]])
        else:
            i1 = min(L, i0 + int(rng.integers(8, 28)))
            pal = ai.make_palettes(style)[int(rng.integers(0, 2))]
            a[i0:i1] = pal[rng.integers(0, 24, size=i1 - i0)]

    return a.astype(np.int16)


def optimize_round_for_style(
    env_e: RlEnv,
    env_s: RlEnv,
    style: str,
    round_ord: int,
    start_rec: dict,
    bb_acts: np.ndarray,
    go_budget_s: float,
    mut_budget_s: float,
    seed: int,
    extra_bbs: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, dict | None, dict]:
    is_boss = ((round_ord % 4) == 3)
    rng = np.random.default_rng(seed + round_ord * 997 + AI_STYLES.index(style) * 10007)

    # 1. Seed with fast backbone + extra completed backbones + global style transforms + phase-aligned prefixes
    all_bbs = [bb_acts] + ([b for b in extra_bbs if b is not None and len(b) > 0] if extra_bbs else [])
    seeds_c = list(all_bbs)
    if style == 'low-attacker' and not is_boss:
        seeds_c.append(np.where(bb_acts >= 27, bb_acts - 27, bb_acts).astype(np.int16))
        seeds_c.append(np.where(bb_acts < 27, bb_acts + 27, bb_acts).astype(np.int16))
    elif style == 'attacker':
        ap = bb_acts.copy()
        ap[0::2] = np.where(ap[0::2] < 27, ap[0::2] + 27, ap[0::2])
        ap[1::2] = np.where(ap[1::2] >= 27, ap[1::2] - 27, ap[1::2])
        seeds_c.append(ap)
    elif style == 'grounded':
        seeds_c.append(np.where((bb_acts % 27) >= 9, bb_acts - 9, bb_acts).astype(np.int16))
    elif style == 'jumper':
        jp = bb_acts.copy()
        for t in range(len(jp)):
            if t % 8 < 7 and (jp[t] % 27) < 9:
                jp[t] += 9
        seeds_c.append(jp)
    for b_cand in all_bbs[:3]:
        for delay in range(1, 10):
            seeds_c.append(np.concatenate([np.zeros(delay, dtype=np.int16), b_cand]))

    res0 = eval_round_batch(env_e, start_rec, seeds_c[:env_e.n], round_ord, style)
    best = None
    for r in res0:
        if r['ok'] and (best is None or r['score'] > best['score']):
            best = r

    # Extra phase shifts across all available backbones if desynced
    if best is None:
        for base_d in (10, 42):
            c2 = [np.concatenate([np.zeros(d, dtype=np.int16), all_bbs[d % len(all_bbs)]]) for d in range(base_d, base_d + env_e.n)]
            for r in eval_round_batch(env_e, start_rec, c2, round_ord, style):
                if r['ok'] and (best is None or r['score'] > best['score']):
                    best = r
            if best is not None:
                break

    # 2. Go-Explore fallback (pre-seeded with all backbone checkpoints!) OR short collector/careful discovery
    run_go = (best is None) or (go_budget_s > 0.0 and style in ('careful', 'collector'))
    if run_go:
        pa = go_budget_s if best is not None else (360.0 if round_ord in (18, 22, 23, 27, 30) else 240.0)
        pb = max(6.0, go_budget_s * 0.35) if best is not None else 6.0
        n_tries = 1 if best is not None else 3
        seed_trajs = []
        for b_cand in all_bbs[:4]:
            seed_trajs.append(b_cand)
            for d_s in (2, 4, 8, 12):
                seed_trajs.append(np.concatenate([np.zeros(d_s, dtype=np.int16), b_cand]))
        for g_att in range(n_tries):
            s_use = style if (best is not None or style == 'careful') else 'fast'
            ga, ge, gi, gok = ai.search_round(
                env_s, s_use, round_ord, start_rec,
                phase_a_max_s=pa, phase_b_s=pb, seed=seed + 555 + g_att * 7919,
                seed_trajs=seed_trajs if best is None else None,
            )
            if gok and len(ga) > 0:
                gres = eval_round_batch(env_e, start_rec, [ga], round_ord, style)[0]
                if gres['ok'] and (best is None or gres['score'] > best['score']):
                    best = gres
                    if n_tries > 1:
                        break

    if best is None:
        raise RuntimeError(f'[{style}] {round_ord//4+1}-{round_ord%4+1}: neither backbone nor Go-Explore cleared round!')

    # 3. Parallel trajectory-surgery hill-climb on `best` (32 candidates/batch)
    t0 = time.time()
    while (time.time() - t0) < mut_budget_s:
        cands = [mutate_for_style(best['acts'], style, rng, is_boss) for _ in range(env_e.n)]
        res_list = eval_round_batch(env_e, start_rec, cands, round_ord, style)
        for r in res_list:
            if r['ok'] and r['score'] > best['score'] + 1e-6:
                best = r

    M = best['M']
    lv = max(1.0, float(M[ai.M_LIVE]))
    info = dict(
        round=f'{round_ord//4+1}-{round_ord%4+1}',
        steps=int(best['steps']),
        score=float(best['score']),
        live=lv,
        vitality_mean=float(M[ai.M_VIT] / lv),
        food_eaten=float(M[ai.M_FOOD]),
        axes_thrown=float(M[ai.M_AXES]),
        air_frac=float(M[ai.M_AIR] / lv),
        backtrack_px=float(M[ai.M_BACK]),
        deaths=float(M[ai.M_DEATHS]),
        lives_end=float(M[ai.M_LIVES]),
    )
    return best['acts'], best['end_rec'], info


def run_style_worker(args_tuple):
    style, backbone_dir, out_root, go_s, mut_s, seed, omp_threads = args_tuple
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = str(omp_threads)
    torch.set_num_threads(omp_threads)

    lib_path = REPO / 'rl/build/librlenv_cpu.so'
    style_dir = Path(out_root) / style
    style_dir.mkdir(parents=True, exist_ok=True)
    bdir = Path(backbone_dir)

    try:
        e_init = RlEnv(
            {'adventureisland': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        e_init.start()
        e_init.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
        cur_rec = slotlib.read(e_init, 0, [64])
        del e_init

        env_e = RlEnv(
            {'adventureisland': 32}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
            level_cap=128, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_e.bind_ram(AI_RAM_ADDRS)

        env_s = RlEnv(
            {'adventureisland': 64}, device='cpu', seed=seed + 29, sticky=False, idle_max=0, dropout=False,
            level_cap=4096, level_slots=64, pictures=False, lib_path=lib_path
        )
        env_s.bind_ram(AI_RAM_ADDRS)

        all_acts: list[np.ndarray] = []
        round_summaries = []
        window_recs = [cur_rec]
        window_offsets = [0]

        for r_ord in range(N_ROUNDS):
            ckpt_end = style_dir / f'opt_round_{r_ord:02d}_end.npz'
            ckpt_acts = style_dir / f'opt_round_{r_ord:02d}_acts.npy'
            ckpt_meta = style_dir / f'opt_round_{r_ord:02d}_meta.json'

            if ckpt_acts.exists() and ckpt_meta.exists() and (r_ord == N_ROUNDS - 1 or ckpt_end.exists()):
                z_acts = np.load(ckpt_acts).astype(np.int16)
                z_info = json.loads(ckpt_meta.read_text())
                all_acts.append(z_acts)
                round_summaries.append(z_info)
                if r_ord < N_ROUNDS - 1:
                    cur_rec = dict(np.load(ckpt_end))
                    window_recs.append(cur_rec)
                    window_offsets.append(sum(len(x) for x in all_acts))
                print(f'[ai-opt:{style:12s}] Loaded cached {r_ord//4+1}-{r_ord%4+1} ({len(z_acts)} decs)', flush=True)
                continue

            bb_acts = np.load(bdir / f'round_{r_ord:02d}_acts.npy').astype(np.int16)
            extra_bbs = []
            for peer in ('explorer', 'attacker', 'fast', 'low-attacker'):
                if peer == style:
                    continue
                pp = Path(out_root) / peer / f'opt_round_{r_ord:02d}_acts.npy'
                if pp.exists():
                    extra_bbs.append(np.load(pp).astype(np.int16))
            z_acts, end_rec, z_info = optimize_round_for_style(
                env_e, env_s, style, r_ord, cur_rec, bb_acts,
                go_budget_s=go_s, mut_budget_s=mut_s, seed=seed,
                extra_bbs=extra_bbs,
            )
            print(
                f'[ai-opt:{style:12s}] {z_info["round"]} DONE | steps={z_info["steps"]:4d} vit={z_info["vitality_mean"]:.2f} '
                f'fd={z_info["food_eaten"]:2.0f} ax={z_info["axes_thrown"]:3.0f} air={z_info["air_frac"]:.2f} '
                f'bk={z_info["backtrack_px"]:4.0f} d={z_info["deaths"]:.0f}',
                flush=True,
            )
            if r_ord < N_ROUNDS - 1:
                trans_acts, next_start_rec = ai.build_transition_actions(end_rec, r_ord + 1, lib_path)
                z_full = np.concatenate([z_acts, trans_acts])
                np.save(ckpt_acts, z_full)
                np.savez(ckpt_end, **next_start_rec)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_full)
                round_summaries.append(z_info)
                cur_rec = next_start_rec
                window_recs.append(cur_rec)
                window_offsets.append(sum(len(x) for x in all_acts))
            else:
                np.save(ckpt_acts, z_acts)
                ckpt_meta.write_text(json.dumps(z_info, indent=2))
                all_acts.append(z_acts)
                round_summaries.append(z_info)

        del env_e, env_s

        full_route = np.concatenate(all_acts).astype(np.int16)
        ev_chk = RlEnv(
            {'adventureisland': 1}, device='cpu', seed=0, sticky=False, idle_max=0, dropout=False,
            level_cap=68, level_slots=64, pictures=False, lib_path=lib_path
        )
        ev_chk.bind_ram([0x46])
        ev_chk.set_allow_skip(False)
        ev_chk.start()
        won_v = False
        used = 0
        for a in full_route:
            ev_chk.actions[0] = int(a)
            ev_chk.step()
            used += 1
            if int(ev_chk.ram[0, 0].item()) != 0 or (int(ev_chk.events[0].item()) & 8):
                won_v = True
                break
            if bool(ev_chk.done[0].item()):
                if int(ev_chk.info[0].numpy()[2]) == 2:
                    won_v = True
                break
        del ev_chk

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
        summary = dict(style=style, won=bool(won_v), decisions=int(len(full_route)), rounds=round_summaries)
        (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f'[ai-opt:{style:12s}] === COMPLETE! power-on won={won_v} decs={len(full_route)} ===', flush=True)
        return style, won_v, len(full_route)
    except Exception:
        traceback.print_exc()
        return style, False, 0


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone-dir', type=Path, default=REPO / 'runs/rl/adventureisland/diverse_routes/fast')
    ap.add_argument('--out-root', type=Path, default=REPO / 'runs/rl/adventureisland/diverse_routes')
    ap.add_argument('--styles', nargs='+', default=list(AI_STYLES))
    ap.add_argument('--max-workers', type=int, default=8)
    ap.add_argument('--threads-per-worker', type=int, default=5)
    ap.add_argument('--go-s', type=float, default=16.0)
    ap.add_argument('--mut-s', type=float, default=14.0)
    ap.add_argument('--seed', type=int, default=300)
    args = ap.parse_args()

    nw = min(args.max_workers, len(args.styles))
    print(f'Launching {len(args.styles)} Adventure Island Pass-2 optimizers ({nw} workers x {args.threads_per_worker} OMP = {nw*args.threads_per_worker} CPU threads, 0% GPU)...', flush=True)
    work = [(s, str(args.backbone_dir), str(args.out_root), args.go_s, args.mut_s, args.seed, args.threads_per_worker) for s in args.styles]
    ctx = mp.get_context('spawn')
    with ctx.Pool(processes=nw) as pool:
        results = pool.map(run_style_worker, work)
    print('\n=== ALL ADVENTURE ISLAND PASS-2 WORKERS FINISHED ===', flush=True)
    for st, ok, decs in results:
        print(f'  {st:14s} | won={ok} | {decs}', flush=True)


if __name__ == '__main__':
    main()
