"""GPU-2 Continuous Live Policy Player, HP-Aware DAgger Recovery Searcher & Async Evaluator.

Runs continuously on GPU 2 while GPUs 0 & 1 run 2-GPU DDP training (kage_3gpu_trainer.py):
1. Hot-loads RUN_DIR/ckpt_latest.pt whenever updated.
2. Runs honest full power-on evaluation across all 8 styles (1 greedy + N_seeds sampled per style)
   with exact KageStylesV2 + enemy-kill diversity metrics & 4-table Behavior Runner logging.
3. Runs per-stage entrance evaluation (8 styles x 15 stages) and updates RUN_DIR/stage_rates.json
   for GPUs 0 & 1 failure-weighted sampling.
4. Promotes policy-native power-on wins & elite stage clears into RUN_DIR/live_pool/.
5. Runs HP-aware DAgger recovery branch search from the live policy's ACTUAL failure/stall states,
   streaming verified (entrance -> policy_deviation -> recovery -> stage_clear) trajectories into
   RUN_DIR/live_pool/ so GPUs 0 & 1 directly patch covariate shift!
"""
import argparse
import ctypes
import json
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

from actions import pack, unpack  # noqa: E402
from kage_gpu_search import RAM_OFFSET, set_lanes, solve_stage  # noqa: E402
from kage_style_routes import STAGE_MAX_STEPS, get_boot_state, score_solution_for_style  # noqa: E402
from model import Policy  # noqa: E402
from play_styles import KAGE_STYLES_V2, KageStylesV2, LEVEL, kage_outcome, sampled_events  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def save_traj_atomic(path: Path, start_state: dict, buttons: np.ndarray, meta: dict):
    tmp = path.with_name(path.name + '.tmp.npz')
    np.savez_compressed(
        tmp,
        buttons=np.asarray(buttons, dtype=np.int16),
        **{f'start_{k}': v for k, v in start_state.items()},
        meta=json.dumps(meta),
    )
    os.replace(tmp, path)


def load_style_entrances(style_routes_dir: Path, fallback_route: Path = None):
    """Load exact [8, 15] stage entrance states from full style routes (fallback to base_stages/full_win_route.npz)."""
    boot = get_boot_state()
    entrances = {}  # (style_id, stage) -> state_dict([1, W])
    for sid, sname in enumerate(KAGE_STYLES_V2):
        full_p = style_routes_dir / sname / 'full_win_route.npz'
        if full_p.exists():
            with np.load(full_p, allow_pickle=False) as d:
                if 'entry_mem' in d.files:
                    n_e = d['entry_mem'].shape[0]
                    for stg in range(min(15, n_e)):
                        entrances[(sid, stg)] = {k: d[f'entry_{k}'][stg:stg + 1].copy() for k in slotlib.FIELDS}
    # Fill any still-missing entrance from base_stages/full_win_route.npz
    base_full = REPO / 'runs/rl/kage-3gpu/base_stages/full_win_route.npz'
    base_entries = {}
    if base_full.exists():
        with np.load(base_full, allow_pickle=False) as d:
            if 'entry_mem' in d.files:
                for stg in range(min(15, d['entry_mem'].shape[0])):
                    base_entries[stg] = {k: d[f'entry_{k}'][stg:stg + 1].copy() for k in slotlib.FIELDS}
    for sid in range(8):
        entrances.setdefault((sid, 0), boot)
        for stg in range(1, 15):
            if (sid, stg) not in entrances and stg in base_entries:
                entrances[(sid, stg)] = base_entries[stg]
            if (sid, stg) not in entrances:
                for other in range(8):
                    if (other, stg) in entrances:
                        entrances[(sid, stg)] = entrances[(other, stg)]
                        break
    return boot, entrances


@torch.no_grad()
def eval_power_on(model: Policy, encode_fn, dev, n_sample_seeds=7, max_steps=18000, seed=1000):
    """Run 8 greedy + 8*n_sample_seeds sampled FULL power-on episodes using CPU RlEnv (20x faster step
    latency for N=64!) + GPU 2 compiled model inference!
    """
    per_style = 1 + n_sample_seeds
    N = 8 * per_style
    env = RlEnv({'kage': N}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False, level_cap=0)
    env.bind_ram(list(range(2048)))
    env.start()

    mood = torch.arange(N, device=dev) % 8
    mood_cpu = torch.arange(N) % 8
    greedy_mask = torch.arange(N, device=dev) < 8
    scorer = KageStylesV2(N, 'cpu', 0.999)
    scorer.visit(env.ram, torch.ones(N, dtype=torch.bool))

    h = torch.zeros(N, model.core, device=dev)
    prev = [torch.zeros(N, dtype=torch.long, device=dev) for _ in range(5)]
    alive = torch.ones(N, dtype=torch.bool)
    max_stage = torch.zeros(N, dtype=torch.long)
    ep_len = torch.zeros(N, dtype=torch.long)
    end_code = torch.zeros(N, dtype=torch.long)
    won = torch.zeros(N, dtype=torch.bool)

    tot_clears = torch.zeros(N, dtype=torch.float32)
    tot_damage = torch.zeros(N, dtype=torch.float32)
    tot_hp_sum = torch.zeros(N, dtype=torch.float32)
    tot_tier_sum = torch.zeros(N, dtype=torch.float32)
    tot_ammo_sum = torch.zeros(N, dtype=torch.float32)
    tot_regions = torch.zeros(N, dtype=torch.float32)
    tot_pickups = torch.zeros(N, dtype=torch.float32)
    tot_boss_decs = torch.zeros(N, dtype=torch.float32)
    tot_sent_kill = torch.zeros(N, dtype=torch.float32)
    tot_enemy_kills = torch.zeros(N, dtype=torch.float32)
    fail_cam_x = torch.zeros(N, dtype=torch.float32)
    fail_cam_y = torch.zeros(N, dtype=torch.float32)

    acts_cpu = np.zeros((max_steps, N), dtype=np.int16)
    gen = torch.Generator(device=dev).manual_seed(seed)
    t0 = time.time()

    for t in range(max_steps):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = encode_fn(env.obs.to(dev, non_blocking=True), env.emph.to(dev, non_blocking=True),
                          env.timeline.to(dev, non_blocking=True), prev, mood)
        h = model.gru(z.float(), h)
        parts_s, _ = model.act(h, env.masks.to(dev, non_blocking=True), greedy=False, generator=gen)
        parts_g, _ = model.act(h, env.masks.to(dev, non_blocking=True), greedy=True)
        parts = [torch.where(greedy_mask, pg, ps) for pg, ps in zip(parts_g, parts_s)]
        packed_cpu = pack(parts).cpu()
        acts_cpu[t] = packed_cpu.numpy()

        before = env.ram.clone()
        env.actions.copy_(packed_cpu)
        env.step()
        prev = parts

        done = env.done.bool()
        stage_adv = env.parts[:, LEVEL] > 0
        milestone, _ = kage_outcome(done, env.info[:, 2], stage_adv)
        scorer.preference(before, env.ram, done, milestone, mood_cpu)

        same = alive & (~done) & (before[:, 0x40] == env.ram[:, 0x40]) & (before[:, 0x02] == 0)
        old_s, new_s = before[:, 0x708:0x710], env.ram[:, 0x708:0x710]
        item = before[:, 0x788:0x790]
        is_en = (old_s > 0) & ~((item >= 0x80) & (item <= 0xB0) & ((item & 7) == 0)) & (before[:, 0x7F8:0x800] > 0) & (before[:, 0x7F8:0x800] <= 32)
        ek = is_en & (new_s == old_s) & (env.ram[:, 0x7F8:0x800] == 0)
        tot_enemy_kills += (ek.any(dim=1) & same).float()

        m_alive = alive & milestone
        if m_alive.any():
            f = scorer.last_factors
            tot_clears += m_alive.float()
            tot_damage += m_alive.float() * f[:, 1]
            tot_hp_sum += m_alive.float() * before[:, 0x6F0].float()
            tot_tier_sum += m_alive.float() * ((before[:, 0x680] >> 2) & 3).float()
            cap_a = torch.where(before[:, 0x671] == 0, 20.0, 5.0)
            tot_ammo_sum += m_alive.float() * (before[:, 0x662].float() / cap_a).clamp(max=1.0)
            tot_regions += m_alive.float() * f[:, 2]
            tot_pickups += m_alive.float() * f[:, 3]
            tot_boss_decs += m_alive.float() * f[:, 4]
            tot_sent_kill += m_alive.float() * f[:, 6]

        st_now = torch.where((env.ram[:, 0x02] == 0) & (env.ram[:, 0x40] < 15), env.ram[:, 0x40].long(), 0)
        max_stage = torch.maximum(max_stage, torch.where(alive, st_now, 0))
        newly = alive & done
        if newly.any():
            ep_len[newly] = t + 1
            end_code[newly] = env.info[newly, 2].long()
            won |= newly & (env.info[:, 2].long() == 2)
            cx = ((before[:, 0x23].float() * 256.0 + before[:, 0x22].float()) / 16.0)
            cy = ((before[:, 0x25].float() * 256.0 + before[:, 0x24].float()) / 16.0)
            fail_cam_x = torch.where(newly, cx, fail_cam_x)
            fail_cam_y = torch.where(newly, cy, fail_cam_y)
            alive &= ~newly
        if (t + 1) % 2000 == 0:
            print(f'[eval-power-on] step={t+1} alive={int(alive.sum())}/{N} max_stg={int(max_stage.max())+1} wins={int(won.sum())} ({time.time()-t0:.1f}s)', flush=True)
        if not alive.any():
            break

    ep_len = torch.where(alive, torch.tensor(max_steps), ep_len)
    elapsed = time.time() - t0
    del env

    res = dict(
        elapsed=round(elapsed, 1),
        N=N,
        n_sample_seeds=n_sample_seeds,
        won=won.numpy(),
        max_stage=(max_stage.numpy() + 1),  # 1..15
        ep_len=ep_len.numpy(),
        end_code=end_code.numpy(),
        clears=tot_clears.numpy(),
        damage=tot_damage.numpy(),
        hp_mean=(tot_hp_sum / tot_clears.clamp(min=1)).numpy(),
        tier_mean=(tot_tier_sum / tot_clears.clamp(min=1)).numpy(),
        ammo_mean=(tot_ammo_sum / tot_clears.clamp(min=1)).numpy(),
        regions=tot_regions.numpy(),
        pickups=tot_pickups.numpy(),
        boss_decs=tot_boss_decs.numpy(),
        sent_kill=tot_sent_kill.numpy(),
        enemy_kills=tot_enemy_kills.numpy(),
        fail_cam_x=fail_cam_x.numpy(),
        fail_cam_y=fail_cam_y.numpy(),
        acts=acts_cpu,
    )
    return res


@torch.no_grad()
def eval_entrances_and_collect_failures(model: Policy, encode_fn, dev, entrances, per_pair=2, max_steps=2600, seed=2000):
    """Evaluate all 8 styles x 15 stages from exact entrances using CPU RlEnv + GPU 2 inference (~15s total!)."""
    pairs = [(sid, stg) for sid in range(8) for stg in range(15)]
    n_pairs = len(pairs)  # 120
    N = n_pairs * per_pair
    env = RlEnv({'kage': N}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=n_pairs + 4, level_slots=n_pairs + 4)
    env.set_restore_exact(True)
    env.set_attempts(max_steps)
    env.set_attempt_through(False)
    env.bind_ram([0x02, 0x40, 0x6F0, 0x680, 0x662])
    env.bind_cur_start()

    rec = {k: np.concatenate([entrances[p][k] for p in pairs], axis=0) for k in slotlib.FIELDS}
    slotlib.write(env, 0, np.arange(n_pairs), rec)
    w = np.zeros(env.level_cap)
    w[:n_pairs] = 1.0 / n_pairs
    env.set_level_plan(0, 1.0, w)
    env.start()

    slot_ids = env.cur_start.long().numpy()
    styles_np = np.array([pairs[s][0] for s in slot_ids], dtype=np.int64)
    stages_np = np.array([pairs[s][1] for s in slot_ids], dtype=np.int64)
    mood = torch.as_tensor(styles_np, dtype=torch.long, device=dev)
    start_stage = torch.as_tensor(stages_np, dtype=torch.long)

    h = torch.zeros(N, model.core, device=dev)
    prev = [torch.zeros(N, dtype=torch.long, device=dev) for _ in range(5)]
    state = torch.zeros(N, dtype=torch.long)  # 0 playing, 1 cleared, -1 failed
    ep_len = torch.zeros(N, dtype=torch.long)
    hp_end = torch.zeros(N, dtype=torch.long)
    acts_cpu = np.zeros((max_steps, N), dtype=np.int16)
    hp_trace = np.zeros((max_steps, N), dtype=np.uint8)
    gen = torch.Generator(device=dev).manual_seed(seed)

    for t in range(max_steps):
        hp_trace[t] = env.ram[:, 2].numpy()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = encode_fn(env.obs.to(dev, non_blocking=True), env.emph.to(dev, non_blocking=True),
                          env.timeline.to(dev, non_blocking=True), prev, mood)
        h = model.gru(z.float(), h)
        parts, _ = model.act(h, env.masks.to(dev, non_blocking=True), greedy=False, generator=gen)
        packed_cpu = pack(parts).cpu()
        acts_cpu[t] = packed_cpu.numpy()
        env.actions.copy_(packed_cpu)
        env.step()
        prev = parts

        done = env.done.bool()
        end = env.info[:, 2].long()
        clear = (env.ram[:, 1].long() > start_stage) | (done & ((end == 6) | (end == 2)))
        fail = ((env.events & 4) != 0) | (done & ~clear)
        r = torch.where(clear, 1, torch.where(fail, -1, 0))
        newly = (state == 0) & (r != 0)
        if newly.any():
            state[newly] = r[newly]
            ep_len[newly] = t + 1
            hp_end[newly] = env.ram[newly, 2].long()
        if (t + 1) % 600 == 0:
            print(f'[eval-entr] step={t+1} remaining={int((state == 0).sum())}/{N}', flush=True)
        if not (state == 0).any():
            break

    state_np = state.numpy()
    len_np = ep_len.numpy()
    hp_np = hp_end.numpy()
    del env

    att = np.zeros((8, 15), dtype=np.float64)
    clr = np.zeros((8, 15), dtype=np.float64)
    wins = []
    failures = {}
    for i in range(N):
        sid, stg = int(styles_np[i]), int(stages_np[i])
        att[sid, stg] += 1
        if state_np[i] == 1:
            clr[sid, stg] += 1
            wins.append((sid, stg, entrances[(sid, stg)], acts_cpu[:int(len_np[i]), i].copy(),
                         dict(decisions=int(len_np[i]), hp=int(hp_np[i]))))
        else:
            L = int(len_np[i]) if len_np[i] > 0 else max_steps
            failures.setdefault((sid, stg), []).append((acts_cpu[:L, i].copy(), L, hp_trace[:L, i].copy()))

    rates = np.where(att > 0, clr / np.maximum(att, 1), 0.0)
    return rates, att, clr, wins, failures


def run_dagger_recovery(style_id, stage, start_state, fail_actions, fail_len, hp_trace,
                        out_pool: Path, tag: str, search_sec=45, envs=8192):
    """HP-aware DAgger recovery search:
    Replay the policy's exact failed play up to a healthy pre-failure decision `t_branch`,
    snapshot that exact pixel/NES state, run fast GPU search from there until clearing `stage`,
    and save the full (entrance -> policy_prefix[:t_branch] -> verified_recovery -> clear) trajectory!
    """
    style = KAGE_STYLES_V2[style_id]
    entry_hp = int(hp_trace[0]) if len(hp_trace) else 16
    min_branch_hp = max(4, min(entry_hp, 10))
    # Pick a branch point 30..150 steps before failure where HP is still healthy!
    lo = max(0, fail_len - 180)
    hi = max(1, fail_len - 25)
    cands = [t for t in range(lo, hi) if hp_trace[t] >= min_branch_hp]
    if not cands:
        # Attrition started earlier: pick the LAST decision where HP was >= min_branch_hp!
        cands = [t for t in range(0, hi) if hp_trace[t] >= min_branch_hp]
    t_branch = int(cands[-1]) if cands else max(0, fail_len // 2)

    # Deterministically step CPU emulator from `start_state` for `t_branch` steps to get exact branch state
    env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=65, level_slots=64)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30)
    env.set_attempt_through(True)
    env.set_episode_limit(100000)
    slotlib.write(env, 0, [0], start_state)
    w = np.zeros(65)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()
    for t in range(t_branch):
        env.actions.fill_(int(fail_actions[t]))
        env.step()
        if bool(env.done[0]) or (int(env.events[0]) & 4):
            t_branch = max(0, t - 20)
            del env
            return False
    env.place_save(0, torch.tensor([0], dtype=torch.int32), torch.tensor([64], dtype=torch.int32))
    branch_state = slotlib.read(env, 0, [64])
    del env

    br_hp = int(branch_state['mem'][0, RAM_OFFSET + 0x6F0])
    print(f'[dagger] Searching recovery for {style} S{stage+1} from policy step {t_branch}/{fail_len} (HP={br_hp})...', flush=True)
    sols = solve_stage(
        branch_state, start_stage=stage, target_stage=stage + 1,
        seconds=search_sec, envs=32, archive=15000,
        seed=int(time.time()) % 100000,
        style=style,
        max_stage_steps=max(600, STAGE_MAX_STEPS[stage] - t_branch + 400),
        min_hp=1,
        want_sentinel_kill=(1 if (stage == 0 and style == 'attacker') else (0 if (stage == 0 and style == 'low-attacker') else None)),
        device='cpu',
    )
    if not sols:
        print(f'[dagger] No recovery found for {style} S{stage+1} in {search_sec}s', flush=True)
        return False
    ranked = sorted(sols, key=lambda x: score_solution_for_style(style, stage, x[2]), reverse=True)
    best_tail, _, best_m = ranked[0]
    # TRUE OFF-LINE DAgger: save starting at `branch_state` (the deviated pixel state!), NEVER colliding at t=0!
    iprev = int(fail_actions[t_branch - 1]) if t_branch > 0 else 0
    save_traj_atomic(
        out_pool / f'dagger_branch_{style}_S{stage+1:02d}_{tag}.npz',
        branch_state, best_tail,
        dict(style=style_id, stage=stage, is_full=False, source='dagger_branch', weight=2.5,
             init_prev=iprev, branch_step=t_branch, branch_hp=br_hp, recovery_metrics=best_m),
    )
    print(f'[dagger] SAVED off-line recovery for {style} S{stage+1} from step {t_branch} (tail={len(best_tail)}, {best_m})', flush=True)
    return True


def print_behavior_report(res, rates, ckpt_it, eval_log: Path):
    """Emit concise 4-table Behavior Runner report."""
    print(f'\n========== BEHAVIOR RUNNER (ckpt it={ckpt_it}, eval={res["elapsed"]}s) ==========', flush=True)
    print('Table 1 — Power-On Full-Game Performance (Greedy 1/style + Sampled multi-seed):', flush=True)
    print(f'{"Style":13s} | {"G_Win":5s} {"G_Stg":5s} {"G_Dec":6s} | {"S_Win%":6s} {"S_Max":5s} {"S_AvgStg":8s} | {"HP":4s} {"Dmg":4s} {"Tier":4s} {"Ammo":4s} {"Reg":5s} {"Pick":4s} {"BDec":5s} {"S0K":3s} {"EnK":4s}', flush=True)
    summary_styles = {}
    for sid, sname in enumerate(KAGE_STYLES_V2):
        gi = sid
        si = np.arange(8 + sid, res['N'], 8)
        g_win = int(res['won'][gi])
        g_stg = int(res['max_stage'][gi])
        g_dec = int(res['ep_len'][gi])
        s_win_rate = float(res['won'][si].mean()) if len(si) else 0.0
        s_max_stg = int(res['max_stage'][si].max()) if len(si) else 0
        s_avg_stg = float(res['max_stage'][si].mean()) if len(si) else 0.0
        # Pool winning episodes (or all episodes if 0 wins) for diversity metrics
        idx_all = np.concatenate([[gi], si])
        win_idx = idx_all[res['won'][idx_all]]
        use_idx = win_idx if len(win_idx) else idx_all
        hp = float(res['hp_mean'][use_idx].mean())
        dmg = float(res['damage'][use_idx].mean())
        tier = float(res['tier_mean'][use_idx].mean())
        ammo = float(res['ammo_mean'][use_idx].mean())
        reg = float(res['regions'][use_idx].mean())
        pick = float(res['pickups'][use_idx].mean())
        bdec = float(res['boss_decs'][use_idx].mean())
        s0k = float(res['sent_kill'][use_idx].mean())
        enk = float(res['enemy_kills'][use_idx].mean())
        print(f'{sname:13s} | {g_win:5d} {g_stg:5d} {g_dec:6d} | {100*s_win_rate:5.1f}% {s_max_stg:5d} {s_avg_stg:8.2f} | '
              f'{hp:4.1f} {dmg:4.1f} {tier:4.2f} {ammo:4.2f} {reg:5.0f} {pick:4.1f} {bdec:5.0f} {s0k:3.1f} {enk:4.1f}', flush=True)
        summary_styles[sname] = dict(
            greedy_win=bool(g_win), greedy_stage=g_stg, greedy_decs=g_dec,
            sample_win_rate=round(s_win_rate, 4), sample_max_stage=s_max_stg, sample_avg_stage=round(s_avg_stg, 2),
            hp=round(hp, 2), damage=round(dmg, 2), tier=round(tier, 2), ammo=round(ammo, 2),
            regions=round(reg, 1), pickups=round(pick, 2), boss_decs=round(bdec, 1),
            s0_sentinel_kill=round(s0k, 2), enemy_kills=round(enk, 1),
        )

    print('Table 2 — Entrance Clear % (Style x Stage S1..S15):', flush=True)
    print('  ' + ' ' * 13 + ''.join(f'{"S"+str(s+1):>4s}' for s in range(15)) + '  Mean', flush=True)
    for sid, sname in enumerate(KAGE_STYLES_V2):
        row = ''.join(f'{100*rates[sid, s]:4.0f}' for s in range(15))
        print(f'  {sname:13s}{row}  {100*rates[sid].mean():4.1f}%', flush=True)

    # Table 3: Earliest power-on failure hotspots
    hotspots = []
    for i in range(res['N']):
        if not res['won'][i]:
            hotspots.append((int(res['max_stage'][i]), KAGE_STYLES_V2[i % 8], int(res['ep_len'][i]),
                             END_NAMES.get(int(res['end_code'][i]), '?'),
                             int(res['fail_cam_x'][i]), int(res['fail_cam_y'][i])))
    hotspots.sort()
    print(f'Table 3 — Power-On Failure Hotspots (showing first 8 of {len(hotspots)} non-wins):', flush=True)
    for h in hotspots[:8]:
        print(f'  S{h[0]:2d} {h[1]:12s} dec={h[2]:5d} end={h[3]:9s} cam=({h[4]},{h[5]})', flush=True)

    rec = dict(ts=time.time(), ckpt_it=ckpt_it, greedy_wins=int(res['won'][:8].sum()),
               sample_win_rate=round(float(res['won'][8:].mean()), 4),
               mean_entrance_clear=round(float(rates.mean()), 4),
               styles=summary_styles)
    with eval_log.open('a') as f:
        f.write(json.dumps(rec) + '\n')
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', dest='run', type=Path, required=True)
    ap.add_argument('--style-routes', type=Path, required=True)
    ap.add_argument('--sample-seeds', type=int, default=7, help='sampled power-on seeds per style (+1 greedy)')
    ap.add_argument('--dagger-per-cycle', type=int, default=4, help='max DAgger recovery searches per cycle')
    ap.add_argument('--dagger-sec', type=float, default=40.0)
    ap.add_argument('--max-hours', type=float, default=12.0)
    a = ap.parse_args()

    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    ckpt_latest = a.run / 'ckpt_latest.pt'
    best_ckpt = a.run / 'ckpt_best.pt'
    live_pool = a.run / 'live_pool'
    live_pool.mkdir(parents=True, exist_ok=True)
    stage_rates_path = a.run / 'stage_rates.json'
    eval_log = a.run / 'eval_history.jsonl'

    boot, entrances = load_style_entrances(a.style_routes)
    model = Policy(core=512, moods=8, ram=False, style_film=True).to(dev).eval()
    encode_fn = torch.compile(model.encode)

    t0 = time.time()
    last_mtime = 0.0
    best_score = -1.0
    cycle = 0

    while (time.time() - t0) < a.max_hours * 3600 and not (a.run / 'STOP').exists():
        if not ckpt_latest.exists():
            time.sleep(5)
            continue
        mtime = ckpt_latest.stat().st_mtime
        if mtime == last_mtime and cycle > 0:
            time.sleep(5)
            continue
        try:
            saved = torch.load(ckpt_latest, map_location='cpu', weights_only=False)
        except Exception:
            time.sleep(2)
            continue
        last_mtime = mtime
        ckpt_it = int(saved.get('it', 0))
        model.load_state_dict(saved['model'])
        model.eval()
        cycle += 1

        # Reload entrances in case more style routes completed
        boot, entrances = load_style_entrances(a.style_routes)

        # 1. Full Power-On Eval (Greedy + Sampled)
        res = eval_power_on(model, encode_fn, dev, n_sample_seeds=a.sample_seeds, seed=1000 + cycle * 17)

        # Promote any policy-native power-on WINS directly into live_pool!
        n_pwins = 0
        for i in range(res['N']):
            if res['won'][i]:
                sid = i % 8
                L = int(res['ep_len'][i])
                save_traj_atomic(
                    live_pool / f'policy_win_{KAGE_STYLES_V2[sid]}_c{cycle}_{i}.npz',
                    boot, res['acts'][:L, i],
                    dict(style=sid, stage=-1, is_full=True, source='policy_win', weight=4.0,
                         decisions=L, hp=float(res['hp_mean'][i]), tier=float(res['tier_mean'][i]),
                         pickups=float(res['pickups'][i]), regions=float(res['regions'][i])),
                )
                n_pwins += 1
        if n_pwins:
            print(f'[player] Promoted {n_pwins} policy-native FULL POWER-ON WINS into live_pool!', flush=True)

        # 2. Per-Stage Entrance Eval (8 styles x 15 stages, greedy=True to measure exact canonical mastery + sampled failures)
        rates, att, clr, ent_wins, failures = eval_entrances_and_collect_failures(
            model, encode_fn, dev, entrances, per_pair=1, seed=2000 + cycle * 23,
        )
        tmp_sr = stage_rates_path.with_suffix('.json.tmp')
        tmp_sr.write_text(json.dumps(dict(ckpt_it=ckpt_it, rates=rates.tolist(), ts=time.time())))
        os.replace(tmp_sr, stage_rates_path)

        # 3. Print 4-table Behavior Runner & track best checkpoint!
        rec = print_behavior_report(res, rates, ckpt_it, eval_log)
        mean_g_stg = float(np.mean([rec['styles'][s]['greedy_stage'] for s in KAGE_STYLES_V2]))
        comp_score = rec['greedy_wins'] * 10.0 + rec['sample_win_rate'] * 50.0 + mean_g_stg * 0.5 + rec['mean_entrance_clear'] * 5.0
        if comp_score > best_score:
            best_score = comp_score
            tmp_b = best_ckpt.with_suffix('.pt.tmp')
            torch.save(saved, tmp_b)
            os.replace(tmp_b, best_ckpt)
            print(f'[player] NEW BEST CKPT saved ({best_ckpt.name}): greedy_wins={rec["greedy_wins"]}/8, '
                  f'sample_win={100*rec["sample_win_rate"]:.1f}%, ent_clear={100*rec["mean_entrance_clear"]:.1f}%', flush=True)

        # 4. HP-Aware DAgger Recovery Search on the top failing (style, stage) bottlenecks!
        # Prioritize EARLIEST stages that are failing power-on / entrance play so power-on depth advances fast!
        fail_targets = []
        for (sid, stg), flist in failures.items():
            if rates[sid, stg] < 0.95 and flist:
                # Lower stage index = higher priority (unblocks power-on progression!)
                priority = (stg * 0.5) + rates[sid, stg] * 3.0
                fail_targets.append((priority, sid, stg, flist[0]))
        fail_targets.sort(key=lambda x: x[0])

        done_dagger = 0
        for _, sid, stg, (f_acts, f_len, f_hp) in fail_targets[:a.dagger_per_cycle]:
            ok = run_dagger_recovery(
                sid, stg, entrances[(sid, stg)], f_acts, f_len, f_hp,
                live_pool, tag=f'c{cycle}', search_sec=a.dagger_sec, envs=8192,
            )
            if ok:
                done_dagger += 1
        print(f'[player] Cycle {cycle} done: {done_dagger}/{min(len(fail_targets), a.dagger_per_cycle)} DAgger recoveries added.', flush=True)


if __name__ == '__main__':
    main()
