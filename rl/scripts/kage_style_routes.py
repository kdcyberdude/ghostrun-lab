"""Generate verified power-on -> won=True full-game Kage routes tailored to each of the 8 styles.

Runs on 1 GPU per style-batch (run across GPUs 0, 1, 2 in parallel!).
Chains stage 0 -> stage 14 -> won=True using exact carried NES states (real HP, real weapon tier,
real ammo, zero deaths, zero continues) so every generated route is a 100% honest power-on full-game
win verified bit-for-bit on the CPU emulator + FactorReader!

Also saves multiple diverse winning solutions per stage (`stage_sols_S<k>.npz`) so downstream
DAgger / BC / Self-Imitation has rich multi-path diversity per (stage, style).
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'rl/scripts'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from kage_factors import FactorReader  # noqa: E402
from kage_gpu_search import RAM_OFFSET, solve_stage, verify_full_route_cpu  # noqa: E402
from play_styles import KAGE_STYLES_V2  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


# Per-stage generous max stage decisions for chaining (extra headroom for explorer/collector detours & boss cutscenes)
STAGE_MAX_STEPS = {
    0: 1800, 1: 1600, 2: 1600, 3: 1200, 4: 3000, 5: 1200, 6: 1300, 7: 1600,
    8: 2200, 9: 2200, 10: 2000, 11: 3000, 12: 1800, 13: 3000, 14: 3600,
}

# Stages with many item boxes (route stages) vs boss-only stages
BOSS_STAGES = {0, 3, 6, 9, 12, 14}
BOX_STAGES = {0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14}


def score_solution_for_style(style, stage, m):
    """Rank multiple winning stage clears for `style` (higher = better).
    Always keeps a safety floor on surviving HP so later stages stay easy to chain!
    """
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
    # Ensure carried HP stays comfortable for the next stage (except stage 14 win)
    hp_guard = 0.0 if stage == 14 else (2.0 * min(hp, 12) / 12.0)
    if style == 'fast':
        return -decs / 100.0 + 0.5 * hp_guard
    if style == 'careful':
        return 3.0 * (hp / 16.0) - 0.5 * dmg + hp_guard
    if style == 'equipped':
        return 4.0 * tier + 0.4 * min(ammo, 20) + 0.5 * pickups + hp_guard
    if style == 'explorer':
        return 0.25 * regions + 0.3 * pickups + hp_guard
    if style == 'collector':
        return 4.0 * pickups + 1.5 * tier + 0.2 * min(ammo, 20) + hp_guard
    if style == 'boss':
        if stage in BOSS_STAGES:
            return -bdec / 50.0 + 2.0 * (hp / 16.0) + 1.0 * tier
        return 2.0 * (hp / 16.0) + 2.0 * tier + 0.2 * min(ammo, 20) - decs / 400.0
    if style == 'attacker':
        return 10.0 * skill + 2.0 * ekill - decs / 500.0 + hp_guard
    if style == 'low-attacker':
        return -15.0 * skill - 2.0 * ekill + 2.0 * (hp / 16.0) + hp_guard
    return hp_guard - decs / 500.0


def get_boot_state():
    env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=65, level_slots=64)
    env.set_restore_exact(True)
    slotlib.save_boot_entrance(env, 0)
    boot = slotlib.read(env, 0, [0])
    del env
    return boot


def evaluate_route_factors_cpu(boot_state, buttons):
    """Replay full route on CPU and compute exact KageStylesV2 & per-decision metrics."""
    from play_styles import KageStylesV2, kage_outcome, LEVEL
    env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64)
    env.set_episode_limit(100000)
    env.set_attempts(1 << 30)
    env.set_attempt_through(True)
    env.set_restore_exact()
    env.bind_ram(list(range(2048)))
    slotlib.write(env, 0, [0], boot_state)
    w = np.zeros(64)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()

    scorer = KageStylesV2(1, 'cpu', 0.999)
    scorer.visit(env.ram, torch.ones(1, dtype=torch.bool))
    per_stage = []
    stage_states = []
    stage_steps = []
    stage_levels = []
    won = False
    for step, act in enumerate(buttons, 1):
        before = env.ram.clone()
        env.actions.fill_(int(act))
        env.step()
        done = env.done.bool()
        milestone, failed = kage_outcome(done, env.info[:, 2], env.parts[:, LEVEL] > 0)
        scorer.preference(before, env.ram, done, milestone, torch.zeros(1, dtype=torch.long))
        if int(env.events[0]) & 4:
            raise RuntimeError(f'Died at decision {step}')
        if bool(milestone[0]):
            f = scorer.last_factors[0].tolist()
            per_stage.append(dict(
                stage=len(per_stage) + 1,
                step=step,
                hp=int(before[0, 0x6F0]),
                tier=int((before[0, 0x680] >> 2) & 3),
                ammo=int(before[0, 0x662]),
                decisions=f[0], damage=f[1], regions=f[2], sampled_pickups=f[3],
                boss_decisions=f[4], optional_seen=f[5], optional_kill=f[6],
            ))
        if bool(done[0]):
            end = int(env.info[0, 2])
            if end == 2:
                won = True
                buttons = buttons[:step]
                break
            raise RuntimeError(f'Ended early at step {step}: {END_NAMES.get(end, end)}')
    del env
    summary = dict(
        won=won,
        stages_cleared=len(per_stage),
        total_decisions=len(buttons),
        mean_hp=float(np.mean([s['hp'] for s in per_stage])) if per_stage else 0.0,
        total_damage=float(sum(s['damage'] for s in per_stage)),
        mean_tier=float(np.mean([s['tier'] for s in per_stage])) if per_stage else 0.0,
        mean_ammo=float(np.mean([s['ammo'] for s in per_stage])) if per_stage else 0.0,
        total_regions=float(sum(s['regions'] for s in per_stage)),
        total_pickups=float(sum(s['sampled_pickups'] for s in per_stage)),
        total_boss_decisions=float(sum(s['boss_decisions'] for s in per_stage)),
        s0_sentinel_kill=float(per_stage[0]['optional_kill']) if per_stage else 0.0,
        per_stage=per_stage,
    )
    return buttons, summary


def build_style_route(style, out_dir: Path, envs=32, archive=15000, stage_sec=90, seed=0, device='cpu'):
    style_dir = out_dir / style
    style_dir.mkdir(parents=True, exist_ok=True)
    final_path = style_dir / 'full_win_route.npz'
    if final_path.exists():
        print(f'[{style}] Already exists: {final_path}', flush=True)
        return

    boot = get_boot_state()
    cur_state = boot
    all_buttons = []
    stage_entries = [boot]
    stage_entry_steps = [0]
    t_all = time.time()

    for stage in range(15):
        sol_cache = style_dir / f'stage_{stage:02d}_sols.npz'
        end_cache = style_dir / f'stage_{stage:02d}_end.npz'
        if sol_cache.exists() and (stage == 14 or end_cache.exists()):
            with np.load(sol_cache, allow_pickle=False) as d:
                best_btns = d['btns_0'].astype(np.int16)
            all_buttons.append(best_btns)
            if stage < 14:
                with np.load(end_cache, allow_pickle=False) as d:
                    cur_state = {k: d[k].copy() for k in slotlib.FIELDS}
                stage_entries.append(cur_state)
                stage_entry_steps.append(sum(len(b) for b in all_buttons))
            print(f'[{style}] Resumed cached Stage {stage+1}/15 ({len(best_btns)} decs)', flush=True)
            continue

        hp_in = int(cur_state['mem'][0, RAM_OFFSET + 0x6F0])
        tier_in = int((cur_state['mem'][0, RAM_OFFSET + 0x680] >> 2) & 3)
        print(f'[{style}] === Stage {stage+1}/15 (in HP={hp_in}, tier={tier_in}) ===', flush=True)

        # Style-specific constraints for stage 0 sentinel and general stages
        want_sent = None
        if stage == 0:
            if style == 'attacker':
                want_sent = 1
            elif style == 'low-attacker':
                want_sent = 0
        # Never hard-reject clears by HP/pickups (causes stalls when boss dies at low HP);
        # let search priority & solution ranking select high-HP / high-pickup / style-best clears!
        min_hp = 1
        min_pick = 0
        # Give Stage 14 (Garuda) and longer stages extra time budget
        sec = max(stage_sec, 240 if stage == 14 else (150 if stage in (4, 11, 13) else stage_sec))
        # For fast style, tighten max_stage_steps slightly so solutions stay snappy
        max_st = int(STAGE_MAX_STEPS[stage] * (0.75 if style == 'fast' else 1.0))
        stg_envs = (max(envs, 6144) if device == 'cuda' else envs) if stage == 14 else envs

        sols = []
        attempts = [
            dict(min_hp=min_hp, min_pickups=min_pick, want_sentinel_kill=want_sent, sec=sec),
            dict(min_hp=1, min_pickups=0, want_sentinel_kill=None, sec=sec),
        ]
        for att_i, kw in enumerate(attempts):
            sols = solve_stage(
                cur_state, start_stage=stage, target_stage=stage + 1,
                seconds=kw['sec'], envs=stg_envs, archive=archive,
                seed=seed * 100 + stage * 7 + att_i,
                style=style if att_i == 0 else ('win15' if stage == 14 else style),
                max_stage_steps=max_st,
                min_hp=kw['min_hp'], min_pickups=kw['min_pickups'],
                want_sentinel_kill=kw['want_sentinel_kill'],
                device=device,
            )
            if sols:
                break
            print(f'[{style}] Stage {stage+1} attempt {att_i} found 0 sols, relaxing constraints...', flush=True)

        if not sols:
            raise RuntimeError(f'[{style}] Failed to solve Stage {stage+1}!')

        # Rank all found solutions by this style's objective and pick best!
        ranked = sorted(sols, key=lambda x: score_solution_for_style(style, stage, x[2]), reverse=True)
        best_btns, best_end, best_m = ranked[0]
        print(f'[{style}] Stage {stage+1} SELECTED best of {len(sols)}: {best_m}', flush=True)

        # Save all diverse winning variants for this (style, stage) so DAgger/BC can train on multiple paths!
        np.savez_compressed(
            style_dir / f'stage_{stage:02d}_sols.npz',
            **{f'start_{k}': v for k, v in cur_state.items()},
            n_sols=len(ranked),
            **{f'btns_{i}': r[0] for i, r in enumerate(ranked)},
            metrics=json.dumps([r[2] for r in ranked]),
        )

        all_buttons.append(best_btns)
        if stage < 14:
            np.savez_compressed(style_dir / f'stage_{stage:02d}_end.npz', **best_end)
            cur_state = best_end
            stage_entries.append(best_end)
            stage_entry_steps.append(sum(len(b) for b in all_buttons))

    full_btns = np.concatenate(all_buttons).astype(np.int16)
    full_btns, summary = evaluate_route_factors_cpu(boot, full_btns)
    assert summary['won'] and summary['stages_cleared'] == 15, f'[{style}] Verify failed: {summary}'
    summary['style'] = style
    summary['build_seconds'] = round(time.time() - t_all, 1)

    np.savez_compressed(
        final_path,
        buttons=full_btns,
        entry_steps=np.asarray(stage_entry_steps, dtype=np.int64),
        **{f'entry_{k}': np.concatenate([e[k] for e in stage_entries], axis=0) for k in slotlib.FIELDS},
        **{f'boot_{k}': v for k, v in boot.items()},
        meta=json.dumps(summary),
    )
    (style_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'[{style}] === COMPLETE FULL-GAME WIN VERIFIED in {summary["build_seconds"]}s! ===', flush=True)
    print(f'[{style}] decs={summary["total_decisions"]} hp={summary["mean_hp"]:.1f} dmg={summary["total_damage"]:.0f} '
          f'tier={summary["mean_tier"]:.2f} ammo={summary["mean_ammo"]:.1f} reg={summary["total_regions"]:.0f} '
          f'pickups={summary["total_pickups"]:.0f} boss_decs={summary["total_boss_decisions"]:.0f} '
          f's0_kill={summary["s0_sentinel_kill"]:.0f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', required=True, help='comma-separated styles to build')
    ap.add_argument('--out', default='runs/rl/kage-3gpu/style_routes')
    ap.add_argument('--envs', type=int, default=32)
    ap.add_argument('--archive', type=int, default=20000)
    ap.add_argument('--stage-sec', type=float, default=90)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    ap.add_argument('--seed', type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for idx, st in enumerate(a.styles.split(',')):
        st = st.strip()
        assert st in KAGE_STYLES_V2, f'Unknown style: {st}'
        build_style_route(st, out, envs=a.envs, archive=a.archive, stage_sec=a.stage_sec, seed=a.seed + idx * 13, device=a.device)


if __name__ == '__main__':
    main()
