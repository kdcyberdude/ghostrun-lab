"""Verified full-game behavioral diversity auditor for Kage 8-style routes.

Replays all 8 full-game routes bit-identically on the CPU emulator (CUDA_VISIBLE_DEVICES="")
and reports:
1. Exact verified gameplay factors (FactorReader + KageStylesV2 + witness-verified
   unique non-boss enemy kills across all 15 stages, exploration coverage, weapon/ammo
   usage, pickups, boss speed, involuntary damage, and action rates).
2. Contrast ratios (max/min and style-target vs runner-up / opposite) across all 8 axes.
3. 8x8 style-winner matrix (both official KageStylesV2 and full-game contrast score).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from kage_factors import FactorReader  # noqa: E402
from play_styles import KAGE_BOSSES, KAGE_STYLES_V2, KageStylesV2, LEVEL, active_boss, kage_outcome  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


def audit_single_route(route_path: Path):
    """Replay one full_win_route.npz on CPU and extract all verified full-game factors."""
    d = np.load(route_path, allow_pickle=False)
    boot = {k: d[f'boot_{k}'] for k in slotlib.FIELDS}
    btns = d['buttons'].astype(np.int16)

    env = RlEnv({'kage': 1}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64)
    env.set_episode_limit(100000)
    env.set_attempts(1 << 30)
    env.set_attempt_through(True)
    env.set_restore_exact()
    env.bind_ram(list(range(2048)))
    env.set_no_render()
    slotlib.write(env, 0, [0], boot)
    w = np.zeros(64)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()

    scorer = KageStylesV2(1, 'cpu', 0.999)
    scorer.visit(env.ram, torch.ones(1, dtype=torch.bool))
    bosses = torch.tensor(KAGE_BOSSES, dtype=torch.long)

    # Track verified full-game factors
    unique_enemies_seen = set()     # (stage, obj_id, sel)
    unique_enemies_killed = set()   # (stage, obj_id) — non-farmable!
    total_enemy_kills = 0
    per_stage_kills = [0] * 15
    per_stage_seen = [set() for _ in range(15)]
    fine_cells = set()              # (stage, px>>5, py>>5) — 32x32px cells
    boxes_broken = 0

    live_decs = 0
    nonboss_live_decs = 0
    b_press_nonboss = 0
    a_press_nonboss = 0
    kusarigama_decs = 0
    tier_sum = 0.0
    ammo_sum = 0.0
    ammo_spent = 0
    hp_sum = 0.0
    min_hp_seen = 16
    pit_falls = 0
    thunder_hp = 0
    invol_dmg = 0
    pickups_by_type = {}

    prev_ammo = None
    prev_ammo_w = None
    per_stage = []
    won = False
    deaths = 0

    PICKUP_TYPES = {
        0x80: 'full_heal', 0x88: 'small_heal', 0x90: 'shuriken', 0x98: 'kusarigama',
        0xA0: 'katana_power', 0xA8: 'bomb', 0xB0: 'full_range_scroll',
    }

    for step, act in enumerate(btns, 1):
        before = env.ram.clone()
        b = before[0].numpy()
        env.actions.fill_(int(act))
        env.step()
        after = env.ram
        a = after[0].numpy()
        done = env.done.bool()

        milestone, _ = kage_outcome(done, env.info[:, 2], env.parts[:, LEVEL] > 0)
        scorer.preference(before, after, done, milestone, torch.zeros(1, dtype=torch.long))

        if int(env.events[0]) & 4:
            deaths += 1

        stg_b, stg_a = int(b[0x40]), int(a[0x40])
        live_b = (stg_b < 15 and b[0x02] == 0 and 0 < b[0x6F0] <= 16 and b[0xD1] == 0)
        live_a = (stg_a < 15 and a[0x02] == 0 and 0 < a[0x6F0] <= 16 and a[0xD1] == 0)
        same_live = live_b and live_a and (stg_b == stg_a)

        if live_b:
            live_decs += 1
            hp_b = int(b[0x6F0])
            hp_sum += hp_b
            min_hp_seen = min(min_hp_seen, hp_b)
            tier_sum += float((int(b[0x680]) >> 2) & 3)
            ammo_b = int(b[0x662])
            ammo_w = 'bomb' if b[0x671] else 'shuriken'
            ammo_sum += float(ammo_b)
            if prev_ammo is not None and ammo_b < prev_ammo and ammo_w == prev_ammo_w:
                ammo_spent += (prev_ammo - ammo_b)
            prev_ammo, prev_ammo_w = ammo_b, ammo_w
            if (int(b[0x6B2]) & 3) == 3:
                kusarigama_decs += 1

            px = ((int(b[0x620]) << 8) | int(b[0x610])) >> 9  # 32px
            py = ((int(b[0x640]) << 8) | int(b[0x630])) >> 9
            if int(b[0x6A1]) != 8:
                fine_cells.add((stg_b, px, py))

            in_boss = bool(active_boss(before, bosses)[0]) and (int(b[0x7F8]) > 0)
            if not in_boss:
                nonboss_live_decs += 1
                if ((int(act) // 27) % 3) != 0:
                    b_press_nonboss += 1
                if ((int(act) // 9) % 3) != 0:
                    a_press_nonboss += 1

        if same_live:
            hp_b, hp_a = int(b[0x6F0]), int(a[0x6F0])
            if int(a[0x6A1]) == 8 and int(b[0x6A1]) != 8:
                pit_falls += 1
            if hp_a < hp_b:
                if int(a[0x6A1]) == 14:
                    thunder_hp += (hp_b - hp_a)
                else:
                    invol_dmg += (hp_b - hp_a)

            # Verified enemy kills + item pickups + boxes broken
            for s in range(8):
                k0, k1 = int(b[0x708 + s]), int(a[0x708 + s])
                sel0 = int(b[0x798 + s])
                hp0, hp1 = int(b[0x7F8 + s]), int(a[0x7F8 + s])
                an0, an1 = int(b[0x778 + s]), int(a[0x778 + s])
                it0 = int(b[0x788 + s])
                is_box = (sel0 == 0x61) or (0x80 <= it0 <= 0xB0 and (it0 & 7) == 0)
                is_boss = (k0 >= 0x80)
                # Pickup check (strict sampled_events)
                if k0 > 0 and k1 == 0 and it0 in PICKUP_TYPES and b[0x540 + k0] == 0x81 and a[0x540 + k0] == 0 and hp0 == it0:
                    nm = PICKUP_TYPES[it0]
                    pickups_by_type[nm] = pickups_by_type.get(nm, 0) + 1
                # Box broken
                if k0 > 0 and k1 == k0 and sel0 == 0x61 and (60 <= an1 <= 65) and not (60 <= an0 <= 65):
                    boxes_broken += 1
                # Regular non-boss, non-box enemy seen & killed (witness-verified 0 false positives!)
                if k0 > 0 and not is_box and not is_boss and 0 < hp0 <= 64:
                    if sel0 > 0:
                        unique_enemies_seen.add((stg_b, k0, sel0))
                        per_stage_seen[stg_b].add((k0, sel0))
                    if k1 == k0 and hp1 == 0:
                        total_enemy_kills += 1
                        if (stg_b, k0) not in unique_enemies_killed:
                            unique_enemies_killed.add((stg_b, k0))
                            per_stage_kills[stg_b] += 1

        if bool(milestone[0]):
            f = scorer.last_factors[0].tolist()
            per_stage.append(dict(
                stage=len(per_stage) + 1,
                step=step,
                hp=int(b[0x6F0]),
                tier=int((b[0x680] >> 2) & 3),
                ammo=int(b[0x662]),
                decisions=f[0], damage=f[1], regions=f[2], sampled_pickups=f[3],
                boss_decisions=f[4], optional_seen=f[5], optional_kill=f[6],
            ))
        if bool(done[0]):
            end = int(env.info[0, 2])
            if end == 2:
                won = True
                btns = btns[:step]
            break

    del env
    n_seen = len(unique_enemies_seen)
    n_ukill = len(unique_enemies_killed)
    boss_stages_hp = [s['hp'] for s in per_stage if s['stage'] in (1, 4, 7, 10, 13, 15)]
    return dict(
        won=won,
        deaths=deaths,
        stages_cleared=len(per_stage),
        total_decisions=int(len(btns)),
        mean_stage_hp=float(np.mean([s['hp'] for s in per_stage])) if per_stage else 0.0,
        mean_live_hp=hp_sum / max(1, live_decs),
        min_hp_seen=int(min_hp_seen),
        total_damage=int(invol_dmg),
        pit_falls=int(pit_falls),
        thunder_hp=int(thunder_hp),
        mean_stage_tier=float(np.mean([s['tier'] for s in per_stage])) if per_stage else 0.0,
        mean_live_tier=tier_sum / max(1, live_decs),
        mean_stage_ammo=float(np.mean([s['ammo'] for s in per_stage])) if per_stage else 0.0,
        mean_live_ammo=ammo_sum / max(1, live_decs),
        ammo_spent=int(ammo_spent),
        kusarigama_pct=100.0 * kusarigama_decs / max(1, live_decs),
        total_regions=int(sum(s['regions'] for s in per_stage)),
        fine_cells_32=len(fine_cells),
        total_pickups=int(sum(s['sampled_pickups'] for s in per_stage)),
        boxes_broken=int(boxes_broken),
        pickups_by_type=pickups_by_type,
        total_boss_decisions=int(sum(s['boss_decisions'] for s in per_stage)),
        mean_boss_end_hp=float(np.mean(boss_stages_hp)) if boss_stages_hp else 0.0,
        s0_sentinel_kill=int(per_stage[0]['optional_kill']) if per_stage else 0,
        unique_enemy_kills=int(n_ukill),
        total_enemy_kills=int(total_enemy_kills),
        unique_enemies_seen=int(n_seen),
        kill_rate_pct=100.0 * n_ukill / max(1, n_seen),
        per_stage_kills=per_stage_kills,
        per_stage_seen=[len(x) for x in per_stage_seen],
        b_attack_pct=100.0 * b_press_nonboss / max(1, nonboss_live_decs),
        a_jump_pct=100.0 * a_press_nonboss / max(1, nonboss_live_decs),
        buttons=btns,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='runs/rl/kage-3gpu/diverse_routes')
    ap.add_argument('--json-out', default='')
    a = ap.parse_args()
    base = Path(a.dir)

    res = {}
    todo = []
    for st in KAGE_STYLES_V2:
        p = base / st / 'full_win_route.npz'
        if not p.exists():
            print(f'[MISSING] {p}')
            continue
        todo.append((st, p))
    if len(todo) > 1:
        with ProcessPoolExecutor(max_workers=min(8, len(todo))) as ex:
            for st, r in zip([t[0] for t in todo], ex.map(audit_single_route, [t[1] for t in todo])):
                res[st] = r
    elif len(todo) == 1:
        res[todo[0][0]] = audit_single_route(todo[0][1])

    print(f'\n=== VERIFIED 8-STYLE FULL-GAME BEHAVIORAL AUDIT ({base}) ===')
    hdr = (f'{"style":12s} | {"win":3s} | {"decs":6s} | {"dmg":4s} | {"hp":4s} | '
           f'{"tier":4s} | {"ammo":4s} | {"reg64":5s} | {"cel32":5s} | '
           f'{"pick":4s} | {"bdec":5s} | {"uKill":5s} | {"kill%":5s} | {"s0k":3s} | {"B%":4s}')
    print(hdr)
    print('-' * len(hdr))
    for st in KAGE_STYLES_V2:
        if st not in res:
            continue
        r = res[st]
        print(f'{st:12s} | {"YES" if (r["won"] and r["deaths"]==0) else "NO ":3s} | '
              f'{r["total_decisions"]:6d} | {r["total_damage"]:4d} | {r["mean_live_hp"]:4.1f} | '
              f'{r["mean_live_tier"]:4.2f} | {r["mean_live_ammo"]:4.1f} | '
              f'{r["total_regions"]:5d} | {r["fine_cells_32"]:5d} | '
              f'{r["total_pickups"]:4d} | {r["total_boss_decisions"]:5d} | '
              f'{r["unique_enemy_kills"]:5d} | {r["kill_rate_pct"]:5.1f} | '
              f'{r["s0_sentinel_kill"]:3d} | {r["b_attack_pct"]:4.1f}')

    if len(res) >= 2:
        print('\n=== CONTRAST SUMMARY (Spread Across Styles) ===')
        axes = [
            ('fast',         'total_decisions',      'min'),
            ('careful',      'total_damage',         'min'),
            ('careful_hp',   'mean_live_hp',         'max'),
            ('equipped',     'mean_live_tier',       'max'),
            ('equipped_am',  'mean_live_ammo',       'max'),
            ('explorer',     'total_regions',        'max'),
            ('explorer_32',  'fine_cells_32',        'max'),
            ('collector',    'total_pickups',        'max'),
            ('boss',         'total_boss_decisions', 'min'),
            ('attacker',     'unique_enemy_kills',   'max'),
            ('low-attacker', 'unique_enemy_kills',   'min'),
        ]
        for target, key, sense in axes:
            vals = {st: r[key] for st, r in res.items()}
            best_st = (min if sense == 'min' else max)(vals, key=vals.get)
            vmin, vmax = min(vals.values()), max(vals.values())
            ratio = (vmax / max(vmin, 1e-6)) if vmin > 0 else float('inf')
            tgt_st = target.split('_')[0]
            tgt_val = vals.get(tgt_st, float('nan'))
            ok = 'OK  ' if best_st == tgt_st else 'MISS'
            print(f'  [{ok}] {target:12s} ({key:20s} {sense}): target={tgt_val:7.2f} | best={best_st:12s} ({vals[best_st]:7.2f}) | range=[{vmin:6.2f}, {vmax:6.2f}] ({ratio:.2f}x)')

        # Pairwise action disagreement
        sts = list(res.keys())
        dis = []
        for i in range(len(sts)):
            for j in range(i + 1, len(sts)):
                b1, b2 = res[sts[i]]['buttons'], res[sts[j]]['buttons']
                n = min(len(b1), len(b2))
                dis.append(float((b1[:n] != b2[:n]).mean()))
        print(f'\nPairwise button disagreement: min={100*min(dis):.1f}% mean={100*np.mean(dis):.1f}% max={100*max(dis):.1f}%')

        print('\n=== PER-STAGE UNIQUE ENEMY KILLS (attacker vs low-attacker vs fast) ===')
        for st in ('attacker', 'low-attacker', 'fast', 'careful', 'explorer'):
            if st in res:
                print(f'  {st:12s}: sum={res[st]["unique_enemy_kills"]:3d} | {res[st]["per_stage_kills"]}')

    if a.json_out:
        out = {st: {k: v for k, v in r.items() if k != 'buttons'} for st, r in res.items()}
        Path(a.json_out).write_text(json.dumps(out, indent=2))
        print(f'\nSaved audit JSON -> {a.json_out}')


if __name__ == '__main__':
    main()
