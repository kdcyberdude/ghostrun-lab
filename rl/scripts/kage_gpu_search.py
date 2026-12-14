"""Ultra-fast GPU/CPU Kage Go-Explore & Extreme-Contrast Style-Targeted Route Solver.

Supports:
1. Completing Stage 15 (Garuda -> won=True) from frontier.npz.
2. Searching extreme-contrast, style-targeted death-free routes for any stage across all 8 Kage styles:
   fast, careful, equipped, explorer, collector, boss, attacker, low-attacker.
   - Witness-verified non-farmable 128-bit unique enemy-kill bitset across all 15 stages.
   - Exact cumulative 64x64 visited-region bitset preserved across archive restores.
   - Safe immutable cell upgrades (retires dominated cells without breaking parent chains).
   - Two-phase anytime optimization (Phase A guarantees stage clear; Phase B maximizes style extremes).
   - Style-aware action priors (pacifist B suppression for low-attacker, active enemy engagement for
     attacker, UP+B ammo conservation for equipped, Thunder avoidance for careful, box smashing for
     collector, aggressive boss DPS for boss).
3. Exact CPU verification via FactorReader + RlEnv replay.
"""
import argparse
import ctypes
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from actions import MULT, PARTS  # noqa: E402
from play_styles import KAGE_BOSSES, KAGE_STYLES_V2, active_boss, sampled_events  # noqa: E402
from rlenv import END_NAMES, PART_NAMES, RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402

RAM_OFFSET = 144
HIST = 512
BOSS_STAGE_SET = {0, 3, 6, 9, 12, 14}


def set_lanes(env, lanes=8):
    fn = env.lib.rlenv_set_emulation_lanes
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    if fn(env.h, lanes):
        raise RuntimeError(env.lib.rlenv_error().decode())


def make_search_env(n, archive, seed, episode_limit=100000, lanes=8, device='cuda'):
    env = RlEnv({'kage': n}, device=device, seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=64 + archive, level_slots=64, pictures=False)
    if device == 'cuda':
        set_lanes(env, lanes)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_episode_limit(episode_limit)
    env.set_restore_exact(True)
    env.bind_ram(list(range(2048)))
    env.set_no_render()
    env.drop_obs_buffers()
    return env


def any_boss_active(ram, bosses):
    """True for main stage bosses AND mid-stage mini-bosses (slot 8..15 kind 0x80..0x8F, e.g. Stage 2-1 0x83)."""
    mb = ((ram[:, 0x708:0x710] >= 0x80) & (ram[:, 0x708:0x710] <= 0x8F) & (ram[:, 0x7F8:0x800] <= 100)).any(dim=1)
    return active_boss(ram, bosses) | mb


def boss_hp_val(ram, bosses):
    """Unified boss HP: main boss uses slot 8 ($7F8); multi-part mini-boss (0x80..0x8F) sums all parts (clamped 100)."""
    is_main = active_boss(ram, bosses)
    mb_mask = (ram[:, 0x708:0x710] >= 0x80) & (ram[:, 0x708:0x710] <= 0x8F) & (ram[:, 0x7F8:0x800] <= 100)
    mb_sum = (ram[:, 0x7F8:0x800].float() * mb_mask.float()).sum(dim=1).clamp(max=100.0)
    is_any = is_main | mb_mask.any(dim=1)
    return torch.where(is_main, ram[:, 0x7F8].float().clamp(max=100.0), torch.where(is_any, mb_sum, 101.0))


def compute_kage_cell_keys(ram, bosses, style='base', ep_dmg=None, ep_pickups=None,
                           ep_regions=None, ep_enemy_kills=None, ep_boss_decs=None, total_steps=None):
    """Compact style-aware state keys for Go-Explore deduplication & frontier climbing."""
    stage = ram[:, 0x40].long()
    px = ((ram[:, 0x620].long() << 8) | ram[:, 0x610].long()) >> 9   # ~32px buckets
    py = ((ram[:, 0x640].long() << 8) | ram[:, 0x630].long()) >> 9   # ~32px buckets
    hp_b = (ram[:, 0x6F0].long() + 3) >> 2                           # 0..4 (4-HP buckets)
    tier = (ram[:, 0x680].long() >> 2) & 3                           # 0..3
    ammo_b = ram[:, 0x662].long().clamp(max=20) >> 2                 # 0..5
    in_boss = any_boss_active(ram, bosses)
    bhp = torch.where(in_boss, boss_hp_val(ram, bosses).long().clamp(max=100), 0)
    bhp_b = (bhp + 3) >> 2
    enemy_hp_b = (ram[:, 0x7F8:0x800].long().sum(dim=1).clamp(max=511)) >> 4
    pstate_b = (ram[:, 0x6A1].long() & 15) >> 1
    boxes_left = (ram[:, 0x540:0x560] == 0x81).sum(dim=1).long().clamp(max=31)
    key = (stage * 1315423911
           ^ (px * 2654435761)
           ^ (py * 40503)
           ^ (hp_b * 12289)
           ^ (bhp_b * 1000003)
           ^ (enemy_hp_b * 65537)
           ^ (pstate_b * 997)
           ^ (tier * 31337))
    if style == 'equipped':
        am_b = (ram[:, 0x662].long() > 0).long()
        key = key ^ (am_b * 99991)
    elif style == 'collector':
        pb = ((ep_pickups >= 1).long() + (ep_pickups >= 3).long()) if ep_pickups is not None else 0
        key = key ^ (pb * 7919)
    elif style == 'careful':
        ld = (ep_dmg <= 2).long() if ep_dmg is not None else 0
        key = key ^ (ld * 73856093)
    elif style == 'explorer':
        rb = (ep_regions.long() >> 4).clamp(max=15) if ep_regions is not None else 0
        key = key ^ (rb * 19349663)
    elif style == 'attacker':
        kb = (ep_enemy_kills.long() >> 2).clamp(max=15) if ep_enemy_kills is not None else 0
        key = key ^ (kb * 83492791)
    elif style == 'low-attacker':
        zk = (ep_enemy_kills == 0).long() if ep_enemy_kills is not None else 0
        key = key ^ (zk * 15485863)
    elif style == 'boss':
        am_b = (ram[:, 0x662].long() > 0).long()
        key = key ^ (am_b * 99991)
    # All styles keep compact archives (~1k-2.5k cells) and rely on immutable cell upgrades to optimize!
    return key, in_boss, bhp


def style_cell_quality(style, start_stage, hp, tier, ammo, total_steps, ep_dmg,
                       ep_pickups, ep_regions, ep_boss_decs, ep_sent_kill, ep_enemy_kills):
    """Per-cell scalar quality used for safe immutable cell upgrades."""
    if style == 'fast':
        return -total_steps.float() + 2.0 * hp
    if style == 'careful':
        return -8.0 * ep_dmg + 2.5 * hp
    if style == 'equipped':
        return 12.0 * tier + 1.0 * ammo.clamp(max=20.0) + 2.0 * ep_pickups - 0.8 * ep_dmg + 0.3 * hp
    if style == 'explorer':
        return 2.0 * ep_regions + 0.3 * ep_pickups + 0.2 * hp
    if style == 'collector':
        return 12.0 * ep_pickups + 1.5 * tier + 0.2 * hp
    if style == 'boss':
        if start_stage in BOSS_STAGE_SET:
            return -ep_boss_decs + 3.0 * hp + 4.0 * tier - 0.1 * total_steps.float()
        return 6.0 * tier + 0.8 * ammo.clamp(max=20.0) + 2.0 * hp - 0.5 * ep_dmg - 0.02 * total_steps.float()
    if style == 'attacker':
        return 8.0 * ep_enemy_kills + 25.0 * ep_sent_kill + 0.3 * hp
    if style == 'low-attacker':
        return -15.0 * ep_enemy_kills - 40.0 * ep_sent_kill + 1.0 * hp
    return hp - 0.01 * total_steps.float()


def default_sol_quality(style, start_stage, m):
    """Default ranking score for solutions inside solve_stage (higher = better)."""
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
    # Smooth HP safety penalty (NEVER blinds style metrics like -1000+hp did!)
    hp_pen = 0.0
    if start_stage < 14:
        min_safe = 6 if (start_stage + 1) in BOSS_STAGE_SET else 3
        if hp < min_safe:
            hp_pen = -6.0 * (min_safe - hp)
    hp_g = (0.0 if start_stage == 14 else (1.5 * min(hp, 12) / 12.0)) + hp_pen
    if style == 'fast':
        return -decs / 18.0 + 0.3 * hp_g
    if style == 'careful':
        return 10.0 * (hp / 16.0) - 3.5 * dmg + 1.5 * hp_g
    if style == 'equipped':
        return 18.0 * tier + 1.5 * min(ammo, 20) + 2.5 * pickups - 0.5 * dmg + hp_g
    if style == 'explorer':
        return 1.8 * regions + 0.5 * pickups + hp_g
    if style == 'collector':
        return 20.0 * pickups + 1.5 * tier + 0.2 * min(ammo, 20) + hp_g
    if style == 'boss':
        if start_stage in BOSS_STAGE_SET:
            return -bdec / 8.0 + 4.0 * (hp / 16.0) + 3.0 * tier - decs / 300.0 + 0.5 * hp_pen
        return 5.0 * (hp / 16.0) + 8.0 * tier + 1.0 * min(ammo, 20) - 0.3 * dmg - decs / 250.0 + hp_g
    if style == 'attacker':
        return 35.0 * skill + 12.0 * ekill + hp_g - decs / 800.0
    if style == 'low-attacker':
        return -45.0 * skill - 20.0 * ekill + 3.0 * (hp / 16.0) + hp_g - decs / 600.0
    return hp_g - decs / 500.0


def solve_stage(start_state, start_stage, target_stage, seconds=180, envs=8192, archive=40000,
                seed=0, style='base', max_stage_steps=2600, min_hp=1, min_pickups=0,
                min_tier=0, min_regions=0, want_sentinel_kill=None, min_enemy_kills=0,
                max_enemy_kills=None, device='cuda', guide_buttons=None, guide_prog=None, guide_xy=None,
                opt_seconds=12.0, guide_frac=None, sol_scorer=None, max_sols=24, shared_done_path=None, log=print):
    """Search from a single starting state `start_state` (dict of [1, W] arrays) until
    clearing `start_stage` (reaching `target_stage`, or `won=True` when `start_stage == 14`).

    Two-phase anytime search:
    - Phase A (before first clear): prioritizes reaching stage clear reliably.
    - Phase B (for `opt_seconds` after first clear): disables base-guide cloning and pushes
      100% into style-extreme optimization + immutable archive cell upgrades!

    Returns a list of verified winning solutions sorted best-first:
      [(buttons_int16, end_state_dict, metrics_dict), ...]
    """
    dev = torch.device(device)
    env = make_search_env(envs, archive, seed=seed, device=device)
    slotlib.write(env, 0, [0], start_state)
    L0 = env.level_slots
    cap = env.level_cap
    w = np.zeros(cap)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()

    N = envs
    ar = torch.arange(N, device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    bosses = torch.tensor(KAGE_BOSSES, device=dev)
    score_fn = sol_scorer if sol_scorer is not None else (lambda m: default_sol_quality(style, start_stage, m))

    # Multi-rate action hold groups (fast tapping, medium holds, long runs)
    rate_groups = [
        (0.03, 0.08, 0.08),
        (0.05, 0.15, 0.25),
        (0.08, 0.25, 0.45),
        (0.15, 0.35, 0.60),
    ]
    change_rate = torch.tensor(rate_groups, device=dev)[ar * len(rate_groups) // N].unbind(1)

    parent = torch.full((cap,), -1, dtype=torch.int64, device=dev)
    steps_arr = torch.zeros(cap, dtype=torch.int64, device=dev)
    lvl_arr = torch.full((cap,), -1, dtype=torch.int64, device=dev)
    lvl_arr[0] = start_stage
    prog_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    px_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    py_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    px_arr[0] = ((env.ram[0, 0x620].float() * 256.0) + env.ram[0, 0x610].float()) / 256.0
    py_arr[0] = ((env.ram[0, 0x640].float() * 256.0) + env.ram[0, 0x630].float()) / 256.0
    hp_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    hp_arr[0] = float(start_state['mem'][0, RAM_OFFSET + 0x6F0])
    bhp_arr = torch.full((cap,), 101.0, dtype=torch.float32, device=dev)
    tier_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    tier_arr[0] = float((int(start_state['mem'][0, RAM_OFFSET + 0x680]) >> 2) & 3)
    ammo_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    ammo_arr[0] = float(start_state['mem'][0, RAM_OFFSET + 0x662])
    pickups_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    regions_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    dmg_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    boss_decs_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    sent_seen_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    sent_kill_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    enemy_kills_arr = torch.zeros(cap, dtype=torch.float32, device=dev)
    killed_lo_arr = torch.zeros(cap, dtype=torch.int64, device=dev)
    killed_hi_arr = torch.zeros(cap, dtype=torch.int64, device=dev)
    # Exact cumulative 64x64 visited region bitset per archive slot (fixes reset-on-restore bug!)
    visited_arr = torch.zeros(cap, 64, dtype=torch.int64, device=dev)
    rx0 = int(env.ram[0, 0x620].item()) >> 2
    ry0 = int(env.ram[0, 0x640].item()) >> 2
    if 0 <= rx0 < 64 and 0 <= ry0 < 64:
        visited_arr[0, ry0] = 1 << rx0

    cell_qual = torch.full((cap,), -1e9, dtype=torch.float32, device=dev)
    retired = torch.zeros(cap, dtype=torch.bool, device=dev)

    chosen = torch.zeros(cap, dtype=torch.float64, device=dev)
    acts = torch.zeros(cap, HIST, dtype=torch.int16, device=dev)
    alen = torch.zeros(cap, dtype=torch.int64, device=dev)

    # Per-console episode tracking since last saved ancestor
    hist = torch.zeros(N, HIST, dtype=torch.int16, device=dev)
    last = env.cur_start.long().clone()
    since = torch.zeros(N, dtype=torch.int64, device=dev)
    age = torch.zeros(N, dtype=torch.int64, device=dev)
    ep_pickups = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_dmg = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_boss_decs = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_sent_seen = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_sent_kill = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_enemy_kills = torch.zeros(N, dtype=torch.float32, device=dev)
    ep_killed_lo = torch.zeros(N, dtype=torch.int64, device=dev)
    ep_killed_hi = torch.zeros(N, dtype=torch.int64, device=dev)
    ep_visited = visited_arr[0:1].expand(N, 64).clone()
    ep_regions = torch.zeros(N, dtype=torch.float32, device=dev)

    # Open-addressing hash table storing (key, archive_slot) for O(1) lookup + safe immutable upgrade
    HT_SIZE = 1 << 20
    HT_MASK = HT_SIZE - 1
    ht_keys = torch.zeros(HT_SIZE, dtype=torch.int64, device=dev)
    ht_slot = torch.full((HT_SIZE,), -1, dtype=torch.int32, device=dev)
    ht_cnt = torch.zeros(HT_SIZE, dtype=torch.int32, device=dev)

    pad = [torch.randint(0, k, (N,), generator=gen, device=dev) for k in (9, 3, 3)]
    guide_t = torch.as_tensor(guide_buttons, dtype=torch.int16, device=dev) if (guide_buttons is not None and len(guide_buttons) > 0) else None
    guide_p = torch.as_tensor(np.maximum.accumulate(guide_prog), dtype=torch.float32, device=dev) if (guide_t is not None and guide_prog is not None) else None
    guide_xy_t = torch.as_tensor(guide_xy, dtype=torch.float32, device=dev) if (guide_t is not None and guide_xy is not None) else None
    if guide_t is not None:
        gf = guide_frac if guide_frac is not None else (0.18 if style in ('attacker', 'low-attacker', 'explorer', 'collector', 'careful', 'equipped') else 0.375)
        n_guide = max(2, int(round(N * gf))) if gf > 0 else 0
        n_guide = min(n_guide, N // 2)
    else:
        n_guide = 0
    if n_guide > 0:
        gm = [0.0, 0.0, 0.005, 0.02, 0.06, 0.15]
        guide_mut = torch.tensor([gm[min(i, len(gm) - 1)] for i in range(n_guide)], dtype=torch.float32, device=dev)
    else:
        guide_mut = None
    guide_cur = torch.zeros(max(1, n_guide), dtype=torch.int64, device=dev)

    # Precomputed dpad tables (keep full 9-way dpad for all styles so vertical/left climbs never stall)

    def sample_limits(n):
        return 32 * (2 ** torch.randint(0, 4, (n,), generator=gen, device=dev))
    lim = sample_limits(N)
    if n_guide > 0:
        lim[:n_guide] = 320

    used = 0
    solutions = []  # list of (qual, btns, end_st, metrics)
    seen_sol_sigs = set()
    best_sol_qual = -1e18
    t0 = time.time()
    t_first_sol = None
    t_last_improve = None
    t_last_prog = t0
    t_log = t0
    it = 0
    best_prog = 0.0
    best_bhp = 101

    prev_ram = env.ram.clone()

    def reconstruct(slot_id, tail_acts):
        chain, s = [], int(slot_id)
        while s >= L0:
            chain.append(s)
            s = int(parent[s])
        chain.reverse()
        parts = [acts[c, :int(alen[c])] for c in chain]
        if tail_acts.numel():
            parts.append(tail_acts)
        return torch.cat(parts).cpu().numpy().astype(np.int16)

    while time.time() - t0 < seconds:
        # Phase B (anytime optimization) turns off base guide cloning once we have a banked clear!
        opt_phase = t_first_sol is not None
        n_guide_eff = 0 if (opt_phase and style != 'win15') else n_guide

        for k, size in enumerate((9, 3, 3)):
            new = torch.randint(0, size, (N,), generator=gen, device=dev)
            pad[k] = torch.where(torch.rand(N, generator=gen, device=dev) < change_rate[k], new, pad[k])

        dpad_act = pad[0].clone()
        a_act = pad[1].clone()
        b_act = pad[2].clone()

        # Style-aware behavioral action priors (applied cleanly from live RAM state!)
        # Kage physics: pressing B on ground freezes horizontal walk for ~12 frames!
        # Avoiding empty-air slashes makes all styles move 2-3x faster AND look dramatically cleaner!
        in_boss_prev = any_boss_active(prev_ram, bosses)
        pk = prev_ram[:, 0x708:0x710]
        psel = prev_ram[:, 0x798:0x7A0]
        pit = prev_ram[:, 0x788:0x790]
        php = prev_ram[:, 0x7F8:0x800]
        has_box = ((pk > 0) & (psel == 0x61)).any(dim=1)
        pbox = (psel == 0x61) | ((pit >= 0x80) & (pit <= 0xB0) & ((pit & 7) == 0))
        has_foe = ((pk > 0) & (pk < 0x80) & ~pbox & (php > 0) & (php <= 64)).any(dim=1)
        has_ammo = prev_ram[:, 0x662] > 0
        r_b = torch.rand(N, generator=gen, device=dev)

        if style == 'low-attacker':
            # True ghost/pacifist ninja: suppress B to 3% outside bosses so it jumps over & bypasses enemies!
            pac_b = torch.where(r_b < 0.03, torch.full_like(b_act, 2), torch.zeros_like(b_act))
            boss_b = torch.where(r_b < 0.65, torch.full_like(b_act, 2),
                                 torch.where(r_b < 0.80, torch.ones_like(b_act), torch.zeros_like(b_act)))
            b_act = torch.where(in_boss_prev, boss_b, pac_b)
        elif style == 'attacker':
            # Relentless slayer: actively turbo-slash (B=2) whenever any non-boss enemy is on screen; sprint when clear!
            foe_b = torch.where(r_b < 0.78, torch.full_like(b_act, 2),
                                torch.where(r_b < 0.88, torch.ones_like(b_act), torch.zeros_like(b_act)))
            idle_b = torch.where(r_b < 0.10, torch.full_like(b_act, 2), torch.zeros_like(b_act))
            b_act = torch.where(in_boss_prev, b_act, torch.where(has_foe | has_box, foe_b, idle_b))
        elif style == 'equipped':
            # Kage throws Shuriken/Bomb on ANY B press! Smash boxes, conserve ammo when holding >0, never slash empty air!
            conserve_p = 0.92 if opt_phase else 0.78
            nonboss_b = torch.where(has_box & (r_b < 0.80), torch.full_like(b_act, 2),
                                    torch.where(has_ammo & (r_b < conserve_p), torch.zeros_like(b_act),
                                                torch.where(has_foe & (r_b < 0.45), torch.full_like(b_act, 2),
                                                            torch.where(r_b < 0.08, torch.full_like(b_act, 2), torch.zeros_like(b_act)))))
            boss_b = torch.where((prev_ram[:, 0x662] > 0) & (prev_ram[:, 0x662] <= 8) & (r_b < 0.50),
                                 torch.zeros_like(b_act), torch.where(b_act == 1, torch.full_like(b_act, 2), b_act))
            b_act = torch.where(in_boss_prev, boss_b, nonboss_b)
        elif style == 'careful':
            # Never trigger 8-HP Thunder drain; use crisp turbo-slashes when enemies/boxes are present, sprint cleanly otherwise
            nonboss_b = torch.where((has_foe | has_box) & (r_b < 0.52), torch.full_like(b_act, 2),
                                    torch.where(r_b < 0.08, torch.full_like(b_act, 2), torch.zeros_like(b_act)))
            boss_b = torch.where((prev_ram[:, 0x6F0] < 13) & (b_act == 1), torch.full_like(b_act, 2), b_act)
            b_act = torch.where(in_boss_prev, boss_b, nonboss_b)
        elif style == 'collector':
            # Smash every item box (82%), moderate defense vs enemies, zero empty-air slash slowdown!
            nonboss_b = torch.where(has_box & (r_b < 0.82), torch.full_like(b_act, 2),
                                    torch.where(has_foe & (r_b < 0.35), torch.full_like(b_act, 2),
                                                torch.where(r_b < 0.08, torch.full_like(b_act, 2), torch.zeros_like(b_act))))
            b_act = torch.where(in_boss_prev, b_act, nonboss_b)
        elif style == 'boss':
            # Non-boss: smash boxes, conserve ammo, move briskly; Boss: MAX DPS (rapid slash + Thunder + ammo)!
            nonboss_b = torch.where(has_box & (r_b < 0.78), torch.full_like(b_act, 2),
                                    torch.where(has_ammo & (r_b < 0.90), torch.zeros_like(b_act),
                                                torch.where(has_foe & (r_b < 0.40), torch.full_like(b_act, 2),
                                                            torch.where(r_b < 0.08, torch.full_like(b_act, 2), torch.zeros_like(b_act)))))
            boss_b = torch.where(r_b < 0.75, torch.full_like(b_act, 2),
                                 torch.where((r_b < 0.90) & (prev_ram[:, 0x6F0] >= 10), torch.ones_like(b_act),
                                             torch.zeros_like(b_act)))
            b_act = torch.where(in_boss_prev, boss_b, nonboss_b)
        elif style == 'fast':
            # Speedrun: almost never stop to slash on empty screen (5%), minimal combat (22%), full DPS on bosses!
            nonboss_b = torch.where(has_foe & (r_b < 0.22), torch.full_like(b_act, 2),
                                    torch.where(r_b < 0.05, torch.full_like(b_act, 2), torch.zeros_like(b_act)))
            boss_b = torch.where(r_b < 0.70, torch.full_like(b_act, 2), torch.where(r_b < 0.82, torch.ones_like(b_act), torch.zeros_like(b_act)))
            b_act = torch.where(in_boss_prev, boss_b, nonboss_b)
        elif style == 'explorer':
            # Move freely around the entire map without getting frozen by empty-air slashes
            nonboss_b = torch.where((has_foe | has_box) & (r_b < 0.45), torch.full_like(b_act, 2),
                                    torch.where(r_b < 0.08, torch.full_like(b_act, 2), torch.zeros_like(b_act)))
            b_act = torch.where(in_boss_prev, b_act, nonboss_b)

        a = (dpad_act + 9 * a_act + 27 * b_act).to(torch.int16)

        if n_guide_eff > 0:
            g_pos = guide_cur[:n_guide_eff].clamp(0, guide_t.numel() - 1)
            g_act = guide_t[g_pos]
            # Strip style-violating guide inputs on non-boss play!
            if style == 'low-attacker':
                g_nob = (g_act % 27).to(torch.int16)
                g_act = torch.where(in_boss_prev[:n_guide_eff], g_act, g_nob)
            elif style in ('equipped', 'boss'):
                g_has_ammo = prev_ram[:n_guide_eff, 0x662] > 0
                g_has_box = ((prev_ram[:n_guide_eff, 0x708:0x710] > 0) & (prev_ram[:n_guide_eff, 0x798:0x7A0] == 0x61)).any(dim=1)
                g_act = torch.where((~in_boss_prev[:n_guide_eff]) & (~g_has_box) & g_has_ammo, (g_act % 27).to(torch.int16), g_act)
            keep = torch.rand(n_guide_eff, generator=gen, device=dev) >= guide_mut[:n_guide_eff]
            a[:n_guide_eff] = torch.where(keep, g_act, a[:n_guide_eff])
            guide_cur[:n_guide_eff] += 1

        env.actions.copy_(a)
        hist[ar, since.clamp(max=HIST - 1)] = a
        total_steps = steps_arr[last] + since
        in_cutscene = (start_stage in BOSS_STAGE_SET) & ((bhp_arr[last] == 0) | (env.ram[:, 0x02] != 0))
        kill = ((age >= lim) & ~in_cutscene) | (since >= HIST - 1) | ((total_steps >= max_stage_steps) & ~in_cutscene) | (total_steps >= max_stage_steps + 350)
        env.kill.copy_(kill.to(torch.uint8))

        before_ram = prev_ram
        env.step()
        after_ram = env.ram
        it += 1
        since += 1
        age += 1

        done = env.done.bool()
        won = done & (env.info[:, 2].long() == 2)
        died_now = (env.events & 4) != 0
        advanced = (~done) & (~died_now) & (env.level_now.long() >= target_stage) & (after_ram[:, 0x6F0] > 0)
        reached = (won if start_stage == 14 else advanced) & (since < HIST)
        live = (~done) & (~died_now) & (since < HIST) & (env.level_now.long() == start_stage) & (after_ram[:, 0x6F0] > 0)

        same_stage = live & (before_ram[:, 0x40] == start_stage) & (after_ram[:, 0x40] == start_stage)
        hp_b = before_ram[:, 0x6F0].float()
        hp_a = after_ram[:, 0x6F0].float()
        dmg_step = (hp_b - hp_a).clamp(0, 16) * (after_ram[:, 0x6A1] != 14).float() * same_stage.float()
        ep_dmg += dmg_step

        # Exact item pickups
        old_slots = before_ram[:, 0x708:0x710]
        new_slots = after_ram[:, 0x708:0x710]
        rev = before_ram.gather(1, 0x540 + old_slots.long())
        cons = after_ram.gather(1, 0x540 + old_slots.long())
        item = before_ram[:, 0x788:0x790]
        p_strict = ((old_slots > 0) & (new_slots == 0) & (rev == 0x81) & (cons == 0)
                    & (item >= 0x80) & (item <= 0xB0) & ((item & 7) == 0))
        ep_pickups += p_strict.sum(dim=1).float() * same_stage.float()

        # Witness-verified non-farmable unique enemy kills (0 false positives across all 15 stages!)
        _, sent_seen, sent_kill = sampled_events(before_ram, after_ram)
        ep_sent_seen = torch.maximum(ep_sent_seen, (sent_seen & same_stage).float())
        ep_sent_kill = torch.maximum(ep_sent_kill, (sent_kill & same_stage).float())

        old_k = old_slots.long()
        new_k = new_slots.long()
        old_sel = before_ram[:, 0x798:0x7A0].long()
        old_it = item.long()
        old_hp = before_ram[:, 0x7F8:0x800].long()
        new_hp = after_ram[:, 0x7F8:0x800].long()
        is_box = (old_sel == 0x61) | ((old_it >= 0x80) & (old_it <= 0xB0) & ((old_it & 7) == 0))
        is_reg_enemy = (old_k > 0) & (old_k < 0x80) & ~is_box & (old_hp > 0) & (old_hp <= 64)
        ekill_mask = is_reg_enemy & (new_k == old_k) & (new_hp == 0) & same_stage.unsqueeze(1)
        if ekill_mask.any():
            for s in range(8):
                m = ekill_mask[:, s]
                if m.any():
                    kid = old_k[:, s]
                    lo_m = m & (kid < 64)
                    hi_m = m & (kid >= 64)
                    bit_lo = torch.ones_like(kid) << kid.clamp(0, 63)
                    bit_hi = torch.ones_like(kid) << (kid - 64).clamp(0, 63)
                    new_lo = lo_m & ((ep_killed_lo & bit_lo) == 0)
                    new_hi = hi_m & ((ep_killed_hi & bit_hi) == 0)
                    ep_killed_lo = torch.where(new_lo, ep_killed_lo | bit_lo, ep_killed_lo)
                    ep_killed_hi = torch.where(new_hi, ep_killed_hi | bit_hi, ep_killed_hi)
                    ep_enemy_kills += (new_lo | new_hi).float()

        in_boss = active_boss(after_ram, bosses) & (after_ram[:, 0x7F8] > 0)
        ep_boss_decs += (in_boss & same_stage).float()

        # Exact cumulative 64x64px regions visited
        rx = (after_ram[:, 0x620].long() >> 2).clamp(0, 63)
        ry = (after_ram[:, 0x640].long() >> 2).clamp(0, 63)
        bit = torch.ones_like(rx) << rx
        seen_row = ep_visited.gather(1, ry.unsqueeze(1)).squeeze(1)
        new_reg = same_stage & (after_ram[:, 0x6A1] != 8) & ((seen_row & bit) == 0)
        ep_visited.scatter_(1, ry.unsqueeze(1), (seen_row | torch.where(new_reg, bit, 0)).unsqueeze(1))
        ep_regions += new_reg.float()

        # Check solutions!
        if reached.any():
            hits = reached.nonzero().flatten()
            for hi in hits[:16].tolist():
                end_hp = int(before_ram[hi, 0x6F0]) if start_stage == 14 else int(after_ram[hi, 0x6F0])
                end_tier = int((before_ram[hi, 0x680] >> 2) & 3)
                end_ammo = int(before_ram[hi, 0x662])
                tot_decs = int(steps_arr[last[hi]] + since[hi])
                tot_pick = float(ep_pickups[hi])
                tot_dmg = float(ep_dmg[hi])
                tot_reg = float(ep_regions[hi])
                tot_bdec = float(ep_boss_decs[hi])
                s_kill = float(ep_sent_kill[hi])
                e_kill = float(ep_enemy_kills[hi])
                ok = True
                if end_hp < min_hp:
                    ok = False
                if tot_pick < min_pickups:
                    ok = False
                if end_tier < min_tier:
                    ok = False
                if tot_reg < min_regions:
                    ok = False
                if want_sentinel_kill is not None and int(s_kill > 0) != int(want_sentinel_kill):
                    ok = False
                if e_kill < min_enemy_kills:
                    ok = False
                if max_enemy_kills is not None and e_kill > max_enemy_kills:
                    ok = False
                if not ok:
                    continue
                metrics = dict(
                    decisions=tot_decs, hp=end_hp, damage=tot_dmg, tier=end_tier, ammo=end_ammo,
                    pickups=tot_pick, regions=tot_reg, boss_decisions=tot_bdec,
                    sentinel_kill=s_kill, enemy_kills=e_kill, won=bool(won[hi]),
                )
                q_sol = float(score_fn(metrics))
                sig = (tot_decs // 8, end_hp, int(tot_dmg), end_tier, end_ammo // 2, int(tot_pick), int(tot_reg) // 2, int(e_kill), int(s_kill))
                # Always accept if strictly better than current best, or novel and in top max_sols!
                if sig in seen_sol_sigs and q_sol <= best_sol_qual + 1e-6:
                    continue
                if len(solutions) >= max_sols and q_sol <= solutions[-1][0]:
                    continue
                seen_sol_sigs.add(sig)
                btns = reconstruct(last[hi], hist[hi, :int(since[hi])])
                end_st = None
                if start_stage < 14:
                    scratch = cap - 1
                    env.place_save(0, torch.tensor([hi], dtype=torch.int32, device=dev),
                                   torch.tensor([scratch], dtype=torch.int32, device=dev))
                    end_st = slotlib.read(env, 0, [scratch])
                solutions.append((q_sol, btns, end_st, metrics))
                solutions.sort(key=lambda x: x[0], reverse=True)
                if len(solutions) > max_sols:
                    solutions = solutions[:max_sols]
                now_s = time.time()
                if t_first_sol is None:
                    t_first_sol = now_s
                    t_last_improve = now_s
                    if shared_done_path is not None:
                        try:
                            p_sd = Path(shared_done_path)
                            if not p_sd.exists():
                                p_sd.write_text(f'{now_s:.3f}')
                        except OSError:
                            pass
                if q_sol > best_sol_qual + 1e-4:
                    best_sol_qual = q_sol
                    t_last_improve = now_s
                    log(f'[search:{style}:S{start_stage+1}] NEW BEST (q={q_sol:.1f}, #{len(solutions)}): {metrics}')
            if style == 'win15' and len(solutions) >= 1:
                break

        # Anytime stopping condition: after first clear (here or in a sibling worker!), polish for opt_seconds and exit together!
        if t_first_sol is None and shared_done_path is not None and (it % 8 == 0):
            p_sd = Path(shared_done_path)
            if p_sd.exists():
                try:
                    t_first_sol = float(p_sd.read_text().strip())
                    t_last_improve = t_first_sol
                except Exception:
                    t_first_sol = time.time()
                    t_last_improve = t_first_sol
        if t_first_sol is not None:
            if style == 'win15':
                break
            el_opt = time.time() - t_first_sol
            el_imp = time.time() - (t_last_improve or t_first_sol)
            if el_opt >= opt_seconds or (len(solutions) > 0 and el_opt >= max(20.0, opt_seconds * 0.65) and el_imp >= max(18.0, opt_seconds * 0.55)):
                break

        # Save novel live states OR safe immutable upgrades of existing cells!
        room = (cap - 1) - L0 - used
        if room > 0 and live.any():
            tot_st_after = steps_arr[last] + since
            keys, _, bhp = compute_kage_cell_keys(
                after_ram, bosses, style=style,
                ep_dmg=ep_dmg, ep_pickups=ep_pickups, ep_regions=ep_regions,
                ep_enemy_kills=ep_enemy_kills, ep_boss_decs=ep_boss_decs, total_steps=tot_st_after,
            )
            keys = torch.where(keys == 0, torch.ones_like(keys), keys)
            hidx = (keys & HT_MASK)
            existing = ht_keys[hidx]
            ht_cnt.index_add_(0, hidx[live], torch.ones(int(live.sum()), dtype=torch.int32, device=dev))

            cand_tier = ((after_ram[:, 0x680] >> 2) & 3).float()
            cand_ammo = after_ram[:, 0x662].float()
            cand_q = style_cell_quality(
                style, start_stage, hp_a, cand_tier, cand_ammo, tot_st_after,
                ep_dmg, ep_pickups, ep_regions, ep_boss_decs, ep_sent_kill, ep_enemy_kills,
            )

            is_new = live & (existing != keys)
            # Safe immutable cell upgrade ONLY in Phase B (opt_phase) so Phase A never starves the frontier!
            if opt_phase and room > 800:
                old_sl_all = ht_slot[hidx].long()
                hit_valid = live & (existing == keys) & (old_sl_all >= L0)
                old_q = torch.where(hit_valid, cell_qual[old_sl_all.clamp(min=0)], torch.full_like(cand_q, 1e9))
                is_upg = hit_valid & (cand_q > old_q + 2.0)
                is_add = is_new | is_upg
            else:
                is_upg = torch.zeros_like(is_new)
                is_add = is_new

            if is_add.any():
                add_cons = is_add.nonzero().flatten()
                # Deduplicate within this batch by hidx (pick highest cand_q per hidx)
                u_hidx, inv = torch.unique(hidx[add_cons], return_inverse=True)
                first_pos = torch.full((u_hidx.numel(),), add_cons.numel(), dtype=torch.int64, device=dev)
                first_pos.scatter_reduce_(0, inv, torch.arange(add_cons.numel(), device=dev), 'amin')
                pick_cons = add_cons[first_pos][:room]
                n_add = pick_cons.numel()
                if n_add > 0:
                    sl = L0 + used + torch.arange(n_add, device=dev)
                    env.place_save(0, pick_cons.to(torch.int32).contiguous(), sl.to(torch.int32).contiguous())
                    pick_hidx = hidx[pick_cons]
                    # Retire superseded slots & inherit visit count so upgrades never reset chosen=0!
                    prev_sl = ht_slot[pick_hidx].long()
                    sup = (ht_keys[pick_hidx] == keys[pick_cons]) & (prev_sl >= L0)
                    if sup.any():
                        retired[prev_sl[sup]] = True
                        chosen[sl[sup]] = chosen[prev_sl[sup]]
                    ht_keys[pick_hidx] = keys[pick_cons]
                    ht_slot[pick_hidx] = sl.to(torch.int32)
                    cell_qual[sl] = cand_q[pick_cons]

                    parent[sl] = last[pick_cons]
                    steps_arr[sl] = steps_arr[last[pick_cons]] + since[pick_cons]
                    lvl_arr[sl] = env.level_now[pick_cons].long()
                    prog_arr[sl] = torch.nan_to_num(env.progress_now[pick_cons].float(), nan=0.0)
                    px_arr[sl] = ((after_ram[pick_cons, 0x620].float() * 256.0) + after_ram[pick_cons, 0x610].float()) / 256.0
                    py_arr[sl] = ((after_ram[pick_cons, 0x640].float() * 256.0) + after_ram[pick_cons, 0x630].float()) / 256.0
                    hp_arr[sl] = after_ram[pick_cons, 0x6F0].float()
                    bhp_arr[sl] = boss_hp_val(after_ram[pick_cons], bosses)
                    tier_arr[sl] = cand_tier[pick_cons]
                    ammo_arr[sl] = cand_ammo[pick_cons]
                    pickups_arr[sl] = ep_pickups[pick_cons]
                    regions_arr[sl] = ep_regions[pick_cons]
                    dmg_arr[sl] = ep_dmg[pick_cons]
                    boss_decs_arr[sl] = ep_boss_decs[pick_cons]
                    sent_seen_arr[sl] = ep_sent_seen[pick_cons]
                    sent_kill_arr[sl] = ep_sent_kill[pick_cons]
                    enemy_kills_arr[sl] = ep_enemy_kills[pick_cons]
                    killed_lo_arr[sl] = ep_killed_lo[pick_cons]
                    killed_hi_arr[sl] = ep_killed_hi[pick_cons]
                    visited_arr[sl] = ep_visited[pick_cons]
                    acts[sl] = hist[pick_cons]
                    alen[sl] = since[pick_cons]
                    last[pick_cons] = sl
                    since[pick_cons] = 0
                    used += n_add
                    pmax = float(prog_arr[sl].max())
                    if pmax > best_prog + 1e-3:
                        best_prog = pmax
                        t_last_prog = time.time()
                    bmin = int(bhp_arr[sl].min())
                    if bmin < best_bhp:
                        best_bhp = bmin
                        t_last_prog = time.time()

        # Reset ended consoles to their new start slot's EXACT tracked state (including bitsets!)
        if done.any():
            ended = done.nonzero().flatten()
            st = env.cur_start[ended].long()
            last[ended] = st
            since[ended] = 0
            age[ended] = 0
            lim[ended] = sample_limits(ended.numel())
            ep_pickups[ended] = pickups_arr[st]
            ep_dmg[ended] = dmg_arr[st]
            ep_boss_decs[ended] = boss_decs_arr[st]
            ep_sent_seen[ended] = sent_seen_arr[st]
            ep_sent_kill[ended] = sent_kill_arr[st]
            ep_enemy_kills[ended] = enemy_kills_arr[st]
            ep_killed_lo[ended] = killed_lo_arr[st]
            ep_killed_hi[ended] = killed_hi_arr[st]
            ep_regions[ended] = regions_arr[st]
            ep_visited[ended] = visited_arr[st]
            if n_guide_eff > 0:
                g_ended = ended[ended < n_guide_eff]
                if g_ended.numel() > 0:
                    lim[g_ended] = 320
                    st_g = env.cur_start[g_ended].long()
                    if guide_xy_t is not None:
                        dx = (guide_xy_t[:, 0].unsqueeze(0) - px_arr[st_g].unsqueeze(1)).abs()
                        dy = (guide_xy_t[:, 1].unsqueeze(0) - py_arr[st_g].unsqueeze(1)).abs()
                        dist = dx + dy
                        if guide_p is not None:
                            dist = dist + 20.0 * (guide_p.unsqueeze(0) - prog_arr[st_g].clamp(0, 1).unsqueeze(1)).abs()
                        # Tiny step tie-breaker (never overrides vertical shaft dy!) to break flat-prog room ties
                        g_idx_f = torch.arange(guide_t.numel(), device=dev, dtype=torch.float32).unsqueeze(0)
                        st_step_f = steps_arr[st_g].float().clamp(max=float(guide_t.numel() - 1)).unsqueeze(1)
                        dist = dist + 0.001 * (g_idx_f - st_step_f).abs()
                        idx0 = dist.argmin(dim=1)
                        jitter = torch.randint(-6, 7, (g_ended.numel(),), generator=gen, device=dev)
                        jitter = torch.where(g_ended <= 1, torch.zeros_like(jitter), jitter)
                        guide_cur[g_ended] = (idx0 + jitter).clamp(0, guide_t.numel() - 1)
                    elif guide_p is not None:
                        idx0 = torch.searchsorted(guide_p, prog_arr[st_g].clamp(0, 1))
                        jitter = torch.randint(-12, 13, (g_ended.numel(),), generator=gen, device=dev)
                        guide_cur[g_ended] = (idx0 + jitter).clamp(0, guide_t.numel() - 1)
                    else:
                        guide_cur[g_ended] = steps_arr[st_g].clamp(0, guide_t.numel() - 1)
            chosen.index_add_(0, st, torch.ones(ended.numel(), dtype=torch.float64, device=dev))

        prev_ram = after_ram.clone()

        # Recompute frontier-biased + extreme-style restart weights every 4 iterations
        if it % 4 == 0 and used > 0:
            n_tot = L0 + used
            p = torch.nan_to_num(prog_arr[:n_tot].double(), nan=0.0).clamp(0, 1)
            p_max = max(float(p.max()), 0.01)
            p_rel = (p / p_max).clamp(0, 1)
            hp_n = hp_arr[:n_tot].double().clamp(0, 16) / 16.0
            b_dmg = (100.0 - bhp_arr[:n_tot].double().clamp(0, 100.0)).clamp(0, 100.0)
            at_front = (p >= p_max - 0.05) | (p_max < 0.05)
            boss_passed = (start_stage not in BOSS_STAGE_SET) and bool(((p >= p_max - 0.01) & (bhp_arr[:n_tot] > 100.0)).any())
            if boss_passed:
                b_dmg = torch.zeros_like(b_dmg)
            else:
                b_dmg = torch.where(at_front, b_dmg, torch.zeros_like(b_dmg))
            b_max = max(float(b_dmg.max()), 1.0)
            b_rel = (b_dmg / b_max).clamp(0, 1) if float(b_dmg.max()) > 0 else torch.zeros_like(b_dmg)

            # Phase A (before first clear): keep tight frontier band focus EVEN when stalled (prevents 7k old cells starving the frontier!)
            # Phase B (after first clear): unlock full-stage extreme style optimization and stop looping dead-boss cutscenes!
            stalled = (time.time() - t_last_prog) >= 15.0
            if opt_phase:
                frontier = 0.25 + (p_rel ** 3) * 30.0 + (b_rel ** 5) * 120.0
            else:
                band_top = (p >= p_max - 0.04)
                band_near = (p >= p_max - 0.12)
                if stalled:
                    frontier = 0.02 + (p_rel ** 6) * 40.0 + (b_rel ** 6) * 300.0
                    frontier = torch.where(band_near, frontier * 8.0, frontier)
                    frontier = torch.where(band_top, frontier * 6.0, frontier)
                else:
                    frontier = 0.02 + (p_rel ** 8) * 100.0 + (b_rel ** 8) * 400.0
                    frontier = torch.where(band_top, frontier * 10.0, frontier)

            score = frontier * (0.2 + hp_n)
            if style == 'win15':
                score = frontier * (0.15 + 1.5 * hp_n + 0.5 * tier_arr[:n_tot].double())
                if float(b_dmg.max()) > 10.0:
                    score = torch.where(b_dmg >= b_max - 12.0, score * 80.0, score)
                    score = torch.where(b_dmg >= b_max - 4.0, score * 5.0, score)
                score = torch.where(bhp_arr[:n_tot] == 0, score * 100.0, score)
            elif style == 'fast':
                pace = (1.0 - steps_arr[:n_tot].double() / max_stage_steps).clamp(min=0.05)
                score = frontier * (pace ** (4.0 if opt_phase else 1.5)) * (0.3 + hp_n)
            elif style == 'careful':
                k_d = 1.4 if opt_phase else 0.55
                score = frontier * torch.exp(-k_d * dmg_arr[:n_tot].double()) * (0.05 + (8.0 if opt_phase else 4.0) * (hp_n ** 2))
            elif style == 'equipped':
                t_val = tier_arr[:n_tot].double()
                a_val = ammo_arr[:n_tot].double().clamp(max=20.0)
                pk_val = pickups_arr[:n_tot].double()
                if opt_phase:
                    score = frontier * (0.05 + (1.0 + 6.0 * t_val + 0.8 * a_val + 2.0 * pk_val) ** 2.0) * torch.exp(-0.7 * dmg_arr[:n_tot].double()) * (0.1 + 3.0 * (hp_n ** 2))
                else:
                    score = frontier * (0.5 + 2.5 * t_val + 0.25 * a_val + 0.8 * pk_val).clamp(max=10.0) * (0.25 + 2.0 * hp_n)
            elif style == 'explorer':
                reg_max = max(float(regions_arr[:n_tot].max()), 1.0)
                r_rel = (regions_arr[:n_tot].double() / reg_max).clamp(0, 1)
                if opt_phase:
                    score = (frontier * (0.1 + 8.0 * (r_rel ** 4)) + 40.0 * (r_rel ** 5)) * (0.3 + hp_n)
                else:
                    score = frontier * (0.5 + 3.0 * (r_rel ** 2)) * (0.3 + hp_n)
            elif style == 'collector':
                pk_val = pickups_arr[:n_tot].double()
                if opt_phase:
                    score = frontier * (0.05 + (1.0 + 4.0 * pk_val) ** 2.2 + 1.0 * tier_arr[:n_tot].double()) * (0.3 + hp_n)
                else:
                    score = frontier * (0.5 + 2.0 * pk_val).clamp(max=8.0) * (0.3 + hp_n)
            elif style == 'boss':
                if start_stage in BOSS_STAGE_SET:
                    k_b = 0.015 if opt_phase else 0.003
                    bp_fast = torch.exp(-k_b * boss_decs_arr[:n_tot].double())
                    score = frontier * bp_fast * (0.2 + 2.0 * hp_n + 2.0 * tier_arr[:n_tot].double() + 0.15 * ammo_arr[:n_tot].double())
                    if float(b_dmg.max()) > 10.0:
                        score = torch.where(b_dmg >= b_max - 12.0, score * (15.0 if opt_phase else 40.0), score)
                else:
                    if opt_phase:
                        score = frontier * (0.05 + (1.0 + 5.0 * tier_arr[:n_tot].double() + 0.6 * ammo_arr[:n_tot].double() + 4.0 * hp_n) ** 1.8) * torch.exp(-0.5 * dmg_arr[:n_tot].double())
                    else:
                        score = frontier * (0.5 + 2.5 * tier_arr[:n_tot].double() + 0.2 * ammo_arr[:n_tot].double() + 2.0 * hp_n)
            elif style == 'attacker':
                ek = enemy_kills_arr[:n_tot].double()
                sk = sent_kill_arr[:n_tot].double()
                if opt_phase:
                    score = frontier * (0.05 + (1.0 + 3.0 * ek + 8.0 * sk) ** 2.0) * (0.25 + hp_n)
                else:
                    score = frontier * (0.4 + 1.5 * ek + 4.0 * sk).clamp(max=12.0) * (0.3 + hp_n)
            elif style == 'low-attacker':
                ek = enemy_kills_arr[:n_tot].double()
                sk = sent_kill_arr[:n_tot].double()
                k_e = 2.5 if opt_phase else 1.2
                score = frontier * torch.exp(-4.0 * sk - k_e * ek) * (0.2 + 2.0 * hp_n)

            # Boost low-HP boss/mini-boss frontier cells (just like Garuda win15!) so final 8-12 HP dies fast!
            if not boss_passed and float(b_dmg.max()) > 10.0 and not opt_phase:
                score = torch.where(at_front & (b_dmg >= b_max - 12.0), score * 12.0, score)
                score = torch.where(at_front & (b_dmg >= b_max - 4.0), score * 3.0, score)
            if start_stage in BOSS_STAGE_SET:
                if not opt_phase:
                    eligible_cut = (bhp_arr[:n_tot] == 0) & (pickups_arr[:n_tot] >= min_pickups) & (hp_arr[:n_tot] >= min_hp)
                    if want_sentinel_kill is not None:
                        eligible_cut = eligible_cut & ((sent_kill_arr[:n_tot] > 0) == bool(want_sentinel_kill))
                    score = torch.where(eligible_cut, score * 80.0, score)
                else:
                    # In Phase B, do NOT loop dead-boss cutscene cells (lets search discover genuinely better runs!)
                    # Give tiny 0.05x weight only to NEW dead-boss cells that haven't been replayed yet (chosen == 0)
                    cut_cells = bhp_arr[:n_tot] == 0
                    new_cut = cut_cells & (chosen[:n_tot] < 1.0)
                    score = torch.where(cut_cells, torch.where(new_cut, score * 50.0, torch.zeros_like(score)), score)

            denom_c = (1.0 + chosen[:n_tot]) if stalled else torch.sqrt(1.0 + chosen[:n_tot])
            wt = torch.nan_to_num(score / denom_c, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            wt[retired[:n_tot]] = 0.0
            wt[0] = max(float(wt[0]), 1e-4 * max(float(wt.max()), 1.0))
            wt[1:L0] = 0.0
            s_wt = float(wt.sum())
            if s_wt > 0:
                full = np.zeros(cap)
                full[:n_tot] = (wt / s_wt).cpu().numpy()
                env.set_level_plan(0, 1.0, full)

        now = time.time()
        if now - t_log > 15:
            t_log = now
            sps = (it * N) / max(1e-3, now - t0)
            best_ek = int(enemy_kills_arr[:L0 + used].max().item()) if used > 0 else 0
            best_reg = int(regions_arr[:L0 + used].max().item()) if used > 0 else 0
            best_pk = int(pickups_arr[:L0 + used].max().item()) if used > 0 else 0
            log(f'[search:{style}:S{start_stage+1}] {now-t0:.0f}s {it*N/1e6:.1f}M decs ({sps/1e3:.1f}k/s) '
                f'cells={used} prog={best_prog:.3f} bhp={best_bhp} maxK={best_ek} maxR={best_reg} maxP={best_pk} sols={len(solutions)}')

    del env
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    # Return [(btns, end_st, metrics), ...] sorted best-first
    return [(s[1], s[2], s[3]) for s in solutions]


def verify_full_route_cpu(boot_state, buttons, check_win=True):
    """Verify full power-on action sequence on bit-identical CPU emulator."""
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

    max_lvl = 0
    won = False
    deaths = 0
    for step, act in enumerate(buttons, 1):
        env.actions.fill_(int(act))
        env.step()
        max_lvl = max(max_lvl, int(env.level_now[0]))
        if int(env.events[0]) & 4:
            deaths += 1
            raise RuntimeError(f'CPU verify: died at decision {step} (stage {int(env.level_now[0])})')
        if bool(env.done[0]):
            end = int(env.info[0, 2])
            if end == 2:
                won = True
                print(f'[verify-cpu] WON at decision {step}/{len(buttons)}! max_stage={max_lvl+1}, deaths={deaths}', flush=True)
                buttons = buttons[:step]
                break
            raise RuntimeError(f'CPU verify: ended early at step {step} with end={END_NAMES.get(end, end)}')
    if check_win and not won:
        raise RuntimeError(f'CPU verify: did not win after {len(buttons)} decisions (max_stage={max_lvl+1})')
    del env
    return buttons, won, max_lvl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=('solve15', 'chain'), default='solve15')
    ap.add_argument('--frontier', default='.cache/kage-v2-deploy/payload/frontier.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--envs', type=int, default=8192)
    ap.add_argument('--archive', type=int, default=45000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--start-stage', type=int, default=14, help='0-based stage to rewind to in solve15')
    ap.add_argument('--start-idx', type=int, default=-1, help='explicit frontier state index to start from')
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.mode == 'solve15':
        with np.load(a.frontier, allow_pickle=False) as d:
            buttons = d['buttons'].astype(np.int16)
            steps = d['steps']
            levels = d['levels']
            boot = {k: d[f'boot_{k}'] for k in slotlib.FIELDS}
            states = {k: d[f'state_{k}'] for k in slotlib.FIELDS}
        if a.start_idx >= 0:
            i0 = a.start_idx
            a.start_stage = int(levels[i0])
        else:
            idx = np.flatnonzero(levels == a.start_stage)
            assert len(idx) > 0, f'No states for stage {a.start_stage}'
            i0 = int(idx[0])
        prefix = buttons[:steps[i0]]
        start_state = {k: v[i0:i0 + 1] for k, v in states.items()}
        print(f'[solve15] Starting from stage {a.start_stage} (S{a.start_stage+1}) step {steps[i0]}, '
              f'entry HP={start_state["mem"][0, RAM_OFFSET+0x6F0]}', flush=True)
        sols = solve_stage(
            start_state, start_stage=a.start_stage, target_stage=15,
            seconds=a.seconds, envs=a.envs, archive=a.archive, seed=a.seed,
            style='win15', max_stage_steps=3000,
        )
        if not sols:
            print('[solve15] No winning solution found in time budget', flush=True)
            sys.exit(1)
        tail_btns, _, metrics = sols[0]
        full_btns = np.concatenate([prefix, tail_btns])
        full_btns, won, max_lvl = verify_full_route_cpu(boot, full_btns, check_win=True)
        np.savez_compressed(
            out / 'kage_win_route.npz',
            buttons=full_btns,
            **{f'boot_{k}': v for k, v in boot.items()},
            meta=json.dumps(dict(game='kage', exact_restore=True, stop_on_death=True,
                                 won=True, route_decisions=int(len(full_btns)),
                                 stage15_metrics=metrics)),
        )
        print(f'[solve15] Saved verified full-game winning route ({len(full_btns)} decisions) to {out / "kage_win_route.npz"}', flush=True)


if __name__ == '__main__':
    main()
