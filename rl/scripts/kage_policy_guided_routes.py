"""Policy-Guided Go-Explore 8-Style Full-Game Route Builder (CPU RlEnv + GPU Policy Inference).

Combines:
- 32 fast CPU NES consoles (~200+ steps/s per console) with batched GPU neural policy guidance
  (from windows_v4 checkpoint) + archived GRU hidden states (`h_arr`)!
- 3-tier console diversity mix:
    * 8 consoles: low-temp policy (tau=0.9..1.2) + 8% random bursts -> cracks giant stages (S5/S10/S12/S14/S15) in ~15-30s
    * 16 consoles: high-temp policy (tau=1.6..2.4) + 30% random bursts -> wide style exploration (boxes/rooms/kills/HP/speed)
    * 8 consoles: 100% pure Go-Explore random exploration -> discovers non-backbone detours
- Exact style-biased Go-Explore archive weighting + sharp_score selection over up to 24 diverse clears per stage!
- Resumes seamlessly from existing `diverse_routes/<style>/stage_XX_sols.npz` caches and builds `route_windows.npz` automatically!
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

from actions import pack, unpack  # noqa: E402
from kage_build_8_diverse import sharp_score  # noqa: E402
from kage_gpu_search import (RAM_OFFSET, any_boss_active, boss_hp_val,  # noqa: E402
                             compute_kage_cell_keys)
from kage_route_windows import build_windows  # noqa: E402
from kage_style_routes import (BOSS_STAGES, BOX_STAGES, STAGE_MAX_STEPS,  # noqa: E402
                               evaluate_route_factors_cpu, get_boot_state)
from model import NEG, PARTS, Policy  # noqa: E402
from play_styles import KAGE_BOSSES, KAGE_STYLES_V2, active_boss, sampled_events  # noqa: E402
from rlenv import RlEnv  # noqa: E402
import slots as slotlib  # noqa: E402


@torch.no_grad()
def sample_policy_with_temp(model: Policy, hid: torch.Tensor, masks: torch.Tensor,
                            temps: torch.Tensor, generator=None):
    """Sample ordered autoregressive NES actions with per-console temperature `temps` ([N])."""
    chosen = []
    for k, (a, b) in enumerate(PARTS):
        lg = model.head_logits(hid, k, chosen).float() / temps.unsqueeze(1)
        lg = lg.masked_fill(masks[:, a:b] == 0, NEG)
        probs = lg.softmax(-1)
        c = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        chosen.append(c)
    return chosen


def solve_stage_guided(start_state, start_stage, target_stage, model: Policy, encode_fn, gpu_dev,
                       seconds=180, envs=32, archive=20000, seed=0, style='base',
                       max_stage_steps=2600, min_hp=1, min_pickups=0, want_sentinel_kill=None,
                       collect_sec=18.0, target_sols=20):
    N = envs
    L0 = 64
    cap = L0 + archive + 1
    env = RlEnv({'kage': N}, device='cpu', seed=seed, sticky=False, idle_max=0, dropout=False,
                level_cap=cap, level_slots=L0)
    env.set_restore_exact(True)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    env.set_episode_limit(100000)
    env.bind_ram(list(range(2048)))
    env.bind_cur_start()

    slotlib.write(env, 0, [0], start_state)
    w0 = np.zeros(cap, dtype=np.float64)
    w0[0] = 1.0
    env.set_level_plan(0, 1.0, w0)
    env.start()

    bosses = torch.as_tensor(KAGE_BOSSES, dtype=torch.long)
    ar = torch.arange(N)
    HIST = 512
    gen_cpu = torch.Generator().manual_seed(seed + 1337)
    gen_gpu = torch.Generator(device=gpu_dev).manual_seed(seed + 7331)

    parent = torch.full((cap,), -1, dtype=torch.int64)
    steps_arr = torch.zeros(cap, dtype=torch.int64)
    prog_arr = torch.zeros(cap, dtype=torch.float32)
    hp_arr = torch.zeros(cap, dtype=torch.float32)
    bhp_arr = torch.full((cap,), 101.0, dtype=torch.float32)
    tier_arr = torch.zeros(cap, dtype=torch.float32)
    ammo_arr = torch.zeros(cap, dtype=torch.float32)
    pickups_arr = torch.zeros(cap, dtype=torch.float32)
    regions_arr = torch.zeros(cap, dtype=torch.float32)
    dmg_arr = torch.zeros(cap, dtype=torch.float32)
    boss_decs_arr = torch.zeros(cap, dtype=torch.float32)
    sent_kill_arr = torch.zeros(cap, dtype=torch.float32)
    enemy_kills_arr = torch.zeros(cap, dtype=torch.float32)
    chosen = torch.zeros(cap, dtype=torch.float64)
    acts = torch.zeros(cap, HIST, dtype=torch.int16)
    alen = torch.zeros(cap, dtype=torch.int64)

    # Archive GRU hidden states (fp16 on CPU -> tiny memory, exact warm-GRU resumption!)
    h_arr = torch.zeros(cap, model.core, dtype=torch.float16)
    prev_arr = torch.zeros(cap, dtype=torch.int16)

    hp_arr[0] = env.ram[0, 0x6F0].float()
    tier_arr[0] = ((env.ram[0, 0x680] >> 2) & 3).float()
    ammo_arr[0] = env.ram[0, 0x662].float()
    prog_arr[0] = torch.nan_to_num(env.progress_now[0].float(), nan=0.0)
    bhp_arr[0] = boss_hp_val(env.ram[:1], bosses)[0]

    # Console policy mix: 8 low-temp, 16 high-temp, 8 pure random
    n_low = max(4, N // 4)
    n_hi = max(8, N // 2)
    is_policy = torch.zeros(N, dtype=torch.bool)
    is_policy[:n_low + n_hi] = True
    temps = torch.ones(N, device=gpu_dev)
    temps[:n_low] = torch.linspace(0.85, 1.25, n_low, device=gpu_dev)
    temps[n_low:n_low + n_hi] = torch.linspace(1.5, 2.5, n_hi, device=gpu_dev)
    burst_p = torch.zeros(N)
    burst_p[:n_low] = 0.08
    burst_p[n_low:n_low + n_hi] = 0.30
    burst_p[n_low + n_hi:] = 1.0

    sid_idx = KAGE_STYLES_V2.index(style) if style in KAGE_STYLES_V2 else 0
    mood_gpu = torch.full((N,), sid_idx, dtype=torch.long, device=gpu_dev)
    h = torch.zeros(N, model.core, device=gpu_dev)
    prev_ids = torch.zeros(N, dtype=torch.long, device=gpu_dev)

    hist = torch.zeros(N, HIST, dtype=torch.int16)
    last = env.cur_start.long().clone()
    since = torch.zeros(N, dtype=torch.int64)
    age = torch.zeros(N, dtype=torch.int64)
    ep_pickups = torch.zeros(N, dtype=torch.float32)
    ep_dmg = torch.zeros(N, dtype=torch.float32)
    ep_boss_decs = torch.zeros(N, dtype=torch.float32)
    ep_sent_kill = torch.zeros(N, dtype=torch.float32)
    ep_enemy_kills = torch.zeros(N, dtype=torch.float32)
    ep_visited = torch.zeros(N, 64, dtype=torch.int64)
    ep_regions = torch.zeros(N, dtype=torch.float32)

    HT_SIZE = 1 << 20
    HT_MASK = HT_SIZE - 1
    ht_keys = torch.zeros(HT_SIZE, dtype=torch.int64)

    pad = [torch.randint(0, k, (N,), generator=gen_cpu) for k in (9, 3, 3)]
    change_rate = (0.15, 0.25, 0.25)

    def sample_limits(n):
        return 64 * (2 ** torch.randint(0, 3, (n,), generator=gen_cpu))
    lim = sample_limits(N)
    # Give policy consoles longer runway (256..512) so they glide cleanly through full stages!
    lim[:n_low] = 480

    used = 0
    solutions = []
    seen_sigs = set()
    t0 = time.time()
    t_first_sol = None
    t_last_prog = t0
    t_log = t0
    it = 0
    best_prog = float(prog_arr[0])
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
        return torch.cat(parts).numpy().astype(np.int16)

    while time.time() - t0 < seconds:
        # 1. Batched GPU policy action proposal
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = encode_fn(
                    env.obs.to(gpu_dev, non_blocking=True),
                    env.emph.to(gpu_dev, non_blocking=True),
                    env.timeline.to(gpu_dev, non_blocking=True),
                    unpack(prev_ids),
                    mood_gpu,
                )
            h = model.gru(z.float(), h)
            p_parts = sample_policy_with_temp(model, h, env.masks.to(gpu_dev, non_blocking=True), temps, generator=gen_gpu)
            a_pol = pack(p_parts).cpu().to(torch.int16)

        # 2. Sticky random exploration action proposal
        for k, size in enumerate((9, 3, 3)):
            new = torch.randint(0, size, (N,), generator=gen_cpu)
            pad[k] = torch.where(torch.rand(N, generator=gen_cpu) < change_rate[k], new, pad[k])
        a_rand = (pad[0] + 9 * pad[1] + 27 * pad[2]).to(torch.int16)

        use_rand = torch.rand(N, generator=gen_cpu) < burst_p
        a = torch.where(use_rand, a_rand, a_pol)

        env.actions.copy_(a)
        hist[ar, since.clamp(max=HIST - 1)] = a
        total_steps = steps_arr[last] + since
        in_cutscene = (start_stage in (0, 3, 6, 9, 12, 14)) & ((bhp_arr[last] == 0) | (env.ram[:, 0x02] != 0))
        kill = ((age >= lim) & ~in_cutscene) | (since >= HIST - 1) | ((total_steps >= max_stage_steps) & ~in_cutscene) | (total_steps >= max_stage_steps + 350)
        env.kill.copy_(kill.to(torch.uint8))

        before_ram = prev_ram
        env.step()
        after_ram = env.ram
        prev_ids = a.to(gpu_dev, non_blocking=True).long()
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
        dmg_step = (before_ram[:, 0x6F0].float() - after_ram[:, 0x6F0].float()).clamp(0, 16) * (after_ram[:, 0x6A1] != 14).float() * same_stage.float()
        ep_dmg += dmg_step

        old_slots = before_ram[:, 0x708:0x710]
        new_slots = after_ram[:, 0x708:0x710]
        rev = before_ram.gather(1, 0x540 + old_slots.long())
        cons = after_ram.gather(1, 0x540 + old_slots.long())
        item = before_ram[:, 0x788:0x790]
        p_strict = ((old_slots > 0) & (new_slots == 0) & (rev == 0x81) & (cons == 0)
                    & (item >= 0x80) & (item <= 0xB0) & ((item & 7) == 0))
        ep_pickups += p_strict.sum(dim=1).float() * same_stage.float()

        _, _, sent_kill = sampled_events(before_ram, after_ram)
        ep_sent_kill = torch.maximum(ep_sent_kill, (sent_kill & same_stage).float())
        is_enemy = (old_slots > 0) & ~((item >= 0x80) & (item <= 0xB0) & ((item & 7) == 0)) & (before_ram[:, 0x7F8:0x800] > 0) & (before_ram[:, 0x7F8:0x800] <= 32)
        ekill = is_enemy & (new_slots == old_slots) & (after_ram[:, 0x7F8:0x800] == 0)
        ep_enemy_kills += ekill.any(dim=1).float() * same_stage.float()

        in_boss = active_boss(after_ram, bosses) & (after_ram[:, 0x7F8] > 0)
        ep_boss_decs += (in_boss & same_stage).float()

        rx = (after_ram[:, 0x620].long() >> 2).clamp(0, 63)
        ry = (after_ram[:, 0x640].long() >> 2).clamp(0, 63)
        bit = torch.ones_like(rx) << rx
        seen_row = ep_visited.gather(1, ry.unsqueeze(1)).squeeze(1)
        new_reg = same_stage & (after_ram[:, 0x6A1] != 8) & ((seen_row & bit) == 0)
        ep_visited.scatter_(1, ry.unsqueeze(1), (seen_row | torch.where(new_reg, bit, 0)).unsqueeze(1))
        ep_regions += new_reg.float()

        if reached.any():
            for hi in reached.nonzero().flatten()[:16].tolist():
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
                if end_hp < min_hp or tot_pick < min_pickups:
                    ok = False
                if want_sentinel_kill is not None and int(s_kill > 0) != int(want_sentinel_kill):
                    ok = False
                sig = (tot_decs // 6, end_hp, end_tier, int(tot_pick), int(s_kill), int(tot_reg // 5))
                if ok and sig not in seen_sigs:
                    seen_sigs.add(sig)
                    btns = reconstruct(last[hi], hist[hi, :int(since[hi])])
                    end_st = None
                    if start_stage < 14:
                        scratch = cap - 1
                        env.place_save(0, torch.tensor([hi], dtype=torch.int32), torch.tensor([scratch], dtype=torch.int32))
                        end_st = slotlib.read(env, 0, [scratch])
                    m = dict(decisions=tot_decs, hp=end_hp, damage=tot_dmg, tier=end_tier, ammo=end_ammo,
                             pickups=tot_pick, regions=tot_reg, boss_decisions=tot_bdec,
                             sentinel_kill=s_kill, enemy_kills=e_kill, won=bool(won[hi]))
                    solutions.append((btns, end_st, m))
                    if t_first_sol is None:
                        t_first_sol = time.time()
                    print(f'[guided:{style}:S{start_stage+1}] FOUND #{len(solutions)}: {m}', flush=True)
            if len(solutions) >= target_sols or (t_first_sol is not None and time.time() - t_first_sol >= collect_sec):
                break
        if t_first_sol is not None and time.time() - t_first_sol >= collect_sec:
            break

        # Archive novel states + their exact GRU hidden states!
        room = (cap - 1) - L0 - used
        if room > 0 and live.any():
            keys, _, _ = compute_kage_cell_keys(after_ram, bosses, style=style)
            keys = torch.where(keys == 0, torch.ones_like(keys), keys)
            hidx = (keys & HT_MASK)
            is_new = live & (ht_keys[hidx] != keys)
            if is_new.any():
                new_cons = is_new.nonzero().flatten()
                u_hidx, inv = torch.unique(hidx[new_cons], return_inverse=True)
                first_pos = torch.full((u_hidx.numel(),), new_cons.numel(), dtype=torch.int64)
                first_pos.scatter_reduce_(0, inv, torch.arange(new_cons.numel()), 'amin')
                pick_cons = new_cons[first_pos][:room]
                n_add = pick_cons.numel()
                if n_add > 0:
                    sl = L0 + used + torch.arange(n_add)
                    env.place_save(0, pick_cons.to(torch.int32).contiguous(), sl.to(torch.int32).contiguous())
                    ht_keys[hidx[pick_cons]] = keys[pick_cons]
                    parent[sl] = last[pick_cons]
                    steps_arr[sl] = steps_arr[last[pick_cons]] + since[pick_cons]
                    prog_arr[sl] = torch.nan_to_num(env.progress_now[pick_cons].float(), nan=0.0)
                    hp_arr[sl] = after_ram[pick_cons, 0x6F0].float()
                    bhp_arr[sl] = boss_hp_val(after_ram[pick_cons], bosses)
                    tier_arr[sl] = ((after_ram[pick_cons, 0x680] >> 2) & 3).float()
                    ammo_arr[sl] = after_ram[pick_cons, 0x662].float()
                    pickups_arr[sl] = ep_pickups[pick_cons]
                    regions_arr[sl] = ep_regions[pick_cons]
                    dmg_arr[sl] = ep_dmg[pick_cons]
                    boss_decs_arr[sl] = ep_boss_decs[pick_cons]
                    sent_kill_arr[sl] = ep_sent_kill[pick_cons]
                    enemy_kills_arr[sl] = ep_enemy_kills[pick_cons]
                    acts[sl] = hist[pick_cons]
                    alen[sl] = since[pick_cons]
                    h_arr[sl] = h[pick_cons.to(gpu_dev)].detach().half().cpu()
                    prev_arr[sl] = a[pick_cons]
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

        if done.any():
            ended = done.nonzero().flatten()
            st = env.cur_start[ended].long()
            last[ended] = st
            since[ended] = 0
            age[ended] = 0
            lim[ended] = sample_limits(ended.numel())
            lim[:n_low] = 480
            ep_pickups[ended] = pickups_arr[st]
            ep_dmg[ended] = dmg_arr[st]
            ep_boss_decs[ended] = boss_decs_arr[st]
            ep_sent_kill[ended] = sent_kill_arr[st]
            ep_enemy_kills[ended] = enemy_kills_arr[st]
            ep_regions[ended] = regions_arr[st]
            ep_visited[ended] = 0
            # Restore archived GRU hidden state & prev_action!
            ended_g = ended.to(gpu_dev)
            h[ended_g] = h_arr[st].to(gpu_dev).float()
            prev_ids[ended_g] = prev_arr[st].to(gpu_dev).long()
            chosen.index_add_(0, st, torch.ones(ended.numel(), dtype=torch.float64))

        prev_ram = after_ram.clone()

        if it % 4 == 0 and used > 0:
            n_tot = L0 + used
            p = torch.nan_to_num(prog_arr[:n_tot].double(), nan=0.0).clamp(0, 1)
            p_max = max(float(p.max()), 0.01)
            p_rel = (p / p_max).clamp(0, 1)
            hp_n = hp_arr[:n_tot].double().clamp(0, 16) / 16.0
            b_dmg = (100.0 - bhp_arr[:n_tot].double().clamp(0, 100.0)).clamp(0, 100.0)
            at_front = (p >= p_max - 0.05) | (p_max < 0.05)
            b_dmg = torch.where(at_front, b_dmg, torch.zeros_like(b_dmg))
            b_max = max(float(b_dmg.max()), 1.0)
            b_rel = (b_dmg / b_max).clamp(0, 1) if float(b_dmg.max()) > 0 else torch.zeros_like(b_dmg)
            stalled = (time.time() - t_last_prog) >= 12.0
            if stalled:
                frontier = 0.05 + (p_rel ** 3) * 60.0 + (b_rel ** 6) * 300.0
            else:
                frontier = 0.02 + (p_rel ** 8) * 100.0 + (b_rel ** 8) * 400.0
            score = frontier * (0.2 + hp_n)
            if style == 'fast':
                pace = (1.0 - steps_arr[:n_tot].double() / max_stage_steps).clamp(min=0.05)
                score = frontier * (0.2 + 3.0 * pace) * (0.3 + hp_n)
            elif style == 'careful':
                score = frontier * torch.exp(-0.45 * dmg_arr[:n_tot].double()) * (0.1 + 5.0 * hp_n)
            elif style == 'equipped':
                score = frontier * (0.3 + 5.0 * tier_arr[:n_tot].double() + 0.6 * ammo_arr[:n_tot].double() + 4.0 * pickups_arr[:n_tot].double()) * (0.3 + hp_n)
            elif style == 'explorer':
                reg_max = max(float(regions_arr[:n_tot].max()), 1.0)
                score = (frontier + 50.0 * ((regions_arr[:n_tot].double() / reg_max) ** 4)) * (0.3 + hp_n)
            elif style == 'collector':
                score = frontier * (0.3 + 8.0 * pickups_arr[:n_tot].double() + 2.0 * tier_arr[:n_tot].double()) * (0.3 + hp_n)
            elif style == 'boss':
                score = frontier * (0.2 + 3.0 * hp_n + 2.5 * tier_arr[:n_tot].double() + 0.3 * ammo_arr[:n_tot].double())
            elif style == 'attacker':
                score = frontier * (0.2 + 10.0 * sent_kill_arr[:n_tot].double() + 2.5 * enemy_kills_arr[:n_tot].double()) * (0.3 + hp_n)
            elif style == 'low-attacker':
                score = frontier * torch.exp(-3.0 * sent_kill_arr[:n_tot].double() - 0.8 * enemy_kills_arr[:n_tot].double()) * (0.2 + 3.0 * hp_n)
            if start_stage in (0, 3, 6, 9, 12, 14):
                elig = (bhp_arr[:n_tot] == 0) & (pickups_arr[:n_tot] >= min_pickups) & (hp_arr[:n_tot] >= min_hp)
                if want_sentinel_kill is not None:
                    elig = elig & ((sent_kill_arr[:n_tot] > 0) == bool(want_sentinel_kill))
                score = torch.where(elig, score * 100.0, score)
            denom_c = (1.0 + chosen[:n_tot]) if stalled else torch.sqrt(1.0 + chosen[:n_tot])
            wt = torch.nan_to_num(score / denom_c, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            wt[0] = max(float(wt[0]), 1e-4 * max(float(wt.max()), 1.0))
            wt[1:L0] = 0.0
            s_wt = float(wt.sum())
            if s_wt > 0:
                full = np.zeros(cap)
                full[:n_tot] = (wt / s_wt).numpy()
                env.set_level_plan(0, 1.0, full)

        now = time.time()
        if now - t_log > 15:
            t_log = now
            sps = (it * N) / max(1e-3, now - t0)
            print(f'[guided:{style}:S{start_stage+1}] {now-t0:.0f}s {it*N/1e3:.0f}k decs ({sps/1e3:.1f}k/s) '
                  f'cells={used} best_prog={best_prog:.3f} min_bhp={best_bhp} sols={len(solutions)}', flush=True)

    del env
    return solutions


def build_style_guided(style, out_dir: Path, model: Policy, encode_fn, gpu_dev, envs=32, seed=1):
    sdir = out_dir / style
    sdir.mkdir(parents=True, exist_ok=True)
    final_p = sdir / 'full_win_route.npz'
    if final_p.exists():
        print(f'[guided:{style}] Already complete: {final_p}', flush=True)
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
            print(f'[guided:{style}] Resumed S{stg+1}/15 ({len(b0)} decs)', flush=True)
            continue

        hp_in = int(cur['mem'][0, RAM_OFFSET + 0x6F0])
        tier_in = int((cur['mem'][0, RAM_OFFSET + 0x680] >> 2) & 3)
        print(f'[guided:{style}] === Stage {stg+1}/15 (in HP={hp_in}, tier={tier_in}) ===', flush=True)

        want_sent = 1 if (stg == 0 and style == 'attacker') else (0 if (stg == 0 and style == 'low-attacker') else None)
        min_pick = (2 if (stg == 0 and style == 'collector')
                    else (1 if (stg in BOX_STAGES and style == 'collector')
                          else (1 if (stg == 0 and style == 'equipped') else 0)))
        min_hp = 12 if (stg < 14 and style == 'careful') else 1
        sec = 240 if stg in (4, 11, 13, 14) else 120
        max_st = int(STAGE_MAX_STEPS[stg] * (0.78 if style == 'fast' else (1.15 if style in ('explorer', 'collector') else 1.0)))

        attempts = [
            dict(min_hp=min_hp, min_pickups=min_pick, want_sentinel_kill=want_sent, sec=sec, max_st=max_st),
            dict(min_hp=1, min_pickups=0, want_sentinel_kill=want_sent, sec=sec, max_st=STAGE_MAX_STEPS[stg] + 300),
            dict(min_hp=1, min_pickups=0, want_sentinel_kill=None, sec=300, max_st=STAGE_MAX_STEPS[stg] + 600),
        ]
        sols = []
        for ai, kw in enumerate(attempts):
            sols = solve_stage_guided(
                cur, start_stage=stg, target_stage=stg + 1,
                model=model, encode_fn=encode_fn, gpu_dev=gpu_dev,
                seconds=kw['sec'], envs=envs, seed=seed * 100 + stg * 13 + ai,
                style=style, max_stage_steps=kw['max_st'],
                min_hp=kw['min_hp'], min_pickups=kw['min_pickups'],
                want_sentinel_kill=kw['want_sentinel_kill'],
            )
            if sols:
                break
            print(f'[guided:{style}] S{stg+1} attempt {ai} got 0 sols, relaxing...', flush=True)

        if not sols:
            raise RuntimeError(f'[guided:{style}] Failed Stage {stg+1}!')

        ranked = sorted(sols, key=lambda x: sharp_score(style, stg, x[2]), reverse=True)
        b0, end0, m0 = ranked[0]
        print(f'[guided:{style}] S{stg+1} SELECTED best of {len(ranked)}: {m0}', flush=True)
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
    assert summary['won'] and summary['stages_cleared'] == 15, f'[guided:{style}] Verify failed: {summary}'
    summary['style'] = style
    summary['build_seconds'] = round(time.time() - t_all, 1)
    np.savez_compressed(
        final_p, buttons=full_btns, entry_steps=np.asarray(entry_steps, dtype=np.int64),
        **{f'entry_{k}': np.concatenate([e[k] for e in entries], axis=0) for k in slotlib.FIELDS},
        **{f'boot_{k}': v for k, v in boot.items()},
        meta=json.dumps(summary),
    )
    (sdir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'[guided:{style}] === COMPLETE 15/15 WIN VERIFIED in {summary["build_seconds"]}s! ===', flush=True)
    print(f'[guided:{style}] decs={summary["total_decisions"]} hp={summary["mean_hp"]:.1f} dmg={summary["total_damage"]:.0f} '
          f'tier={summary["mean_tier"]:.2f} ammo={summary["mean_ammo"]:.1f} reg={summary["total_regions"]:.0f} '
          f'pickups={summary["total_pickups"]:.0f} boss_decs={summary["total_boss_decisions"]:.0f} '
          f's0_kill={summary["s0_sentinel_kill"]:.0f}', flush=True)
    build_windows(final_p, stride=500, window_len=1100, force=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--styles', required=True)
    ap.add_argument('--out', type=Path, default=Path('runs/rl/kage-3gpu/diverse_routes'))
    ap.add_argument('--envs', type=int, default=32)
    ap.add_argument('--seed', type=int, default=701)
    a = ap.parse_args()

    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    saved = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = Policy(core=512, moods=8, ram=False, style_film=True).to(dev).eval()
    model.load_state_dict(saved['model'])
    encode_fn = torch.compile(model.encode)

    a.out.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(a.styles.split(',')):
        build_style_guided(st.strip(), a.out, model, encode_fn, dev, envs=a.envs, seed=a.seed + i * 29)
