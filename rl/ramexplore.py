"""Game-agnostic route search: Go-Explore whose cells come from the whole of the console's RAM. No per-game code.

Why (2026-11-15): every stall of the per-game searches (rl/explore.py, rl/goexplore.py) was a hand-picked cell
that missed some part of the game's state (Kage's player state and boss HP, Final Mission's battleship damage,
Mario's maze phase). The game keeps all of its state in its 2 KB of RAM, so here a cell is one (address, value) pair:
a console that shows a value no console has shown at that address is saved, and it owns that pair. Restarts favour
saved states that own rarely-seen pairs, so the search climbs whatever the game counts (boss HP down hit by hit,
a new stage number, a new screen position) without being told what it means. A branch ends at its first death so
every archived route links live states from one continuous play.

Generic filters only: the stack page ($0100-$01FF) is ignored, and so is any byte that changes on most decisions
(frame counters, random number generators), measured during the run.

The reward tracker (level, progress) is read only to choose which route to save and to log how far the search got;
it does not steer the search. The start is the env's power-on boot (the game's own start sequence).

usage: python rl/ramexplore.py --game smb --out runs/routes/generic-smb [--seconds 3600]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from actions import MULT, PARTS
from rlenv import END_NAMES, PART_NAMES, RlEnv
import slots as slotlib

RAM = 2048
HIST = 1024                    # decisions of buttons kept per console since its last saved state
CHURN_MAX = 0.9                # a byte that changes on more than this share of decisions is noise
EARLY_DEATH_STEPS = 8           # discount archive states whose trials usually end immediately
RESUME_STEPS = 32               # probe long enough to expose deaths after the initial move


def parse_change(value):
    rates = tuple(float(rate) for rate in value.split(','))
    if len(rates) not in (1, 3):
        raise argparse.ArgumentTypeError('expected one rate or three rates for direction and the two face buttons')
    return rates[0] if len(rates) == 1 else rates


def playable_resume(game, steps, levels, states, episode_limit=0):
    """Prefer the latest same-stage snapshot that survives a short held move."""
    moves = torch.arange(MULT[3], dtype=torch.int16)  # all combinations with Start and Select released
    env = RlEnv({game: len(moves)}, device='cpu', sticky=False, idle_max=0, dropout=False, level_cap=64,
                pictures=False)
    env.set_attempts(1 << 30)
    env.set_attempt_through(True)
    if episode_limit:
        env.set_episode_limit(episode_limit)
    env.set_restore_exact()
    env.set_no_render()
    w = np.zeros(env.level_cap)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    stage = np.flatnonzero(levels == levels[-1])
    i = int(stage[-1])
    best_survival, fallback = 0, None
    while True:
        slotlib.write(env, 0, [0], {key: value[i:i + 1] for key, value in states.items()})
        env.start()
        live = torch.ones(len(moves), dtype=torch.bool)
        survived = 0
        for t in range(RESUME_STEPS):
            env.actions.copy_(moves)
            env.step()
            done = env.done.bool()
            if (live & ((done & (env.info[:, 2] == 2)) | (~done & (env.level_now > levels[-1])))).any():
                return i
            live &= ~done
            if not live.any():
                break
            survived = t + 1
        if survived == RESUME_STEPS:
            return i
        if survived > best_survival:
            best_survival, fallback = survived, i
        if i == stage[0]:
            if fallback is not None:
                return fallback
            raise ValueError(f'No playable saved state for stage {levels[-1]}')
        earlier = stage[steps[stage] <= steps[i] - RESUME_STEPS]
        i = int(earlier[-1] if len(earlier) else stage[0])


def search(env, seconds, explore_steps=64, change=0.1, start_p=0.02, seed=0, log=print, on_save=None, save_every=600,
           target=1 << 30, start_level=0, native_frontier=False, on_diagnostic=None, dropout=False,
           damage_budget=None):
    N, dev, L0, cap = env.n, env.device, env.level_slots, env.level_cap
    gen = torch.Generator(device=dev).manual_seed(seed)
    w = np.zeros(cap)
    w[0] = 1.0
    env.set_level_plan(0, 1.0, w)
    env.start()
    ar = torch.arange(N, device=dev)
    # Each group tries different hold durations, with restart states shared across all groups.
    rates = (change,) if isinstance(change, (int, float)) else tuple(change)
    components = [(rate,) * 3 if isinstance(rate, (int, float)) else tuple(rate) for rate in rates]
    if not rates or len(rates) > N or not all(len(row) == 3 and all(0 <= p <= 1 for p in row) for row in components):
        raise ValueError('each group needs one or three change rates in [0, 1] and at least one console')
    change_rate = components[0] if len(rates) == 1 else torch.tensor(components, device=dev)[ar * len(rates) // N].unbind(1)
    code_base = (torch.arange(RAM, device=dev) * 256).view(1, RAM)
    cnt = torch.zeros(RAM * 256, dtype=torch.int64, device=dev)          # times each (address, value) was seen
    owner = torch.full((RAM * 256,), -1, dtype=torch.int64, device=dev)  # saved state that first showed it
    churn = torch.zeros(RAM, dtype=torch.float64, device=dev)            # share of decisions a byte changes
    fixed = torch.zeros(RAM, dtype=torch.bool, device=dev)
    fixed[0x100:0x200] = True                                            # stack page
    parent = torch.full((cap,), -1, dtype=torch.int64, device=dev)
    steps = torch.zeros(cap, dtype=torch.int64, device=dev)
    lvl = torch.full((cap,), -1, dtype=torch.int64, device=dev)
    lvl[0] = start_level
    prog = torch.full((cap,), float('nan'), dtype=torch.float32, device=dev)
    chosen = torch.zeros(cap, dtype=torch.float64, device=dev)
    restart_ends = torch.zeros((2, cap), dtype=torch.int64, device=dev) if native_frontier else None
    reasons = max(END_NAMES) + 1
    end_count = torch.zeros(2, reasons, dtype=torch.int64, device=dev)
    end_steps = torch.zeros_like(end_count)
    if damage_budget is not None:
        if not np.isfinite(damage_budget) or damage_budget < 0:
            raise ValueError('damage budget must be finite and nonnegative')
        damage_column = PART_NAMES.index('damage')
        damage = torch.zeros(N, device=dev)
        saved_damage = torch.zeros(cap, device=dev)
        over_budget = torch.zeros(N, dtype=torch.bool, device=dev)
        budget_exits = torch.zeros((), dtype=torch.int64, device=dev)
    acts = torch.zeros(cap, HIST, dtype=torch.int16, device=dev)
    alen = torch.zeros(cap, dtype=torch.int64, device=dev)
    hist = torch.zeros(N, HIST, dtype=torch.int16, device=dev)
    last = env.cur_start.long().clone()
    attempt_start = last.clone()
    since = torch.zeros(N, dtype=torch.int64, device=dev)
    age = torch.zeros(N, dtype=torch.int64, device=dev)
    pad = [torch.randint(0, k, (N,), generator=gen, device=dev) for k in (9, 3, 3)]
    prev = None

    def limits(n):
        return explore_steps * (2 ** torch.randint(0, 5, (n,), generator=gen, device=dev))
    lim = limits(N)
    used, t0, t_log, t_save, it = 0, time.time(), time.time(), time.time(), 0
    logged_used, logged_it, logged_finished, logged_duration = 0, 0, 0, 0
    goal = None

    def endings(counts, steps):
        totals = torch.stack((counts, steps), dim=1).tolist()
        return {END_NAMES[i]: dict(count=count, mean_decisions=round(total / count, 1))
                for i, (count, total) in enumerate(totals) if count}

    def endings_by_start():
        return {name: endings(end_count[i], end_steps[i]) for i, name in enumerate(('entrance', 'archive'))}

    def save_states(consoles):
        nonlocal used
        sl = L0 + used + torch.arange(consoles.numel(), device=dev)
        env.place_save(0, consoles.to(torch.int32).contiguous(), sl.to(torch.int32).contiguous())
        parent[sl] = last[consoles]
        steps[sl] = steps[last[consoles]] + since[consoles]
        lvl[sl] = env.level_now[consoles].long()
        prog[sl] = env.progress_now[consoles].float()
        if damage_budget is not None:
            saved_damage[sl] = damage[consoles]
        acts[sl] = hist[consoles]
        alen[sl] = since[consoles]
        last[consoles] = sl
        since[consoles] = 0
        used += consoles.numel()
        return sl

    def route(diagnostic=False):
        """Buttons from slot 0 to a clear or to a saved state for inspection."""
        tail = acts[0, :0]
        won = False
        if goal is None:
            n = L0 + used
            score = lvl[:n].double() * 1e3
            if diagnostic or not native_frontier:
                score += torch.nan_to_num(prog[:n].double(), nan=-1.0)
            score -= steps[:n].double() * 1e-9
            score[1:L0] = -1e18
            best = int(score.argmax())
            level = int(lvl[best])
        else:
            best, tail, level, won = goal
        chain, s = [], best
        while s >= L0:
            chain.append(s)
            s = int(parent[s])
        chain.reverse()
        buttons = torch.cat([acts[s, :int(alen[s])] for s in chain] + [tail])
        progress = float(prog[best])
        stats = dict(seconds=round(time.time() - t0, 1), decisions=it * N, cells=used, level=level,
                     won=won, goal_reached=goal is not None or start_level >= target,
                     progress=None if native_frontier and np.isnan(progress) else progress,
                     route_decisions=int(buttons.numel()),
                     active_bytes=int((~fixed & (churn <= CHURN_MAX)).sum()),
                     ends=endings(end_count.sum(0), end_steps.sum(0)), ends_by_start=endings_by_start(),
                     change_rates=rates)
        if diagnostic:
            stats['diagnostic'] = True
        if damage_budget is not None:
            stats['damage_budget'] = damage_budget
            stats['budget_exits'] = int(budget_exits)
        return buttons.cpu().numpy(), chain, steps[chain].cpu().numpy(), lvl[chain].cpu().numpy(), stats

    while start_level < target and time.time() - t0 < seconds and cap - L0 - used > 0:
        for k, size in enumerate((9, 3, 3)):
            new = torch.randint(0, size, (N,), generator=gen, device=dev)
            pad[k] = torch.where(torch.rand(N, generator=gen, device=dev) < change_rate[k], new, pad[k])
        start = ((torch.rand(N, generator=gen, device=dev) < start_p) & env.masks[:, PARTS[3][0] + 1].bool()).long()
        select = ((torch.rand(N, generator=gen, device=dev) < start_p) & env.masks[:, PARTS[4][0] + 1].bool()).long()
        direction, button_a, button_b = pad
        if dropout:
            direction, button_a, button_b = (
                part.masked_fill(env.masks[:, lo:hi].gather(1, part[:, None]).squeeze(1) == 0, 0)
                for part, (lo, hi) in zip(pad, PARTS[:3])
            )
        a = (direction + 9 * (button_a + 3 * (button_b + 3 * (start + 2 * select)))).to(torch.int16)
        env.actions.copy_(a)
        hist[ar, since.clamp(max=HIST - 1)] = a
        kill = (age >= lim) | (since >= HIST)
        if damage_budget is not None:
            kill |= over_budget
        env.kill.copy_(kill.to(torch.uint8))
        env.step()
        it += 1
        since += 1
        age += 1
        done = env.done.bool()
        ended = done.nonzero().flatten()
        reason = env.info[ended, 2].long()
        outcome = (attempt_start[ended] >= L0).long() * reasons + reason
        ones = torch.ones_like(reason)
        end_count.view(-1).index_add_(0, outcome, ones)
        end_steps.view(-1).index_add_(0, outcome, age[ended])
        if restart_ends is not None:
            slots = attempt_start[ended]
            early = ((reason == 1) | (reason == 7)) & (age[ended] <= EARLY_DEATH_STEPS)
            restart_ends[0].index_add_(0, slots, ones)
            restart_ends[1].index_add_(0, slots, early.long())
        won = done & (env.info[:, 2] == 2)
        reached = ((~done & (env.level_now >= target)) | won) & (since <= HIST)
        live = ~done & (since <= HIST)
        if damage_budget is not None:
            damage += env.parts[:, damage_column].neg().clamp_min(0)
            over_budget = damage > damage_budget
            budget_exits += (over_budget & ~done).sum()
            reached &= ~over_budget
            live &= ~over_budget
        hits = reached.nonzero().flatten()
        if hits.numel():
            i = int(hits[0])
            if bool(won[i]):
                goal = (int(last[i]), hist[i, :int(since[i])], int(env.info[i, 4]), True)
            else:
                slot = int(save_states(hits[:1])[0])
                goal = (slot, acts[0, :0], int(lvl[slot]), False)
            break
        lim = torch.where(done, limits(N), lim)
        ram = env.ram.long()                                           # [N, 2048], after this decision
        if prev is not None:
            same = live & prev[1]
            if same.any():
                ch = (ram[same] != prev[0][same]).double().mean(0)
                churn = 0.99 * churn + 0.01 * ch if it > 1 else ch
        prev = (ram, live.clone())
        active = ~fixed & (churn <= CHURN_MAX)
        codes = (ram + code_base)[:, active]                           # [N, A]
        cnt += torch.bincount(codes[live].reshape(-1), minlength=RAM * 256)
        fresh = (owner[codes] < 0) & live.view(N, 1)                   # pairs no saved state owns yet
        # A native goal needs one slot to capture its exact state. Once the archive fills,
        # keep trying branches from existing parents until the time budget expires.
        room = cap - L0 - used - int(native_frontier)
        if fresh.any() and room > 0:
            con = ar.view(N, 1).expand_as(codes)[fresh]
            pc = codes[fresh]
            keys, inv = torch.unique(pc, return_inverse=True)
            first = torch.full((keys.numel(),), N, dtype=torch.int64, device=dev).scatter_reduce_(0, inv, con, 'amin')
            cons = torch.unique(first)[:room]                          # one saved state per console
            sl = save_states(cons)
            slot_of = torch.full((N,), -1, dtype=torch.int64, device=dev)
            slot_of[cons] = sl
            got = slot_of[first] >= 0
            owner[keys[got]] = slot_of[first[got]]
        st = env.cur_start.long()
        if damage_budget is not None:
            damage[ended] = saved_damage[st[ended]]
            over_budget[ended] = False
        last = torch.where(done, st, last)
        attempt_start[ended] = st[ended]
        since[ended] = 0
        age[ended] = 0
        chosen.index_add_(0, st[ended], ones.double())
        if it % 4 == 0 and used:
            # a saved state's pull: the rarity of the pairs it owns (on bytes still judged meaningful), less the more
            # often it was already restarted from
            own = owner >= 0
            ok = own & active.repeat_interleave(256)
            nov = torch.zeros(cap, dtype=torch.float64, device=dev).index_add_(
                0, owner[ok], 1.0 / torch.sqrt(1.0 + cnt[ok].double()))
            wt = nov[:L0 + used] / torch.sqrt(1.0 + chosen[:L0 + used])
            if restart_ends is not None:
                total, deaths = restart_ends[:, :L0 + used]
                # Rare states that usually die before a short move completes still get occasional trials.
                wt *= (1.0 - deaths / (total + 8.0)).square()
            wt[0] = max(float(wt[0]), 1e-12)
            wt[1:L0] = 0
            full = np.zeros(cap)
            full[:L0 + used] = (wt / wt.sum()).cpu().numpy()
            env.set_level_plan(0, 1.0, full)
        now = time.time()
        if on_save is not None and now - t_save > save_every:
            t_save = now
            on_save(route())
        if now - t_log > 30:
            t_log = now
            n = L0 + used
            lv = int(lvl[:n].max())
            m = lvl[:n] == lv
            log(f'[ramexplore] {now - t0:.0f}s {it * N / 1e6:.1f}M decisions, {used} saved states, '
                f'{int(active.sum())} active bytes; furthest by the reward tracker: level {lv}, progress '
                f'{float(torch.nan_to_num(prog[:n][m], nan=-1).max()):.3f}; endings by start {endings_by_start()}')
            if native_frontier:
                finished = int(end_count.sum())
                duration = int(end_steps.sum())
                recent = finished - logged_finished
                if (used == logged_used and recent >= max(N, (it - logged_it) * N / 4)
                        and duration - logged_duration <= 3 * recent):
                    log('[ramexplore] Short attempts exhausted this checkpoint. Returning the current frontier.')
                    break
                logged_used, logged_it, logged_finished, logged_duration = used, it, finished, duration
    if on_diagnostic is not None and goal is None and used:
        on_diagnostic(route(diagnostic=True))
    return route()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--game', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--target', type=int, default=1 << 30, help='stop on reaching this stage index or winning')
    ap.add_argument('--envs', type=int, default=8192)
    ap.add_argument('--archive', type=int, default=60000)
    ap.add_argument('--seconds', type=float, default=3600)
    ap.add_argument('--episode-limit', type=int,
                    help='replace the waypoint stall timeout with a fixed decision limit; inherits the resumed route setting')
    ap.add_argument('--explore-steps', type=int, default=64)
    ap.add_argument('--change', type=parse_change, action='append',
                    help='one change rate or three comma-separated rates (direction, A, B); repeat for shared archive groups')
    ap.add_argument('--dropout', action='store_true', help='search with the changing controller masks used in policy play')
    ap.add_argument('--damage-budget', type=float,
                    help='limit native damage accumulated along the search path after the resume point')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', default='', help='go on from the end of this route.npz')
    ap.add_argument('--rewind-on-dead-end', action='store_true',
                    help=f'probe the resume state and rewind if every held move ends within {RESUME_STEPS} decisions')
    ap.add_argument('--native-frontier', action='store_true',
                    help='rank completed routes by native stage and prefer a shorter prefix when a clear is pending')
    ap.add_argument('--diagnostic-replay', action='store_true',
                    help='if the target is still open, save a separate replay of the furthest state by the progress tracker')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    episode_limit = a.episode_limit or 0
    if a.resume:
        with np.load(a.resume, allow_pickle=False) as r:
            previous = json.loads(str(r['meta']))
            assert previous.get('exact_restore'), 'only routes found with exact restores can be resumed'
            buttons, steps, levels = r['buttons'], r['steps'], r['levels']
            if previous.get('won') or not len(steps) or steps[-1] != len(buttons):
                raise ValueError('resume requires a live saved state at the end of the route')
            boot = {k: r[f'boot_{k}'] for k in slotlib.FIELDS}
            states = {k: r[f'state_{k}'] for k in slotlib.FIELDS}
        if a.episode_limit is None:
            episode_limit = previous.get('episode_limit', 0)
        check_restart = a.rewind_on_dead_end or previous.get('diagnostic')
        i = playable_resume(a.game, steps, levels, states, episode_limit) if check_restart else len(steps) - 1
        if i != len(steps) - 1:
            print(f'[ramexplore] rewind from {steps[-1]} to {steps[i]} decisions at stage {levels[i]}', flush=True)
        pre = dict(buttons=buttons[:steps[i]], steps=steps[:i + 1], levels=levels[:i + 1],
                   states={k: v[:i + 1] for k, v in states.items()})
        start_level = int(levels[i])

    env = RlEnv({a.game: a.envs}, device=a.device, seed=a.seed, sticky=False, idle_max=0, dropout=a.dropout,
                level_cap=64 + a.archive, level_slots=64, pictures=False)
    env.set_attempts(1 << 30, kill=True)
    env.set_attempt_through(True)
    if episode_limit:
        env.set_episode_limit(episode_limit)
    env.set_restore_exact(True)
    env.bind_ram(list(range(RAM)))
    env.set_no_render()
    env.drop_obs_buffers()
    if a.resume:
        slotlib.write(env, 0, [0], {k: v[-1:] for k, v in pre['states'].items()})
    else:
        slotlib.save_boot_entrance(env, 0)
        boot = slotlib.read(env, 0, [0])
        pre = dict(buttons=np.zeros(0, np.int16), steps=np.zeros(0, np.int64), levels=np.zeros(0, np.int64),
                   states={k: v[:0] for k, v in boot.items()})
        start_level = 0

    def save(route, final=False, filename='route.npz'):
        buttons, chain, st, lv, stats = route
        rec = slotlib.read(env, 0, chain) if len(chain) else {k: v[:0] for k, v in boot.items()}
        stats = dict(stats, game=a.game, final=final, exact_restore=True, search='ramexplore', stop_on_death=True,
                     dropout_search=a.dropout,
                     episode_limit=episode_limit,
                     resumed_from=a.resume or None, resumed_at_decision=len(pre['buttons']) if a.resume else None,
                     route_decisions=len(pre['buttons']) + len(buttons))
        np.savez_compressed(out / filename, buttons=np.concatenate([pre['buttons'], buttons]),
                            steps=np.concatenate([pre['steps'], st + len(pre['buttons'])]),
                            levels=np.concatenate([pre['levels'], lv]),
                            **{f'state_{k}': np.concatenate([pre['states'][k], v]) for k, v in rec.items()},
                            **{f'boot_{k}': v for k, v in boot.items()},
                            meta=json.dumps(dict(layout=env.level_layout(0), **stats)))
        label = 'diagnostic replay ' if stats.get('diagnostic') else ('route ' if final else 'saved so far ')
        print('[ramexplore] ' + label + json.dumps(stats), flush=True)

    inspect = (lambda r: save(r, final=True, filename='diagnostic.npz')) if a.diagnostic_replay else None
    save(search(env, a.seconds, a.explore_steps, change=a.change or [0.1], seed=a.seed, log=lambda s: print(s, flush=True), on_save=save,
                target=a.target, start_level=start_level, native_frontier=a.native_frontier, on_diagnostic=inspect,
                dropout=a.dropout, damage_budget=a.damage_budget),
         final=True)


if __name__ == '__main__':
    main()
