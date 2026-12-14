"""Winning-only expert iteration for Kage: clone the policy's own stage clears (all styles).

usage: kage_self_imitation.py RUN_TRAINING_DIR [--rounds 3] [--envs 4096] [--limit 900] [--lr 1e-4] [--epochs 2]
Run on one GPU while the training run is stopped (runtime env of rl/scripts/kage_local_start.py).

Each round: (1) the current policy plays N consoles from the run's saved starts inside stages 2-15 (entrances and
verified-route states, level_starts_kage.npy; full health), each console with style index % 8; only the action
sequences of plays that clear their stage are kept. (2) Those plays are replayed exactly (restore-exact emulator,
same actions) and the policy is trained to reproduce them, each with its own style input, streaming 32-decision
chunks (no stored frames). Unlike the route teacher, the targets are the policy's own successful behaviour.
Writes the result into every ckpt_rank*_latest.pt (originals kept as *.pt.before_si).
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

from actions import pack, unpack
from model import Policy
from rlenv import RlEnv
import slots

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
p.add_argument('--rounds', type=int, default=3)
p.add_argument('--envs', type=int, default=4096)
p.add_argument('--limit', type=int, default=900)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--epochs', type=int, default=2)
p.add_argument('--replay-envs', type=int, default=1024)
p.add_argument('--chunk', type=int, default=32)
p.add_argument('--minibatch', type=int, default=128)
p.add_argument('--per-slot', type=int, default=24, help='at most this many clears kept per start (balance)')
p.add_argument('--passes', type=int, default=4, help='gradient steps per replayed chunk (its frames are on the GPU)')
p.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th start; n > 1 writes shard_i.pt')
p.add_argument('--branch', type=int, default=0,
               help='branch-search generations: replay failed plays to shortly before their failure, play on from there')
p.add_argument('--branch-max-rate', type=float, default=0.5, help='branch only from starts clearing below this rate')
p.add_argument('--styles', default='relative', choices=('own', 'relative'),
               help='relative: fast clones the quickest clears of each start, careful the healthiest; others their own')
a = p.parse_args()

dev = torch.device('cuda')
RAM, CAP = 144, 64
WIDTH = dict(mem=19872, st=272, keys=0, target=8, frame=4, deaths=4)
ckpts = sorted(a.run.glob('ckpt_rank*_latest.pt'))
first = torch.load(ckpts[0], map_location='cpu', mmap=True, weights_only=False)
cfg = first['cfg']
model = Policy(core=cfg['core'], moods=cfg['moods'], ram=bool(cfg['ram_io'])).to(dev)
model.load_state_dict(first['model'])
del first
opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
autocast = lambda: torch.autocast('cuda', dtype=torch.bfloat16)  # noqa: E731

# the run's saved starts: slots 0..14 stage entrances, 15..63 verified-route states inside stages
arch = np.load(a.run / 'level_starts_kage.npy')
rec, o = {}, 0
for k in slots.FIELDS:
    n = CAP * WIDTH[k]
    rec[k] = arch[o:o + n].reshape(CAP, WIDTH[k]).copy()
    o += n
assert o == arch.size, 'level_starts layout changed'
ram0 = rec['mem'][:, RAM:RAM + 0x800]
slot_stage = ram0[:, 0x40].astype(int)
usable = (slot_stage >= 1) & (slot_stage < 15) & (ram0[:, 0x02] == 0) & (ram0[:, 0x6F0] >= 1)
usable[0] = False
fix = usable & (ram0[:, 0x6F0] < 16)
rec['mem'][fix, RAM + 0x6F0] = 16
use = np.flatnonzero(usable)
shard_i, shard_n = map(int, a.shard.split('/'))
use = use[shard_i::shard_n]
print(f'[si] {len(use)} starts in stages', sorted(set((slot_stage[use] + 1).tolist())), flush=True)


def make_env(n, weights, seed):
    env = RlEnv({'kage': n}, device='cuda', seed=seed, sticky=False, idle_max=0, dropout=False, level_cap=CAP)
    import ctypes
    select = env.lib.rlenv_set_emulation_lanes   # 8 lanes per console: the training run's faster setting
    select.argtypes, select.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    if select(env.h, 8):
        raise RuntimeError(env.lib.rlenv_error().decode())
    env.set_restore_exact()
    slots.write(env, 0, np.arange(CAP), rec)
    env.set_level_plan(0, 1.0, weights / weights.sum())
    env.bind_ram([0x40, 0x6F0])
    env.bind_cur_start()
    env.start()
    return env


def outcome(env, start_stage):
    """per console: +1 cleared its start's stage at this decision, -1 failed (death / other end), 0 still playing"""
    end = env.info[:, 2].long()
    done = env.done.bool()
    clear = (env.ram[:, 0].long() > start_stage) | (done & ((end == 6) | (end == 2)))
    fail = ((env.events & 4) != 0) | done
    return torch.where(clear, 1, torch.where(fail, -1, 0))


@torch.no_grad()
def play(seed, w, fails=None):
    """N consoles play from saved starts (weights w). With fails {slot: [(mood, actions, length)]} each console first
    replays a failed play of its start up to 16-128 decisions before that play's failure (deterministic emulator),
    then the policy plays on: a search that branches from where the policy actually fails."""
    env = make_env(a.envs, w, seed)
    N = a.envs
    mood = torch.arange(N, device=dev) % 8
    slot = env.cur_start.long().clone()
    pre = torch.zeros(a.limit, N, dtype=torch.int16, device=dev)
    plen = torch.zeros(N, dtype=torch.long, device=dev)
    if fails:
        rng = np.random.default_rng(seed)
        mood_h = mood.cpu().numpy()
        for i, s in enumerate(slot.cpu().numpy()):
            m, seq, n = fails[int(s)][rng.integers(len(fails[int(s)]))]
            b = max(0, n - int(rng.choice([16, 32, 64, 128])))
            pre[:b, i] = torch.from_numpy(seq[:b].astype(np.int16))
            plen[i] = b
            mood_h[i] = m
        mood = torch.as_tensor(mood_h, device=dev)
    start_stage = torch.as_tensor(slot_stage, device=dev)[slot]
    h = torch.zeros(N, model.core, device=dev)
    prev = [torch.zeros(N, dtype=torch.long, device=dev) for _ in range(5)]
    acts = torch.zeros(a.limit, N, dtype=torch.int16, device=dev)
    state = torch.zeros(N, dtype=torch.long, device=dev)   # 0 playing, 1 cleared, -1 failed
    length = torch.zeros(N, dtype=torch.long, device=dev)
    hp_end = torch.zeros(N, dtype=torch.long, device=dev)
    hp_branch = torch.full((N,), 16, dtype=torch.long, device=dev)   # health when the policy takes over
    gen = torch.Generator(device=dev).manual_seed(seed)
    for t in range(a.limit):
        with autocast():
            z = model.encode(env.obs, env.emph, env.timeline, prev, mood)
        h = model.gru(z.float(), h)
        parts, _ = model.act(h, env.masks, greedy=False, generator=gen)
        acts[t] = torch.where(t < plen, pre[t], pack(parts))
        parts = unpack(acts[t].long())
        env.actions.copy_(acts[t])
        env.step()
        prev = parts
        hp_branch = torch.where(plen == t + 1, env.ram[:, 1].long(), hp_branch)
        r = outcome(env, start_stage)
        new = (state == 0) & (r != 0)
        length[new] = t + 1
        state[new] = r[new]
        hp_end[new] = env.ram[new, 1].long()
        if not (state == 0).any():
            break
    if fails:
        st = start_stage.cpu().numpy() + 1
        won, hb = (state == 1).cpu().numpy(), hp_branch.cpu().numpy()
        print('[si] branch by stage (clears/plays, mean HP at branch: all | cleared): ' + ' '.join(
            f'S{k}:{won[st == k].sum()}/{(st == k).sum()},{hb[st == k].mean():.1f}|'
            f'{hb[(st == k) & won].mean() if won[st == k].any() else float("nan"):.1f}' for k in sorted(set(st))),
            flush=True)
    out = tuple(x.cpu().numpy() for x in (state, length, slot, mood, hp_end)) + (acts.cpu().numpy(),)
    del env
    torch.cuda.empty_cache()
    return out


def collect(round_):
    w = np.zeros(CAP)
    w[use] = 1.0
    state, length, slot, mood, hp_end, acts = play(1000 + round_, w)
    for g in range(a.branch):
        fails, wb = {}, np.zeros(CAP)
        for s in use:
            mine = np.flatnonzero(slot == s)
            if not len(mine) or (state[mine] == 1).mean() >= a.branch_max_rate:
                continue
            lost = mine[state[mine] == -1]
            if len(lost):
                fails[int(s)] = [(int(mood[i]), acts[:length[i], i], int(length[i])) for i in lost[:256]]
                wb[s] = 1.0 - (state[mine] == 1).mean()
        if not fails:
            break
        b = play(2000 + 100 * round_ + g, wb, fails)
        found = int((b[0] == 1).sum())
        print(f'[si] round {round_} branch {g}: {len(fails)} starts, {found}/{len(b[0])} branched plays cleared',
              flush=True)
        state, length, slot, mood, hp_end = (np.concatenate(x) for x in zip((state, length, slot, mood, hp_end), b[:5]))
        acts = np.concatenate([acts, b[5]], axis=1)
    wins = []
    report = {}
    k = max(1, a.per_slot // 8)
    for s in use:
        mine = np.flatnonzero(slot == s)
        won = mine[state[mine] == 1]
        report[int(s)] = (len(mine), len(won))
        if not len(won):
            continue
        for style in range(8):
            if a.styles == 'relative' and style == 0:      # fast: the quickest clears of this start (any style)
                pick = won[np.argsort(length[won], kind='stable')[:k]]
            elif a.styles == 'relative' and style == 1:    # careful: the clears that keep the most health
                pick = won[np.argsort(-hp_end[won], kind='stable')[:k]]
            else:                                          # the style's own clears
                pick = won[mood[won] == style][:k]
            for i in pick:
                wins.append((int(s), style, acts[:length[i], i].copy()))
    by_stage = {}
    for s, (n, k) in report.items():
        st = int(slot_stage[s]) + 1
        tn, tk = by_stage.get(st, (0, 0))
        by_stage[st] = (tn + n, tk + k)
    print(f'[si] round {round_} collect: clears by stage ' + ' '.join(
        f'S{st}:{k}/{n}' for st, (n, k) in sorted(by_stage.items())) + f' -> kept {len(wins)}', flush=True)
    return wins


def imitate(wins, round_):
    by_slot = {}
    for j, (s, _, _) in enumerate(wins):
        by_slot.setdefault(s, []).append(j)
    w = np.zeros(CAP)
    for s, js in by_slot.items():
        w[s] = len(js)
    for epoch in range(a.epochs):
        env = make_env(a.replay_envs, w, 5000 + 10 * round_ + epoch)
        N = a.replay_envs
        slot = env.cur_start.long().cpu().numpy()
        rng = np.random.default_rng(round_ * 100 + epoch)
        pick = [by_slot[s][rng.integers(len(by_slot[s]))] for s in slot]
        L = torch.as_tensor([len(wins[j][2]) for j in pick], device=dev)
        T = int(L.max())
        A = torch.zeros(T, N, dtype=torch.int16, device=dev)
        for i, j in enumerate(pick):
            A[:len(wins[j][2]), i] = torch.from_numpy(wins[j][2].astype(np.int16))
        mood = torch.as_tensor([wins[j][1] for j in pick], device=dev)
        start_stage = torch.as_tensor(slot_stage, device=dev)[torch.as_tensor(slot, device=dev)]
        h = torch.zeros(N, model.core, device=dev)
        prev_ids = torch.zeros(N, dtype=torch.int16, device=dev)
        mismatch = torch.zeros(N, dtype=torch.bool, device=dev)
        losses, t0 = [], time.time()
        for c0 in range(0, T, a.chunk):
            c1 = min(T, c0 + a.chunk)
            buf = dict(obs=[], emph=[], tl=[], masks=[], prev=[], act=[], valid=[])
            with torch.no_grad():
                for t in range(c0, c1):
                    buf['obs'].append(env.obs.clone())
                    buf['emph'].append(env.emph.clone())
                    buf['tl'].append(env.timeline.clone())
                    buf['masks'].append(env.masks.clone())
                    buf['prev'].append(prev_ids.clone())
                    buf['act'].append(A[t])
                    buf['valid'].append(t < L)
                    env.actions.copy_(A[t])
                    env.step()
                    prev_ids = A[t]
                    r = outcome(env, start_stage)
                    # a replayed clear must happen exactly at its recorded last decision
                    mismatch |= ((r != 0) & (t + 1 < L)) | ((t + 1 == L) & (r != 1))
            st = {k: torch.stack(v) for k, v in buf.items()}
            denom = max(1, int(st['valid'].sum()))
            for pass_ in range(a.passes):
              opt.zero_grad(set_to_none=True)
              new_h = h.clone()
              total = 0.
              for b0 in range(0, N, a.minibatch):
                  sl = slice(b0, b0 + a.minibatch)
                  tt, bb = c1 - c0, st['obs'][:, sl].shape[1]
                  with autocast():
                      z = model.encode(st['obs'][:, sl].flatten(0, 1), st['emph'][:, sl].flatten(0, 1),
                                       st['tl'][:, sl].flatten(0, 1), unpack(st['prev'][:, sl].flatten(0, 1).long()),
                                       mood=mood[sl].repeat(tt))
                  hid, hT = model.recur(z.view(tt, bb, -1), h[sl], torch.zeros(tt, bb, dtype=torch.bool, device=dev))
                  logp, _ = model.evaluate(hid.flatten(0, 1), st['masks'][:, sl].flatten(0, 1),
                                           unpack(st['act'][:, sl].flatten(0, 1).long()))
                  valid = st['valid'][:, sl].flatten(0, 1).float()
                  loss = -(logp * valid).sum() / denom
                  loss.backward()
                  total += float(loss)
                  new_h[sl] = hT.detach()
              torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
              opt.step()
            h = new_h
            losses.append(total)
        bad = float(mismatch.float().mean())
        print(f'[si] round {round_} epoch {epoch}: {T} decisions, nll/decision {np.mean(losses):.3f} '
              f'(first {losses[0]:.3f} last {losses[-1]:.3f}), replay mismatch {bad:.1%}, {time.time() - t0:.0f}s',
              flush=True)
        del env, st, buf
        torch.cuda.empty_cache()
        if bad > 0.05:
            raise RuntimeError('replays do not reproduce the recorded clears: emulator is not deterministic here')


for rnd in range(a.rounds):
    model.eval()
    wins = collect(rnd)
    if shard_n > 1:
        # Every shard clones the clears of ALL shards: two models each trained on half the stages and then averaged
        # forget each other's stages once the update is large (17:36 run: Stage 4 80% -> 3%, Stage 1 98% -> 58%).
        torch.save(wins, a.run / f'si_wins_{rnd}_{shard_i}.pt')
        names = [a.run / f'si_wins_{rnd}_{i}.pt' for i in range(shard_n)]
        while not all(f.exists() for f in names):
            time.sleep(5)
        time.sleep(5)
        wins = [w for f in names for w in torch.load(f, weights_only=False)]
        print(f'[si] round {rnd}: cloning the {len(wins)} clears of all {shard_n} shards', flush=True)
    if not wins:
        print('[si] no clears to imitate', flush=True)
        break
    model.train()
    imitate(wins, rnd)

state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
if shard_n > 1:
    torch.save(state, a.run / f'si_shard_{shard_i}.pt')
    print('[si] wrote shard', shard_i, flush=True)
    sys.exit(0)
for path in ckpts:
    s = torch.load(path, map_location='cpu', weights_only=False)
    path.rename(path.with_suffix('.pt.before_si'))
    s['model'] = state
    torch.save(s, path)
    print('[si] wrote', path, flush=True)
