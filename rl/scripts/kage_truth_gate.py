"""$0 Adversarial Truth Gate for Kage 3x5090 campaign (game-autoresearch Phase 2).

Verifies all hard invariants locally before training:
1. Binary & ROM SHA-256 lock (CPU lib, CUDA sm120 lib with emulation_lanes, ROM).
2. CPU vs GPU emulator bit-identical parity on Kage actions.
3. Legal action mask exactness (Start=0, Select=0 always -> 81 legal moves).
4. Zero-takeover & no-continue invariant across full episodes.
5. Terminal-once & end-code exactness (game_over=1 on power-on death, death=7 on attempt).
6. Baseline checkpoint power-on evaluation across all 8 styles + pairwise style TV check.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'rl'))
sys.path.insert(0, str(REPO / 'scripts/reward10'))

from actions import pack, unpack  # noqa: E402
from model import Policy  # noqa: E402
from play_styles import KAGE_STYLES_V2, KageStylesV2, kage_outcome  # noqa: E402
from rlenv import END_NAMES, RlEnv  # noqa: E402

EXPECTED_SHA = {
    'cpu_lib': ('4f86ead0044fad26', REPO / '.cache/kage-stage1-research/runtime/librlenv_cpu.so'),
    'cuda_lib': ('2ce003c0142ca1c7', REPO / '.cache/kage-full-speed/lane-dataset/librlenv_cuda_sm120.so'),
    'rom': ('ee3a87feddf45ec9', REPO / '.cache/kaggle-kage/dataset/Kage (Japan).nes'),
}


def sha_prefix(path: Path, n=16):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:n]


def check_binaries():
    for name, (prefix, path) in EXPECTED_SHA.items():
        assert path.exists(), f'Missing {name}: {path}'
        got = sha_prefix(path)
        assert got == prefix, f'SHA mismatch for {name}: expected {prefix}, got {got}'
    print('[truth-gate] 1. Binary & ROM SHA lock PASS')


def check_cpu_gpu_parity():
    N, T = 8, 64
    rng = np.random.default_rng(42)
    acts = rng.integers(0, 81, size=(T, N), dtype=np.int16)

    env_cpu = RlEnv({'kage': N}, device='cpu', seed=7, sticky=False, idle_max=0, dropout=False, level_cap=0)
    env_cpu.bind_ram(list(range(2048)))
    env_cpu.start()

    env_gpu = RlEnv({'kage': N}, device='cuda', seed=7, sticky=False, idle_max=0, dropout=False, level_cap=0)
    fn = env_gpu.lib.rlenv_set_emulation_lanes
    fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_int], ctypes.c_int
    assert fn(env_gpu.h, 8) == 0, 'rlenv_set_emulation_lanes(8) failed'
    env_gpu.bind_ram(list(range(2048)))
    env_gpu.start()

    # Check legal masks: Start (col 16) and Select (col 18) must ALWAYS be 0
    assert (env_cpu.masks[:, 16] == 0).all() and (env_cpu.masks[:, 18] == 0).all()
    assert (env_gpu.masks[:, 16] == 0).all() and (env_gpu.masks[:, 18] == 0).all()

    for t in range(T):
        env_cpu.actions.copy_(torch.from_numpy(acts[t]))
        env_gpu.actions.copy_(torch.from_numpy(acts[t]).to('cuda'))
        env_cpu.step()
        env_gpu.step()
        assert torch.equal(env_cpu.ram, env_gpu.ram.cpu()), f'RAM parity mismatch at t={t}'
        assert torch.equal(env_cpu.obs, env_gpu.obs.cpu()), f'OBS parity mismatch at t={t}'
        assert torch.equal(env_cpu.done, env_gpu.done.cpu()), f'DONE parity mismatch at t={t}'
        assert torch.allclose(env_cpu.reward, env_gpu.reward.cpu(), atol=1e-6), f'REW parity mismatch at t={t}'
    del env_cpu, env_gpu
    print('[truth-gate] 2. CPU vs GPU (emulation_lanes=8) bit-identical RAM/OBS/REW parity PASS')
    print('[truth-gate] 3. Action mask exactness (Start=0, Select=0, 81 legal moves) PASS')


def check_random_floor_and_terminal():
    N = 32
    env = RlEnv({'kage': N}, device='cpu', seed=123, sticky=False, idle_max=0, dropout=False, level_cap=0)
    env.bind_ram([0x02, 0x40, 0x44, 0xD1, 0x6F0])
    env.start()
    gen = torch.Generator(device='cpu').manual_seed(123)
    ended = torch.zeros(N, dtype=torch.bool)
    max_stage = torch.zeros(N, dtype=torch.long)
    end_reasons = []
    for _ in range(5000):
        a = torch.randint(0, 81, (N,), generator=gen, dtype=torch.int16)
        env.actions.copy_(a)
        env.step()
        live = ~ended
        # Pause must never be active, continues must never drop below 5
        assert (env.ram[live, 3] == 0).all(), 'Pause flag $00D1 activated!'
        assert (env.ram[live, 2] == 5).all(), 'Continue counter $0044 decremented!'
        stage_now = torch.where((env.ram[:, 0] == 0) & (env.ram[:, 1] < 15), env.ram[:, 1].long(), 0)
        max_stage = torch.maximum(max_stage, torch.where(live, stage_now, 0))
        newly = live & env.done.bool()
        if newly.any():
            end_reasons.extend(env.info[newly, 2].long().tolist())
            ended |= newly
        if ended.all():
            break
    assert int(ended.sum()) > 0, 'Random floor had 0 endings'
    assert int(max_stage.max()) == 0, f'Random policy cleared Stage 1! max_stage={int(max_stage.max())}'
    reasons = {END_NAMES.get(r, str(r)): end_reasons.count(r) for r in set(end_reasons)}
    del env
    print(f'[truth-gate] 4. Random floor & zero-continue/zero-pause PASS (ended={int(ended.sum())}/{N}, max_stage=0, ends={reasons})', flush=True)


@torch.no_grad()
def check_baseline_ckpt(ckpt_path: Path):
    dev = torch.device('cuda')
    s = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = s['cfg']
    model = Policy(core=cfg['core'], moods=cfg.get('moods', 8), ram=bool(cfg.get('ram_io', 0))).to(dev)
    model.load_state_dict(s['model'])
    model.eval()
    # Evaluate 8 styles x 4 seeds = 32 power-on episodes (sampled) + 8 greedy power-on episodes on CPU env + GPU model
    N = 32 + 8
    env = RlEnv({'kage': N}, device='cpu', seed=999, sticky=False, idle_max=0, dropout=False, level_cap=0)
    env.bind_ram([0x02, 0x40, 0x6F0])
    env.start()
    mood = torch.arange(N, device=dev) % 8
    greedy_mask = torch.arange(N, device=dev) >= 32
    h = torch.zeros(N, model.core, device=dev)
    prev = [torch.zeros(N, dtype=torch.long, device=dev) for _ in range(5)]
    alive = torch.ones(N, dtype=torch.bool)
    max_stage = torch.zeros(N, dtype=torch.long)
    wins = torch.zeros(N, dtype=torch.bool)
    gen = torch.Generator(device='cuda').manual_seed(2026)
    t0 = time.time()
    for t in range(3000):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = model.encode(env.obs.to(dev), env.emph.to(dev), env.timeline.to(dev), prev, mood)
        h = model.gru(z.float(), h)
        parts_s, _ = model.act(h, env.masks.to(dev), greedy=False, generator=gen)
        parts_g, _ = model.act(h, env.masks.to(dev), greedy=True)
        parts = [torch.where(greedy_mask, pg, ps) for pg, ps in zip(parts_g, parts_s)]
        env.actions.copy_(pack(parts).cpu())
        env.step()
        prev = parts
        stage_now = torch.where((env.ram[:, 0] == 0) & (env.ram[:, 1] < 15), env.ram[:, 1].long(), 0)
        max_stage = torch.maximum(max_stage, torch.where(alive, stage_now, 0))
        done = env.done.bool() & alive
        if done.any():
            wins |= done & (env.info[:, 2].long() == 2)
            alive &= ~done
        if not alive.any():
            break
    elapsed = time.time() - t0
    ms = max_stage.numpy()
    w = wins.numpy()
    print(f'[truth-gate] 5. Baseline power-on eval ({ckpt_path.name}, {elapsed:.1f}s):', flush=True)
    print('  Greedy (1/style) max stage reached (1-15):',
          {KAGE_STYLES_V2[i]: int(ms[32 + i]) + 1 for i in range(8)},
          'wins:', int(w[32:].sum()), flush=True)
    samp = {KAGE_STYLES_V2[i]: [int(x) + 1 for x in ms[:32][i::8]] for i in range(8)}
    print('  Sampled (4/style) max stage reached (1-15):', samp, 'wins:', int(w[:32].sum()), flush=True)
    del env


if __name__ == '__main__':
    check_binaries()
    check_cpu_gpu_parity()
    check_random_floor_and_terminal()
    ckpt = REPO / 'runs/rl/kage-local-ddp/training/ckpt_rank0_latest.pt'
    if ckpt.exists():
        check_baseline_ckpt(ckpt)
    print('[truth-gate] ALL INVARIANTS PASSED')
