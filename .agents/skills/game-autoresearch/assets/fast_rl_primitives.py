"""Reusable PyTorch FastStack primitives for high-throughput game RL.

Distilled from verified high-throughput RL loops:
  1. TF32 + BF16 autocast + cuDNN benchmark + fused Adam + CUDA-Graph step marker
  2. CUDA-Graph-safe fused masked Gumbel-Max sampling & NaN-proof entropy (zero Categorical overhead)
  3. 100% GPU-resident GAE + Tick-Aware Semi-MDP GAE for variable-duration steps
  4. Mode-covering masked Forward-KL anchoring helper
  5. Strict on-policy Double-Buffered Async CPU/GPU rollout overlap skeleton (cuda.Event handoff)
"""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def configure_torch_fast(device: torch.device) -> bool:
    """Enable TF32, cuDNN autotuning, and return whether CUDA BF16 is supported."""
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        return bool(torch.cuda.is_bf16_supported())
    return False


def make_autocast(device: torch.device, use_bf16: bool):
    if device.type == "cuda" and use_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def mark_cudagraph_step() -> None:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and hasattr(compiler, "cudagraph_mark_step_begin"):
        compiler.cudagraph_mark_step_begin()


def make_adam_fast(params, lr: float, eps: float = 1e-5, device: torch.device = torch.device("cuda")):
    if device.type == "cuda":
        try:
            return torch.optim.Adam(params, lr=lr, eps=eps, fused=True)
        except Exception:
            pass
    return torch.optim.Adam(params, lr=lr, eps=eps)


def layer_init(layer: nn.Module, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    if getattr(layer, "bias", None) is not None:
        nn.init.constant_(layer.bias, bias_const)
    return layer


def alloc_channels_last_grid(
    shape_nchw: Tuple[int, int, int, int],
    device: torch.device,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Allocate a rollout spatial buffer natively in NHWC (channels_last) to avoid hidden transposes."""
    dtype = torch.bfloat16 if (device.type == "cuda" and use_bf16) else torch.float32
    return torch.empty(shape_nchw, device=device, dtype=dtype, memory_format=torch.channels_last)


def fast_masked_sample(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused masked log_softmax + Gumbel-Max sampling (zero CPU syncs, CUDA-Graph safe)."""
    logits_f = logits.float()
    if mask is not None:
        logits_f = logits_f.masked_fill(mask < 0.5, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    if deterministic:
        act = logits_f.argmax(dim=-1)
    else:
        scaled = logits_f / max(temperature, 1e-4)
        u = torch.empty_like(scaled).uniform_(1e-6, 1.0 - 1e-6)
        gumbel = -(-u.log()).log()
        act = (scaled + gumbel).argmax(dim=-1)
    lp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, lp


def fast_masked_eval(
    logits: torch.Tensor,
    actions: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused masked log_prob + NaN-proof entropy."""
    logits_f = logits.float()
    if mask is not None:
        logits_f = logits_f.masked_fill(mask < 0.5, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    lp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs.clamp(min=-30.0)).sum(dim=-1)
    return lp, ent


def forward_kl_masked(
    ref_logits: torch.Tensor,
    cur_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mode-covering Forward KL: KL(pi_ref || pi_cur) over legal actions.

    Prefer Forward KL over reverse k3 KL when anchoring fragile long-horizon build plans.
    """
    r = ref_logits.float()
    c = cur_logits.float()
    if mask is not None:
        invalid = mask < 0.5
        r = r.masked_fill(invalid, -1e9)
        c = c.masked_fill(invalid, -1e9)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_cur = F.log_softmax(c, dim=-1)
    p_ref = log_p_ref.exp()
    kl = (p_ref * (log_p_ref.clamp(min=-30.0) - log_p_cur.clamp(min=-30.0))).sum(dim=-1)
    return kl.clamp(min=0.0)


@torch.no_grad()
def compute_gae_gpu(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fixed-discount GPU-resident GAE."""
    steps = rewards.shape[0]
    adv = torch.empty_like(rewards)
    gae = torch.zeros_like(next_value)
    gl = gamma * gae_lambda
    next_nonterm = 1.0 - next_done
    nval = next_value
    for t in range(steps - 1, -1, -1):
        delta = rewards[t] + gamma * nval * next_nonterm - values[t]
        gae = delta + gl * next_nonterm * gae
        adv[t] = gae
        next_nonterm = 1.0 - dones[t]
        nval = values[t]
    return adv, adv + values


@torch.no_grad()
def compute_gae_tick_aware_gpu(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    dt_ticks: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma_per_ref_dt: float = 0.995,
    ref_dt_ticks: float = 12000.0,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Semi-MDP tick-aware GPU GAE for variable-duration steps.

    Essential whenever 0-tick planning actions share a rollout with multi-tick skips:
    0-tick actions receive gamma_t = 1.0 (zero spurious discounting).
    """
    steps = rewards.shape[0]
    adv = torch.empty_like(rewards)
    gae = torch.zeros_like(next_value)
    next_nonterm = 1.0 - next_done
    nval = next_value
    gamma_t_all = torch.pow(gamma_per_ref_dt, dt_ticks.float() / max(ref_dt_ticks, 1.0))
    for t in range(steps - 1, -1, -1):
        gt = gamma_t_all[t]
        delta = rewards[t] + gt * nval * next_nonterm - values[t]
        gae = delta + gt * gae_lambda * next_nonterm * gae
        adv[t] = gae
        next_nonterm = 1.0 - dones[t]
        nval = values[t]
    return adv, adv + values


class AsyncDoubleBuffer:
    """Strict on-policy double-buffered CPU/GPU rollout overlap helper.

    Splits N envs into two slots (0 and 1). While the main thread runs GPU inference
    on slot (1 - s), a single background thread waits on a CUDA event and runs the
    GIL-releasing native simulator step for slot s on all CPU cores.
    """

    def __init__(self, step_fn: Callable[[int], Any], use_cuda: bool = True):
        self._step_fn = step_fn
        self._use_cuda = use_cuda and torch.cuda.is_available()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: list[Optional[Future]] = [None, None]
        self._events = [
            torch.cuda.Event() if self._use_cuda else None,
            torch.cuda.Event() if self._use_cuda else None,
        ]

    def submit(self, slot: int) -> None:
        ev = self._events[slot]
        if ev is not None:
            ev.record()

        def _worker() -> Any:
            if ev is not None:
                ev.synchronize()
            return self._step_fn(slot)

        self._pending[slot] = self._pool.submit(_worker)

    def finish(self, slot: int) -> Any:
        fut = self._pending[slot]
        self._pending[slot] = None
        if fut is None:
            return None
        return fut.result()

    def close(self) -> None:
        for s in (0, 1):
            if self._pending[s] is not None:
                self._pending[s].result()
                self._pending[s] = None
        self._pool.shutdown(wait=True)
