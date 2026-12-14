#!/usr/bin/env python3
"""Analyze RL training-loop bottlenecks using Amdahl's Law before scaling compute.

Takes wall-clock timing buckets from a 2-minute micro-benchmark and reports:
  - End-to-end $/1M steps
  - Dominant bottleneck class
  - Theoretical Amdahl ceiling for optimizing each layer
  - Concrete ranked optimization recommendations
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List


def analyze(
    pure_sim_sps: float,
    ppo_sps: float,
    sim_wait_sec: float,
    gpu_upd_sec: float,
    eval_sec: float,
    steps: float,
    hourly_usd: float,
    total_wall_sec: float | None = None,
) -> Dict[str, Any]:
    if ppo_sps <= 0 or steps <= 0:
        raise ValueError("ppo_sps and steps must be > 0")

    wall = total_wall_sec if total_wall_sec is not None else (steps / ppo_sps)
    other_sec = max(0.0, wall - (sim_wait_sec + gpu_upd_sec + eval_sec))

    sim_pct = 100.0 * sim_wait_sec / wall
    upd_pct = 100.0 * gpu_upd_sec / wall
    eval_pct = 100.0 * eval_sec / wall
    other_pct = 100.0 * other_sec / wall

    sim_to_ppo_ratio = pure_sim_sps / ppo_sps if pure_sim_sps > 0 else 0.0
    usd_per_million = (hourly_usd / 3600.0) * (1_000_000.0 / ppo_sps) if hourly_usd > 0 else 0.0

    def amdahls_ceiling(frac: float) -> float:
        return round(1.0 / max(1e-6, 1.0 - frac), 2)

    actions: List[str] = []
    if eval_pct >= 20.0:
        bottleneck = "EVAL_BLOCKING_BOUND"
        actions.append(
            f"Decouple blocking evals ({eval_pct:.1f}% of wall time): lower eval cadence, "
            "use compiled inference, or offload evals to cheap Modal CPU workers."
        )
    elif other_pct >= 30.0 or (sim_to_ppo_ratio >= 8.0 and upd_pct < 45.0):
        bottleneck = "PYTHON_PYTORCH_OVERHEAD_BOUND"
        actions.extend([
            "Apply FastStack BEFORE scaling up GPUs: enable BF16 + TF32 + channels_last NHWC.",
            "Replace torch.distributions.Categorical with fused log_softmax + CUDA-Graph-safe Gumbel-Max.",
            "Split torch.compile: reduce-overhead for rollout inference, default for PPO update + fused Adam.",
            "Use pin_memory=True C-ABI buffers + GPU-resident GAE/randperm + zero per-step .item() syncs.",
        ])
    elif sim_pct >= 55.0:
        bottleneck = "CPU_SIM_BOUND"
        actions.extend([
            f"Do NOT upgrade to a bigger single GPU ({sim_pct:.1f}% is CPU sim wait — H100 would sit idle).",
            "Overlap remaining sim latency with AsyncDoubleBuffer (2 env halves, GIL released, cuda.Event handoff).",
            "Profile simulator hot paths (discrete-event jump scheduling, SoA caches, CoW snapshots, FastPool width).",
            "Increase Modal vCPUs (up to 64c) or scale horizontally across multiple Modal L40S containers.",
        ])
    elif upd_pct >= 55.0:
        bottleneck = "GPU_UPDATE_BOUND"
        actions.extend([
            f"Training is GPU-update bound ({upd_pct:.1f}%): compare Modal L40S (864 GB/s) vs H100 (3.35 TB/s) on $/1M steps.",
            "Switch broadcast-concat spatial encoders to FiLM conditioning (~4x fewer Conv2d FLOPs).",
            "Check update_epochs and minibatch_size so GPU stays compute-bound rather than launch-bound.",
        ])
    else:
        bottleneck = "BALANCED"
        actions.extend([
            "CPU sim and GPU update are well balanced.",
            "Add AsyncDoubleBuffer (if not already enabled) to overlap sim_wait with rollout/update.",
            "Compare $/1M steps between Modal L40S and H100 on a 2-minute steady-state run before scaling.",
        ])

    return {
        "bottleneck": bottleneck,
        "ppo_sps": round(ppo_sps, 1),
        "pure_sim_sps": round(pure_sim_sps, 1),
        "sim_to_ppo_ratio": round(sim_to_ppo_ratio, 2),
        "usd_per_1m_steps": round(usd_per_million, 4),
        "wall_sec": round(wall, 2),
        "shares_pct": {
            "sim_wait": round(sim_pct, 1),
            "gpu_update": round(upd_pct, 1),
            "eval": round(eval_pct, 1),
            "rollout_infer_and_python_overhead": round(other_pct, 1),
        },
        "amdahl_max_speedup_if_eliminated": {
            "sim_wait": amdahls_ceiling(sim_pct / 100.0),
            "gpu_update": amdahls_ceiling(upd_pct / 100.0),
            "eval": amdahls_ceiling(eval_pct / 100.0),
            "rollout_infer_and_python_overhead": amdahls_ceiling(other_pct / 100.0),
        },
        "recommended_next_actions": actions,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose RL training-loop bottlenecks via Amdahl's Law")
    parser.add_argument("--pure-sim-sps", type=float, required=True)
    parser.add_argument("--ppo-sps", type=float, required=True)
    parser.add_argument("--sim-wait-sec", type=float, required=True)
    parser.add_argument("--gpu-upd-sec", type=float, required=True)
    parser.add_argument("--eval-sec", type=float, default=0.0)
    parser.add_argument("--steps", type=float, required=True)
    parser.add_argument("--hourly-usd", type=float, default=0.0)
    parser.add_argument("--total-wall-sec", type=float, default=None)
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    report = analyze(
        pure_sim_sps=args.pure_sim_sps,
        ppo_sps=args.ppo_sps,
        sim_wait_sec=args.sim_wait_sec,
        gpu_upd_sec=args.gpu_upd_sec,
        eval_sec=args.eval_sec,
        steps=args.steps,
        hourly_usd=args.hourly_usd,
        total_wall_sec=args.total_wall_sec,
    )

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(f"Bottleneck:        {report['bottleneck']}")
    print(f"Throughput:        {report['ppo_sps']:,.1f} PPO SPS (pure sim: {report['pure_sim_sps']:,.1f}, ratio {report['sim_to_ppo_ratio']}x)")
    if args.hourly_usd > 0:
        print(f"Cost Efficiency:   ${report['usd_per_1m_steps']:.4f} / 1M steps")
    s = report["shares_pct"]
    a = report["amdahl_max_speedup_if_eliminated"]
    print(
        f"Wall-Time Split:   sim={s['sim_wait']}% (max {a['sim_wait']}x) | "
        f"gpu_upd={s['gpu_update']}% (max {a['gpu_update']}x) | "
        f"eval={s['eval']}% (max {a['eval']}x) | "
        f"infer/py={s['rollout_infer_and_python_overhead']}% (max {a['rollout_infer_and_python_overhead']}x)"
    )
    print("Next Actions:")
    for i, act in enumerate(report["recommended_next_actions"], 1):
        print(f"  {i}. {act}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
