#!/usr/bin/env python3
"""Initialize a clean, publish-safe game-autoresearch workspace.

Supports:
  - --mode decompile:   5-crate clean-room Rust simulator + live oracle scaffold
  - --mode wrap:        assess & wrap an existing web (JS/TS/WASM) or open-source native game
  - --mode byog:        bring-your-own-environment wrapper + fast-stack training scaffold
  - --loop-mode:        campaign (multi-phase NOTES.md) or git-ratchet (single-file results.tsv)
"""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,39}$")


def validate_name(name: str) -> str:
    if not NAME_RE.fullmatch(name):
        raise SystemExit(
            f"Invalid --name {name!r}: must start with a letter and contain only [a-zA-Z0-9_-] (max 40 chars)."
        )
    return name


def write_text(path: Path, content: str, force: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        return
    path.write_text(content, encoding="utf-8")


def build_gitignore() -> str:
    return """# Clean-room IP hygiene: NEVER commit decompiled game source, binaries, or extracted assets.
.game_data/
reference/bin/
reference/obj/
*.rws
*.wld
*.plr
*.dll
*.exe

# Local secrets, cloud state, and private evaluation seeds
.env
.env.*
*.key
private_eval_seeds/

# Build & training artifacts
target/
__pycache__/
*.pyc
.venv*/
runs/
checkpoints/
results.tsv
*.pt
*.npz
"""


def build_notes(name: str, mode: str, loop_mode: str, goal_type: str) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"""# Autoresearch Lab Notebook — {name}

- Created: `{now}`
- Environment mode: `{mode}`
- Outer loop mode: `{loop_mode}`
- Goal type: `{goal_type}`
- Cloud compute default: Modal (`L40S` / `H100`)

> Keep this file concise and current. It survives context compaction and multi-step restarts.

## Current Contract & Endpoints
- Primary objective:
- Composite pass/fail gates (validation seeds, truncation == 0%, anti-cheese):
- Seed partitions: `train` / `validation` / `locked_test` (see `configs/train.json`)
- Budget / safety ceiling: see `budget_ledger.json`

## Baseline & Modal L40S/H100 Throughput Measurements (Phase 1–3)
- Native / real game baseline TPS:
- Pure sim SPS (local / Modal CPU):
- Modal `L40S` end-to-end SPS & `$/1M steps`:
- Modal `H100` end-to-end SPS & `$/1M steps`:
- Timing split (`sim_wait%` / `gpu_upd%` / `eval%` / `python_overhead%`):

## Experiment Log

| Run ID | Hypothesis | Changes | GPU | Cost ($) | Val Metric (det / stoch) | Replay Audit | Decision |
|---|---|---|---|---:|---|---|---|
| `smoke0` | Verify $0 dry-run + export + browser viewer | Initial scaffold | local | 0.00 | TBD | TBD | pending |
"""


def build_instructions(name: str, mode: str, loop_mode: str, goal_type: str, adapter: str) -> str:
    return f"""# Game Autoresearch Contract — {name}

- **Environment mode:** `{mode}`
- **Outer loop mode:** `{loop_mode}`
- **Stopping rule:** `{goal_type}` (enforced by `budget_ledger.json`)
- **Cloud compute default:** Modal (`L40S` and `H100`; run detached, persist checkpoints to Modal Volume)
- **Model adapter:** `{adapter}`

## Mandatory Gates
1. **Onboarding Deep Code & Rules Scan (`GAME_ONTOLOGY.md`):** Before writing RL rewards/masks/trainers, run 5 parallel read-only Archaeologist subagents (Rules/Horizon/Maps, Economy/Ceilings, Core Human Loop & 100% Action Inventory, Server Side-Effects & AI Cheats, Traces & Interface Traps) and synthesize into `GAME_ONTOLOGY.md`.
2. **Assess before rewriting:** If targeting an existing web or native game, measure headless throughput first. Never start a parallel Rust rewrite until `GAME_ONTOLOGY.md` and `tests/truth_gate.py` are frozen AND profiling proves raw sim SPS is the sole bottleneck.
3. **Pre-Flight Adversarial Truth Gate (`tests/truth_gate.py`):** Must pass at `$0` locally before any `>$10` GPU spend (Milestone Reachability, Zero-Takeover `0%`, Opponent `ZERO_CHEAT`, `Random < Fair AI` Floor, Terminal-Once & `alive_mask`, Binary + Obs-Schema SHA Lock).
4. **Parallel Visual Verifier + Continuous Behavior Runner:** Build the 100%-original-asset local HTML5 replay verifier in parallel AND run `scripts/behavior_runner.py` (4-table forensics + single-seat microscope) at every milestone (Post-BC, 15-min RL stop-loss, ablations, SOTA).
5. **Optimizer & Trace Router:** Run a 2-minute Modal `L40S` vs `H100` `$/1M steps` micro-benchmark BEFORE long runs. Take the Imitation Learning shortcut when traces exist; for zero-trace long-horizon games, test hypotheses cheaply via surgical overrides, fix env/reward bugs directly, unbury dead single verbs via surgical logit reset, use minimal kickstart BC only for true sparse cliffs, and drop KL tethers (`kl -> 0`) into Outcome RL + PFSP + Exploiters.
6. **Fresh-Context Truth & Behavior Checker Agent:** Invoke an independent read-only `BehaviorChecker` subagent armed with `GAME_ONTOLOGY.md` + Behavior Runner outputs before any `>$50` launch and before declaring SOTA. Keep Train / Validation / Locked Final Test seeds disjoint, stratify metrics by map/mode queue, and keep `NOTES.md` + `RESEARCH_STATE.json` synced.
7. **Clean-room IP hygiene:** Never commit `.game_data/`, decompiled game source, game binaries, extracted sprites, credentials, or private evaluation seeds.
"""


def build_game_ontology(name: str) -> str:
    return f"""# Game Ontology & Core Human Loop — {name}

> Synthesize this file immediately after onboarding/decompilation via 5 parallel read-only Archaeologist subagents (with exact `file:line` citations) BEFORE writing RL rewards, masks, or trainers.

## 1. Rules, True Horizon & Map/Mode Matrix
- True episode horizon (`T_end`):
- Phase / FSM transitions & sudden-death timers:
- Exact win / loss / tie-break & scoring formulas:
- Map / queue / ruleset matrix (include starting-state differences & whether map conditioning is needed):

## 2. Economy, Progression & Theoretical Ceilings
- Core resources, generation rates, and scarce sinks:
- Progression / tech-tree prerequisites:
- Theoretical per-map ceilings (e.g., max upgrades, mines, structures, units):

## 3. Core Human Loop & 100% Legal Action Inventory
- Early / Mid / Late intuitive human core loop:
- Human pro meta priors & "obviously sensible" vs. "obviously broken" play:
- Strategic RL actions:
- Zero-downside auto-housekeeping actions:
- Explicitly disabled / masked actions (voluntary quit, surrender, chat):

## 4. Server Side-Effects, Takeover Paths & Built-In AI Cheats
- Code paths for bot takeover, AFK/disconnect kick, auto-play, surrender/quit, and grace/protection timers:
- Built-in opponent AI cheats (resource grants, speed multipliers, wipeout immunity, loadout asymmetry) & exact `ZERO_CHEAT` switches:

## 5. Trace Availability & Interface Traps
- **Trace Verdict:** (`traces_available` | `zero_trace_short` | `zero_trace_long_horizon`) + source/collection plan:
- Potential action-conflation, observation-aliasing, or step-boundary cooldown traps:
"""


def build_truth_gate_stub(name: str) -> str:
    return f'''#!/usr/bin/env python3
"""Pre-Flight Adversarial Truth Gate for {name} ($0 local blocker before >$10 GPU spend).

Implement all 6 mandatory invariants grounded in GAME_ONTOLOGY.md:
  1. Milestone Reachability Probe (1 RL seat reaches every core milestone using ONLY legal RL ops)
  2. Zero-Takeover Invariant (0.0% bot takeover / AFK kickout / voluntary quit across full 0 -> T_end)
  3. Opponent Fairness (ZERO_CHEAT verified strictly on opponent AI, preserving symmetric neutral NPCs)
  4. Random-Floor Sanity Alarm (Random must lose decisively to Fair Built-in AI on full-horizon eval)
  5. Terminal-Once & Mask Exactness (terminal reward fires <= 1, alive_mask == 0 for dead seats, action_ok ~ 100%)
  6. Engine Binary & Obs-Schema SHA Lock (abort immediately if training/eval binaries drift)
"""

from __future__ import annotations

import sys


def main() -> int:
    print("TODO: Implement all 6 Stage-1 Truth Gate checks before launching cloud GPU runs.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_behavior_runner_stub(name: str) -> str:
    return f'''#!/usr/bin/env python3
"""Continuous Behavior Runner for {name} (run after every ablation, Post-BC, 15m RL stop-loss, and SOTA).

Must emit the 4-Table Behavioral Forensics Report + optional single-seat microscope trace:
  1. Execution & Invariant Health (action_ok%, takeover_rate == 0%, truncation%, override fire counts)
  2. Top Resource Drains by Verb (catch silent currency/action-budget leaks)
  3. Milestone Attainment vs. Ceiling + Verb/Logit Census (catch buried logits < -12 & spammed verbs)
  4. Stratified Per-Map / Per-Mode Scorecard (never hide a ruleset collapse in an average)
"""

from __future__ import annotations


def main() -> int:
    print("Implement 4-table behavioral forensics + single-seat microscope trace grounded in GAME_ONTOLOGY.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_program_md(name: str) -> str:
    return f"""# Autonomous Git-Ratchet Program — {name}

- Read-only: `simulator/`, `configs/train.json` (seed splits & eval contract), `budget_ledger.json`.
- Mutable target: `training/train.py` (keep diffs focused and auditable).
- Timebox: fixed short runs on Modal (`L40S` or `H100`, whichever won the `$/1M steps` bench).
- Work exclusively on a dedicated `research/<tag>` branch (never on `main`).
- After each run:
  1. Redirect full logs to `runs/<run_id>.log` (do not flood context).
  2. Append `(commit, val_metric, cost_usd, status, description)` to `results.tsv`.
  3. Keep the commit if validation improves (or if a simplification deletes complexity with neutral metric); on regressions, verify you are on the `research/<tag>` branch and that `HEAD` is your experiment commit before reverting (`git revert --no-edit HEAD` or `git reset --hard HEAD~1`).
  4. Stop automatically when `budget_ledger.py check` exits non-zero.
"""


def build_modal_bench(name: str) -> str:
    slug = name.replace("_", "-").lower()
    return f'''"""2-minute Modal L40S vs H100 throughput comparison & $/1M steps benchmark.

Modal image layer rule: compile native Rust/C++ bindings BEFORE copying frequently
edited Python training scripts so trainer tweaks never invalidate the build cache.
Launch long runs detached: `modal run --detach modal_bench.py`.
"""

from __future__ import annotations

import time
import modal

APP_NAME = "{slug}-autoresearch"
VOL_NAME = "{slug}-checkpoints"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy")
    # Copy native sim sources & compile here BEFORE adding training/ scripts.
    .add_local_dir("training", "/app/training")
    .add_local_dir("configs", "/app/configs")
)


def _run_bench(tier: str, hourly_usd: float, steps: int = 200_000) -> dict:
    import torch

    t0 = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    # Replace with a real 2-minute steady-state rollout + update benchmark (excluding compile warmup).
    wall_sec = max(1e-3, time.perf_counter() - t0)
    return {{
        "tier": tier,
        "gpu": gpu_name,
        "steps": steps,
        "hourly_usd": hourly_usd,
        "wall_sec": round(wall_sec, 3),
        "note": "Wire real pure_sim_sps, ppo_sps, sim_wait_sec, gpu_upd_sec, and eval_sec here.",
    }}


@app.function(image=image, gpu="L40S", cpu=16, memory=32768, volumes={{"/vol": vol}}, timeout=900)
def bench_l40s(steps: int = 200_000) -> dict:
    return _run_bench("L40S+16c", hourly_usd=3.50, steps=steps)


@app.function(image=image, gpu="H100", cpu=32, memory=65536, volumes={{"/vol": vol}}, timeout=900)
def bench_h100(steps: int = 200_000) -> dict:
    return _run_bench("H100+32c", hourly_usd=5.50, steps=steps)


@app.local_entrypoint()
def main(steps: int = 200_000):
    f_l40s = bench_l40s.spawn(steps=steps)
    f_h100 = bench_h100.spawn(steps=steps)
    print("L40S:", f_l40s.get())
    print("H100:", f_h100.get())
'''


def build_cargo_workspace(name: str) -> Dict[str, str]:
    slug = name.replace("_", "-").lower()
    crate_id = slug.replace("-", "_")
    files: Dict[str, str] = {}
    files["Cargo.toml"] = f"""[workspace]
resolver = "2"
members = [
    "crates/{slug}-defs",
    "crates/{slug}-sim",
    "crates/{slug}-env",
    "crates/{slug}-py",
    "crates/{slug}-viewer",
]

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
panic = "abort"
"""
    for suffix, desc in [
        ("defs", "Baked dense u16 static game definitions"),
        ("sim", "Pure deterministic headless core simulation"),
        ("env", "Vectorized RL env, CoW snapshots, FastPool, scripted teachers"),
        ("py", "Zero-JSON C-ABI bindings writing into pinned host buffers"),
        ("viewer", "Lightweight local HTTP visual replay verifier server"),
    ]:
        crate_type = '\n[lib]\ncrate-type = ["cdylib", "rlib"]\n' if suffix == "py" else ""
        files[f"crates/{slug}-{suffix}/Cargo.toml"] = f"""[package]
name = "{slug}-{suffix}"
version = "0.1.0"
edition = "2021"
description = "{desc}"
{crate_type}
[dependencies]
"""
        files[f"crates/{slug}-{suffix}/src/lib.rs"] = (
            f"//! {desc} for `{crate_id}`.\n\n"
            "pub fn invariant_smoke() -> bool {\n    true\n}\n\n"
            "#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n"
            "    fn smoke() { assert!(invariant_smoke()); }\n}\n"
        )
    files["reference/README.md"] = (
        f"# Live Game Differential Oracle ({name})\n\n"
        "Place your local muted headless oracle harness here (e.g. `Bridge.cs` or server runner).\n"
        "Store raw decompiled files and local game data strictly in gitignored `.game_data/`.\n"
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="Scaffold a game-autoresearch workspace")
    parser.add_argument("--dir", required=True, help="Target project directory")
    parser.add_argument("--name", required=True, help="Short project/game slug (e.g. mygame)")
    parser.add_argument("--mode", choices=("decompile", "wrap", "byog"), default="decompile")
    parser.add_argument("--loop-mode", choices=("campaign", "git-ratchet"), default="campaign")
    parser.add_argument("--goal-type", choices=("budget", "target"), default="budget")
    parser.add_argument("--adapter", default="local-interactive")
    parser.add_argument("--max-usd", type=float, default=25.0)
    parser.add_argument("--max-wall-hours", type=float, default=4.0)
    parser.add_argument("--target-metric", default="val_win_rate")
    parser.add_argument("--target-value", type=float, default=0.80)
    parser.add_argument("--force", action="store_true", help="Overwrite existing scaffold files")
    args = parser.parse_args()
    args.name = validate_name(args.name)
    safe_title = html.escape(args.name, quote=True)

    root = Path(args.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    write_text(root / ".gitignore", build_gitignore(), args.force)
    write_text(
        root / "instructions.md",
        build_instructions(args.name, args.mode, args.loop_mode, args.goal_type, args.adapter),
        args.force,
    )
    write_text(root / "NOTES.md", build_notes(args.name, args.mode, args.loop_mode, args.goal_type), args.force)
    write_text(root / "GAME_ONTOLOGY.md", build_game_ontology(args.name), args.force)
    write_text(root / "game_rules/README.md", f"# {args.name} Rules\n\nDocument canonical mechanics, action space, and invariants here (synthesized in `../GAME_ONTOLOGY.md`).\n", args.force)

    research_state = {
        "project": args.name,
        "engine_git_sha": None,
        "obs_schema_hash": None,
        "trace_regime": "unknown",
        "truth_gate_passed": False,
        "active_jobs": [],
        "verified_sota_by_queue": {},
        "open_hypotheses": [],
    }
    write_text(root / "RESEARCH_STATE.json", json.dumps(research_state, indent=2) + "\n", args.force)
    write_text(root / "tests/truth_gate.py", build_truth_gate_stub(args.name), args.force)
    write_text(root / "scripts/behavior_runner.py", build_behavior_runner_stub(args.name), args.force)

    if args.loop_mode == "git-ratchet":
        write_text(root / "program.md", build_program_md(args.name), args.force)
        write_text(root / "results.tsv", "commit\tval_metric\tcost_usd\tstatus\tdescription\n", args.force)

    smoke_cfg = {
        "name": "smoke",
        "num_envs": 8,
        "rollout_steps": 16,
        "total_steps": 512,
        "bc_steps": 64,
        "val_seeds": [100001, 100002, 100003, 100004],
        "device": "cpu",
        "save_checkpoint": True,
    }
    train_cfg = {
        "name": "train",
        "modal_gpu_candidates": ["L40S", "H100"],
        "num_envs": 256,
        "rollout_steps": 64,
        "total_steps": 8_000_000,
        "seed_partitions": {
            "train_start": 100000,
            "val_start": 300000,
            "val_count": 64,
            "locked_test_start": 400000,
            "locked_test_count": 128,
        },
        "use_bf16": True,
        "use_compile": True,
        "use_async_double_buffer": True,
        "default_algo": "ppo_with_bc_teacher",
    }
    write_text(root / "configs/smoke.json", json.dumps(smoke_cfg, indent=2) + "\n", args.force)
    write_text(root / "configs/train.json", json.dumps(train_cfg, indent=2) + "\n", args.force)

    ledger = {
        "project": args.name,
        "mode": args.mode,
        "loop_mode": args.loop_mode,
        "goal_type": args.goal_type,
        "limits": {
            "max_usd": args.max_usd,
            "max_wall_hours": args.max_wall_hours,
        },
        "target": {
            "metric": args.target_metric,
            "value": args.target_value,
            "achieved": False,
        } if args.goal_type == "target" else None,
        "held": {},
        "entries": [],
    }
    write_text(root / "budget_ledger.json", json.dumps(ledger, indent=2) + "\n", args.force)

    if args.mode == "decompile":
        for rel, content in build_cargo_workspace(args.name).items():
            write_text(root / rel, content, args.force)
    elif args.mode == "wrap":
        write_text(
            root / "simulator/assess_native.md",
            f"# Native / Web Simulator Assessment — {args.name}\n\n"
            "1. Can the game logic run headless (Node/V8/WASM or patched native engine) without DOM/rendering?\n"
            "2. Measured pure headless steps/s (1 worker vs 16–32 workers):\n"
            "3. Decision: WRAP natively OR PORT hot loop to Rust (with original game as parity oracle).\n",
            args.force,
        )
        write_text(
            root / "simulator/bridge.py",
            '"""Headless bridge for existing web (Node/WASM) or open-source native game.\n\n'
            'Enforce deterministic seeding, expectedVersion state checks, isolated resets, and SHA-256 acceptance tests.\n'
            '"""\n',
            args.force,
        )
    else:
        write_text(
            root / "simulator/adapter.py",
            '"""BYOG vectorized environment adapter.\n\n'
            'Expose preallocated zero-copy obs/mask/reward/done buffers and deterministic seeding.\n'
            '"""\n',
            args.force,
        )

    write_text(
        root / "training/policy.py",
        '"""Policy network definitions (FastStack compatible; default PPO + BC warmstart)."""\n',
        args.force,
    )
    write_text(
        root / "training/train.py",
        '"""Main training entrypoint (supports configs/smoke.json and configs/train.json)."""\n',
        args.force,
    )
    write_text(root / "modal_bench.py", build_modal_bench(args.name), args.force)
    write_text(
        root / "scripts/audit_replays.py",
        '#!/usr/bin/env python3\n'
        '"""Forensic replay auditor: verify action histograms, truncation %, and anti-cheese metrics."""\n\n'
        'def main() -> int:\n'
        '    print("Implement game-specific replay forensics before trusting scalar return curves.")\n'
        '    return 0\n\n'
        'if __name__ == "__main__":\n'
        '    raise SystemExit(main())\n',
        args.force,
    )
    write_text(
        root / "scripts/extract_textures.py",
        '#!/usr/bin/env python3\n'
        '"""Extract 100% original in-game sprites from a local install into gitignored .game_data/Textures/.\n\n'
        'Standing rule: NEVER commit extracted sprites to git, and NEVER substitute hand-drawn placeholders\n'
        'for entities that have real artwork in the local game install.\n'
        '"""\n\n'
        'def main() -> int:\n'
        '    print("Implement engine-specific local asset extraction -> .game_data/Textures/ + index.json")\n'
        '    return 0\n\n'
        'if __name__ == "__main__":\n'
        '    raise SystemExit(main())\n',
        args.force,
    )
    (root / "replays").mkdir(parents=True, exist_ok=True)
    write_text(
        root / "web/index.html",
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title} — Visual Replay Verifier</title>
  <link rel="stylesheet" href="style.css" />
</head>
<body>
  <canvas id="viewport"></canvas>
  <div id="hud">
    <div id="replay-controls">
      <select id="replay-select"></select>
      <input id="replay-upload" type="file" />
      <button id="btn-play">Play</button>
      <input id="scrubber" type="range" min="0" max="100" value="0" />
      <span id="tick-label">t=0</span>
    </div>
  </div>
  <script src="assets.js"></script>
  <script src="renderer.js"></script>
  <script src="app.js"></script>
</body>
</html>
""",
        args.force,
    )
    write_text(
        root / "web/style.css",
        "/* Style this minimal HUD to match the target game's native UI / debug panels. */\n"
        "html, body { margin: 0; height: 100%; overflow: hidden; background: #141619; color: #e6e6e6; font-family: sans-serif; }\n"
        "#viewport { display: block; width: 100vw; height: 100vh; }\n"
        "#hud { position: fixed; left: 12px; bottom: 12px; right: 12px; pointer-events: none; }\n"
        "#replay-controls { pointer-events: auto; display: inline-flex; gap: 8px; align-items: center; padding: 6px 10px; background: rgba(20,22,25,0.88); border: 1px solid #4a5058; }\n",
        args.force,
    )
    write_text(
        root / "web/assets.js",
        "// Load /api/assets/manifest and stream real extracted in-game sprites from /assets/* (zero hand-drawn substitutes).\n",
        args.force,
    )
    write_text(
        root / "web/renderer.js",
        "// Offscreen static tile-layer cache + 1:1 real-sprite entity/building renderer + RL debug overlays.\n",
        args.force,
    )
    write_text(
        root / "web/app.js",
        "// Replay loader (/api/replays, /api/replays/load, /api/replays/upload), <2 ms scrubbing, cursor-anchored zoom, pan momentum, and /api/version live-reload.\n",
        args.force,
    )

    print(f"Initialized {args.mode} ({args.loop_mode}) game-autoresearch workspace at {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
