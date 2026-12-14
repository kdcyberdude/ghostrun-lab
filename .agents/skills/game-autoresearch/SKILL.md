---
name: game-autoresearch
description: >-
  General, model-agnostic workflow and toolkit for autonomous game AI research:
  onboard any game (local decompile into Rust, wrap existing web/native engine,
  or bring your own env); run a parallel multi-subagent deep code & rules scan
  to build GAME_ONTOLOGY.md (core human loop, server side-effects, trace
  availability); gate all cloud spend behind a $0 Adversarial Truth Gate; spawn
  a parallel real-asset HTML5 visual replay verifier AND run a continuous
  Behavior Runner loop; optimize throughput early on Modal (L40S/H100 defaults,
  scaling to H200/B200 or owned GPUs when justified); route training cleanly by
  trace availability and horizon (Imitation Learning shortcut when traces exist,
  or surgical-override screening -> logit unburying / minimal kickstart ->
  untethered outcome RL + PFSP + Exploiters for zero-trace long-horizon games);
  and audit every major milestone with a fresh-context Truth & Behavior Checker
  subagent. Use when asked to turn any game into an RL environment, build a fast
  simulator + visual verifier + training loop, optimize throughput, or run an
  autonomous game AI research campaign.
---

# Game Autoresearch

A general, model-agnostic framework for turning any game into a verified,
high-throughput AI research environment, building an intuitive rule-grounded
model of the game via parallel subagent scans, optimizing training speed
**before** spending real compute, and iterating with continuous behavioral
forensics and fresh-context red-team verification until a budget or performance
target is met.

## Non-Negotiable Rules (Prevent Agent Thrashing & Wasted Compute)

1. **Contract first.** Lock the **environment path** (`decompile`, `wrap`
   web/native, or `byog`), **stopping rule** (fixed budget OR target
   performance), **outer loop mode** (`campaign` vs `git-ratchet`), **compute
   default** (Modal `L40S` / `H100` + local `$0` smoke), and **model adapter**
   upfront.
2. **Deep code & rules scan before 1 line of RL.** Immediately after onboarding
   or decompilation, fan out parallel read-only research subagents across the
   entire codebase, data tables, and built-in AI scripts to produce
   **`GAME_ONTOLOGY.md`** (true horizon, win/loss/map-queue matrix, core human
   loop, theoretical ceilings, server side-effects/cheats, and **trace
   availability**).
3. **Adversarial Truth Gate before any `>$10` GPU spend.** Never trust syntax
   smoke alone. Every engine/mask/obs/reward edit must pass `tests/truth_gate.py`
   at `$0` locally: **Milestone Reachability**, **Zero-Takeover (`0%` across
   full horizon)**, **Opponent Fairness (`ZERO_CHEAT`)**, **Random-Floor
   Sanity (`Random < Fair AI`)**, **Terminal-Once & `alive_mask`**, and
   **Engine Binary + Obs-Schema SHA Lock**.
4. **Assess before rewriting — no premature Rust ports.** For web games
   (JS/TS/WASM) and open-source/production native games, measure headless speed
   first. **Never** launch a parallel Rust rewrite until `GAME_ONTOLOGY.md` and
   the Truth Gate are frozen *and* profiling proves raw sim SPS (not env bugs or
   strategy discovery) is the sole bottleneck.
5. **Optimize and benchmark early, never late.** Never launch a long training
   run before comparing `pure_sim_sps`, `train_sps`, `sim_wait%`, `gpu_upd%`,
   and **`$/1M steps`** across Modal **`L40S` vs `H100`** on a 2-minute
   micro-benchmark (and re-profile whenever bottlenecks shift).
6. **Route by traces & horizon — avoid blind shaping AND scripted ceilings.**
   - *Traces available:* Take the **Imitation Learning (BC) shortcut →
     Untethered Outcome RL + League/Exploiters**.
   - *Zero-trace long-horizon:* Test uncertain macro hypotheses cheaply via
     **`$5–$15` surgical overrides** first, fix env/reward bugs directly, unbury
     dead single-verb logits instead of over-scripting, use minimal kickstart BC
     *only* for genuine multi-step sparse cliffs, and drop KL tethers (`kl→0`)
     for **Outcome RL + PFSP + Exploiters**.
7. **Continuous Behavior Runner + Fresh-Context Behavior Checker Agent.** Build
   the 100%-real-asset local HTML5 replay verifier in parallel *and* run the
   automated 4-table **Behavior Runner** at every milestone (Post-BC, 15-min RL
   stop-loss, ablations, SOTA) to surface resource leaks, buried verbs, and
   per-map collapses. Before any `>$50` launch or SOTA claim, spawn a
   **fresh-context `BehaviorChecker` (Red-Team Auditor) subagent** armed with
   `GAME_ONTOLOGY.md` to return `PASS` or `BLOCK`.
8. **No "patch-and-pray" full sends; keep state & IP clean.** After fixing a
   gameplay/reward bug, run a 2-minute local behavioral proof (`count > 0`,
   zero regressions) before cloud RL. Keep Train / Val / Locked Test seeds
   disjoint, stratify all metrics by map/mode queue, log state in `NOTES.md` +
   `RESEARCH_STATE.json`, and keep `.game_data/`, raw assets, credentials, and
   private seeds strictly out of git.

## End-to-End Pipeline

```text
Phase 0: Contract & Scaffold (env path, budget/target, loop mode, adapter, workspace)
   │
   ▼
Phase 1: Onboarding + Deep Multi-Subagent Code/Rules Scan + Parallel Builders
   ├── Subagent Swarm (5 parallel read-only scans) ─► GAME_ONTOLOGY.md
   │     (Rules/Horizon · Economy/Ceilings · Core Human Loop · Side-Effects/Cheats · Traces/Interface)
   ├── Track A (Sim): Wrap Native/Web  OR  BYOG Bridge  OR  Side-Track Master Rust Builder Swarm
   │     (Master Rust Builder freezes interfaces & spawns parallel reader/crate/parity subagents)
   └── Track B (Parallel): Local HTML5 Replay Verifier (100% original assets, game UI, browser check)
   │
   ▼
Phase 2: $0 Adversarial Truth Gate + Local Smoke + Behavior Runner Baseline
   (Reachability · Zero-Takeover · Zero-Cheat · Random Floor · Terminal-Once · Binary SHA · 3-Tier Eval)
   │
   ▼
Phase 3: Optimizer — Training Stack & Early Modal L40S/H100 Throughput Profiling
   ($/1M steps bench · FastStack · Decoupled Async Evals · 15-min Behavioral Stop-Loss)
   │
   ▼
Phase 4: Trace & Horizon Training Router
   ├── Traces Exist ────────────► Filtered Imitation Learning (BC) ─► Untethered Outcome RL + League/Exploiters
   ├── Zero-Trace Short ────────► Scratch RL (+ Self-Play for PvP)
   └── Zero-Trace Long-Horizon ─► Cheap $5-$15 Surgical-Override Compass
                                    ├── Env/Reward Bug ──► Fix + Truth Gate ─► Direct Online RL
                                    ├── Dead Single Verb ► Surgical Logit Unburying + Online RL
                                    └── Sparse Cliff ────► Minimal Kickstart BC ─► Untethered RL + PFSP + Exploiters
   │
   ▼
Phase 5: Outer Autoresearch Loop + Behavior Runner + Fresh-Context BehaviorChecker
   (Every Milestone: 4-Table Behavior Runner → Insights → Agent Upgrade;
    Before >$50 Run or SOTA: Fresh-Context BehaviorChecker PASS/BLOCK → Locked Final Eval)
```

---

## Phase 0 — Define Contract, Loop Mode, Adapter, and Workspace

Confirm these inputs upfront:
- **Environment path:**
  - `decompile`: local game install → clean-room Rust simulator + live oracle.
  - `wrap`: existing web game (JS/TS) or open-source/production native engine →
    assess native headless speed first, then wrap (or port only if speed blocks).
  - `byog`: bring your own simulator/environment.
- **Stopping rule:**
  - *Budget-bounded:* exact wall hours, GPU seconds, or USD cap (code-enforced
    via [scripts/budget_ledger.py](scripts/budget_ledger.py)).
  - *Target-bounded:* composite unseen-seed performance goal plus a hard safety
    spend cap.
- **Outer loop mode:**
  - `campaign`: multi-phase hypothesis loop across sim, rewards, overrides/BC,
    and models (`NOTES.md` + `RESEARCH_STATE.json` + `budget_ledger.json`).
  - `git-ratchet`: fast single-file overnight loop (`train.py` + `results.tsv`,
    fixed short timeboxes, keep improvements/simplifications, `git reset`
    regressions) once simulator and eval are frozen.
- **Compute default:** **Modal (`L40S` and `H100`)** for cloud training and
  speed comparisons (scaling to `H200`/`B200` or `$0` owned GPU clusters only
  when profiling justifies it), plus local CPU/MPS for `$0` smoke checks.
- **Model adapter:** choose the native adapter (`terminus-2`, `claude-code`,
  `codex`, or `local-interactive`) via [assets/adapter_registry.py](assets/adapter_registry.py).

Scaffold a workspace with:

```sh
python3 .agents/skills/game-autoresearch/scripts/init_autoresearch_project.py \
  --dir path/to/project --name mygame --mode decompile \
  --loop-mode campaign --goal-type budget --max-usd 25 --max-wall-hours 4
```

---

## Phase 1 — Deep Rules Scan + Environment + Parallel Visual Verifier

Read [references/deep-rules-scan-and-behavior-checker.md](references/deep-rules-scan-and-behavior-checker.md),
[references/decompile-and-rust-sim.md](references/decompile-and-rust-sim.md), and
[references/visual-replay-verifier.md](references/visual-replay-verifier.md).

### Step 1A — Deep Code, Rules & Human-Loop Scan (`GAME_ONTOLOGY.md`)
Immediately after decompiling into `.game_data/` or inspecting the native/web
source — **before designing obs/actions/rewards** — spawn **5 parallel read-only
research subagents** ("Game Archaeologist Swarm"):
1. **Rules, Horizon & Map-Queue Archaeologist:** True episode length (`T_end`),
   FSM phases, win/loss/tie-break formulas, sudden-death rules, and every map
   group's distinct ruleset/starting state.
2. **Economy, Progression & Ceiling Archaeologist:** All resources, tech/build
   prerequisites, high-leverage unlocks, and theoretical ceilings per map.
3. **Human Core Loop & Strategy Archaeologist:** 100% legal human inputs
   classified into *(a) Strategic RL Action*, *(b) Zero-Downside
   Auto-Housekeeping*, or *(c) Explicitly Disabled* (quit/chat); intuitive
   early/mid/late human core loop and pro meta priors.
4. **Server Side-Effects & Opponent-Cheat Archaeologist:** Exhaustive search
   for bot takeover, AFK/disconnect kick, auto-play, cheat/resource-grant,
   grace/protection timer, surrender/quit, immunity, and loadout asymmetry
   paths across server & built-in AI.
5. **Traces & Interface Opportunity Archaeologist:** Determines whether human
   replays, server match logs, or strong bot traces can be collected as an
   imitation-learning shortcut, and flags action-conflation / obs-aliasing traps.

Synthesize all 5 reports (with `file:line` citations) into **`GAME_ONTOLOGY.md`**.

### Step 1B — Environment Track (Subagent Track A)
- **Path A — Local Decompile → Clean-Room Rust Simulator (Master-Subagent Swarm):**
  1. Decompile locally into gitignored `.game_data/` (`ilspycmd` for Unity
     Mono / XNA `.NET`; direct parse for Lua/XML/JSON/VPK) and measure the
     real game's uncapped headless tick rate as your baseline.
  2. Spawn a **Master Rust Builder Agent** (on an isolated side worktree/branch
     `rust-sim-port`) that runs the **3-Wave Swarm**: (Wave 1) parallel
     read-only subsystem readers across all decompiled code/tables, (Wave 2)
     Master interface & C-ABI freeze (`<game>-defs`, `<game>-sim`,
     `<game>-env`, `<game>-py`, `<game>-viewer` + `git_sha`/`obs_schema_hash`),
     and (Wave 3) parallel disjoint module builders + a dedicated **Parity &
     Oracle Verifier subagent** running active differential oracle checks.
  3. Gate every optimization with `step_ticks(N) == N × step_single_tick()`,
     parallel == sequential determinism, and invariant fuzzing.
- **Path B — Bring Your Own Environment (BYOG):**
  1. Profile raw step throughput immediately; vectorize or port the hot loop
     with 0-mismatch parity only if profiling proves sim SPS is the bottleneck.
  2. Expose batched zero-copy buffers, explicit legal masks, fast resets, and a
     binary/schema SHA lock.
- **Path C — Existing Web Game or Open-Source / Production Native Game (Assess First!):**
  1. **Measure native headless speed first** before considering a rewrite.
  2. **Wrap when fast enough:** Drive headlessly with deterministic seeding,
     state-version checks, clean resets, SHA fingerprints, and full
     `GAME_ONTOLOGY.md` parity.
  3. **Freeze & isolate before porting:** Never start a Rust rewrite until
     `GAME_ONTOLOGY.md` and Phase 2's Truth Gate are 100% locked *and*
     profiling proves raw sim SPS is the bottleneck. When triggered, run the
     **Master Rust Builder Swarm on an isolated side worktree** so Main RL
     keeps progressing on the native server until Rust passes 100% parity,
     Truth Gate, and verified SPS speedup.

### Step 1C — Parallel Visual Replay Verifier ("Replay Built for All", Track B)
Immediately after asset discovery and replay schema freeze, spawn a parallel
subagent to extract **100% original in-game assets** locally into gitignored
`.game_data/Textures/`, build the zero-dep local HTML5 Canvas verifier
(`<game>-viewer` + vanilla `web/*` matching native UI chrome, `<2 ms` scrubbing,
RL overlays), and verify zero `/assets/*` 404s live in a browser.

---

## Phase 2 — $0 Adversarial Truth Gate, Local Smoke & Behavior Runner

Pass **all** local `$0` gates before spending `>$10` in cloud GPU budget:
1. **Run `tests/truth_gate.py` (6 Hard Invariants):**
   - *Milestone Reachability Probe:* 1 RL seat reaches every core milestone in
     `GAME_ONTOLOGY.md` using **only legal RL ops** (`count > 0`).
   - *Zero-Takeover Invariant:* `0.0%` bot takeover, AFK kickout, or voluntary
     quit across full `0 → T_end` episodes on every map/mode group.
   - *Opponent Fairness (`ZERO_CHEAT`):* All hidden AI cheats stripped strictly
     on opponent AI (preserving symmetric neutral/system NPCs).
   - *Random-Floor Alarm:* `Random` loses decisively to Fair Built-in AI on the
     exact full-horizon eval harness (auto-HALT otherwise).
   - *Terminal-Once & Mask Exactness:* Terminal reward pays at most once per
     seat, dead/padded seats masked (`alive_mask == 0`), 0-tick loops blocked,
     and cooldown checks use `cooldown < ticks_per_step`.
   - *Binary & Schema SHA Lock:* Compiled engine embeds `git_sha + obs_schema_hash`;
     train & eval scripts abort on mismatch.
2. **Clean 3-tier disjoint seed partitions + stratified queues:** Separate
   **Train**, **Validation**, and **Locked Held-Out Final Test** seeds across
   **every** map group/mode. Audit native score vs. real win conditions; shadow-log
   candidate shaping terms before activating them.
3. **Full `$0` local dry run (`configs/smoke.json`) + Behavior Runner baseline:**
   Exercise BC (if used), 1–2 training updates, checkpoint export/reload,
   100-episode speed soak, and emit the first **4-table Behavior Runner** report.
4. **Live browser replay check & zero-LLM cloud dry run:** Verify the HTML5
   viewer live in a browser (if built) and test `train → early-stop salvage → eval`
   once cheaply before unattended cloud campaigns.

---

## Phase 3 — Optimizer: Training Stack & Early Throughput Profiling

Read [references/fast-rl-stack-and-hardware.md](references/fast-rl-stack-and-hardware.md)
and reuse [assets/fast_rl_primitives.py](assets/fast_rl_primitives.py).

1. **Default to Modal `L40S` and `H100`** (compare on a 2-minute micro-benchmark
   for **`$/1M steps`**, not hourly price; scale to `H200`/`B200` or `$0` owned
   GPU clusters only when profiling proves it wins on `$/1M steps` or wall time).
   Use cheap Modal CPU `.map()` workers for parallel teacher/eval fan-out and
   Modal Volumes (`/vol`) for atomic mid-run checkpoints.
2. **Profile bottlenecks before scaling:**
   ```sh
   python3 .agents/skills/game-autoresearch/scripts/profile_bottleneck.py \
     --pure-sim-sps 13000 --ppo-sps 1275 \
     --sim-wait-sec 10.9 --gpu-upd-sec 2.6 --eval-sec 15.0 \
     --steps 2400000 --hourly-usd 2.57
   ```
3. **Apply the FastStack until `$/1M steps` plateaus:**
   - `bf16` + TF32 + `cudnn.benchmark` + `channels_last` NHWC.
   - Fused `log_softmax` + CUDA-Graph-safe Gumbel-Max (no `Categorical` syncs).
   - Split `torch.compile` (`reduce-overhead` rollout / `default` update) +
     `Adam(..., fused=True)` + GPU-resident GAE/randperm.
   - Zero-copy `pin_memory=True` C-ABI buffers + strict on-policy
     `AsyncDoubleBuffer`.
   - Order Modal image layers so native compilation finishes **before** copying
     frequently edited Python training scripts; launch long runs `--detach`.
   - **Decouple async evals** (`0%` GPU stall), enforce **15-minute behavioral
     stop-loss** on long runs, and stop cloud stragglers immediately once the
     target checkpoint commits.

---

## Phase 4 — Trace & Horizon Training Router

Read [references/rl-training-rewards-and-teachers.md](references/rl-training-rewards-and-teachers.md).

Never apply one rigid recipe — route cleanly based on `GAME_ONTOLOGY.md`'s
**Trace Availability** and **Horizon** verdict:

1. **Path 1 — Traces Available (Imitation Learning Shortcut):**
   - Collect & filter winning/elite human, server, or strong-AI traces →
     **Behavioral Cloning (BC)** → verify zero-script retention with the Behavior
     Runner → launch **Untethered Outcome RL (`kl → 0`) + PFSP + Exploiters** on
     top. This bypasses weeks of brittle reward shaping.
2. **Path 2 — Zero Traces, Short / Reactive Horizon:**
   - Start directly with **Scratch RL** (PPO / recurrent PPO + self-play for PvP)
     once Phase 2's Truth Gate passes.
3. **Path 3 — Zero Traces, Long-Horizon / Sparse Cliff:**
   - **Never** burn multi-GPU PPO reward shaping to discover unproven macro, and
     **never** pile endless `if/else` rules into a scripted-teacher BC ceiling.
   - Use **cheap `\$5–\$15` surgical-override wrappers** on top of current SOTA
     as a fast yes/no hypothesis compass, then route by exact bottleneck:
     - *Env/reward/mask bug?* → Fix + Truth Gate → **Straight to Online RL**.
     - *Dead/underused single verb (`logit < -12`)?* → Verify value cheaply →
       **Surgical logit unburying** (reset buried verb bias toward `0`; never
       blunt global `z_loss`) + **Online RL**.
     - *True multi-step sparse exploration cliff?* → Prove minimal override
       clears the cliff locally → **Short kickstart BC** (or decaying teacher
       kickstart) *solely* to enter the survival/scoring basin → verify
       zero-script retention & fix action/obs factorization first → drop KL
       tether (`kl → 0`) for **True-Horizon Outcome RL + PFSP + Exploiters**.
4. **Universal guardrails:** Train on the **true evaluation horizon**
   (`0 → T_end`, e.g., via Episode-0 snapshot staggering + quality-filtered
   snapshots), keep scripted overrides deterministic, scale continuous rewards
   by `dt_sim_time`, pay milestones once on HWM, and never reward truncation.

---

## Phase 5 — Disciplined Outer Loop, Behavior Runner & Checker Agent

Read [references/research-loop-adapters-and-pitfalls.md](references/research-loop-adapters-and-pitfalls.md)
and [references/deep-rules-scan-and-behavior-checker.md](references/deep-rules-scan-and-behavior-checker.md).

1. **Enforce the budget ledger & shared state bus before every paid run:**
   ```sh
   python3 .agents/skills/game-autoresearch/scripts/budget_ledger.py \
     --ledger budget_ledger.json check --planned-usd 5.50 --planned-hours 0.8
   ```
   Keep active job IDs, compiled binary SHA, verified per-map SOTA, and open
   hypotheses synced in **`RESEARCH_STATE.json`** + **`NOTES.md`** so parallel
   workstreams never drift.
2. **Run the continuous Behavior Runner loop at every milestone:**
   - Run `scripts/behavior_runner.py` after every ablation arm, Post-BC model,
     and **15-minute RL checkpoint** (early-round stop-loss): emit the **4 tables**
     (Execution/Takeover Health, Top Resource Drains by Verb, Milestone
     Attainment vs. Ceiling + Buried/Spammed Verbs, Stratified Per-Map
     Scorecard) + single-seat microscope traces on failing seeds.
   - Auto-kill any run whose 15-min check shows `takeover_rate > 0`,
     `action_ok < 95%`, core milestone collapse, or entropy/logit blowup.
   - Feed surfaced insights directly back into agent upgrades (action split,
     obs channel separation, map conditioning, surgical logit unburying, or a
     new `$5` override hypothesis).
3. **Invoke the Fresh-Context `BehaviorChecker` (Red-Team Auditor) Subagent:**
   - Mandatory before any **`>$50`** training launch and before declaring any
     **SOTA**.
   - Give the subagent *only* `GAME_ONTOLOGY.md`, binary/schema SHAs, Behavior
     Runner 4-table dumps + traces, and stratified eval tables. Require a strict
     **`PASS` or `BLOCK`** verdict + top 3 insights before proceeding.
4. **Final evaluation:** Grade on **locked held-out final test seeds**,
   stratified across every map/mode queue. For competitive games, run a
   **paired-seat tournament** with **engine-versioned `O(1)` anchor-pool Elo
   seasons** (never mix pre-fix and post-fix engine binaries on one ladder) and
   bootstrap CIs.

## Reference Index

- [Deep Rules Scan, Truth Gate, Behavior Runner & Checker Agent](references/deep-rules-scan-and-behavior-checker.md)
- [Decompile, Native/Web Wrapping & Fast Rust Sim](references/decompile-and-rust-sim.md)
- [Visual Replay Verifier ("Replay Built for All")](references/visual-replay-verifier.md)
- [Modal L40S/H100 Defaults, FastStack & Throughput Profiling](references/fast-rl-stack-and-hardware.md)
- [Trace Router, Surgical Overrides, BC, Outcome RL & Masking](references/rl-training-rewards-and-teachers.md)
- [Loop Modes, Clean Eval, Native Adapters & Agent Pitfalls](references/research-loop-adapters-and-pitfalls.md)
- Helper scripts: [init_autoresearch_project.py](scripts/init_autoresearch_project.py), [profile_bottleneck.py](scripts/profile_bottleneck.py), [budget_ledger.py](scripts/budget_ledger.py)
- Reusable code assets: [fast_rl_primitives.py](assets/fast_rl_primitives.py), [adapter_registry.py](assets/adapter_registry.py)
