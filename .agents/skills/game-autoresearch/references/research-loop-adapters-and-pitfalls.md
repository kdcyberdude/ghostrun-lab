# Loop Modes, Clean Eval, Native Adapters & Observed Agent Pitfalls

Use this guide in **Phases 0, 2, and 5** to structure the autoresearch loop,
wire native model adapters, enforce clean evaluation hygiene, and stop coding
agents from thrashing or wasting compute.

---

## 1. Defining the Stopping Rule Upfront (Budget vs. Target Goal)

Commit to one stopping rule before spending compute (enforced in code via
[../scripts/budget_ledger.py](../scripts/budget_ledger.py)):

- **Mode 1 — Fixed Time / Compute Budget (`seconds` or `usd`):** Hard ceiling
  on allocated GPU wall time and/or USD. Charge full allocated worker wall time
  (setup, compile, sim, transfer, training, idle GPU, failed runs). Always
  report **`spent`**, **`held`** (reserved by running jobs), and
  **`allocatable`** separately so agents never panic-kill active runs.
- **Mode 2 — Target Performance Goal (With Hard Safety Cap):** Stop once a
  **composite multi-metric goal** passes on unseen validation seeds (primary
  objective + zero exploit/truncation flags + clean replay audit), backed by a
  hard USD & wall-clock safety cap so broken loops cannot run away overnight.

---

## 2. Two Outer Autoresearch Loop Modes

Pick the loop mode that matches the maturity of the environment (users can
specify which one they want upfront):

### Mode A — Multi-Phase Hypothesis Campaign (Best While Evolving Sim/Task/Stack)
- Iterate cleanly across simulator speed, rewards/masks, surgical overrides,
  imitation/logit unburying, untethered outcome RL, and model architecture.
- Maintain **`NOTES.md`** (hypothesis, changes, cost, stratified validation
  metrics, behavior forensics, decision) AND a machine-readable
  **`RESEARCH_STATE.json`** (active cloud job IDs, compiled binary/schema SHA,
  verified per-map SOTA, spend totals, open hypotheses) so parallel subagents or
  side threads never operate on stale state or burn GPUs on invalidated runs.
- Enforce **one-variable-at-a-time discipline** on `>$50` runs (never stack >2
  untested hyperparam/reward/regularizer changes without a 2-minute canary).
- Run the **15-minute behavioral stop-loss** (pull early checkpoint + Behavior
  Runner check; cancel broken runs immediately while keeping Volume checkpoints).
- Invoke the **Fresh-Context `BehaviorChecker` (Red-Team Auditor) subagent**
  (see [deep-rules-scan-and-behavior-checker.md](deep-rules-scan-and-behavior-checker.md))
  before any `>$50` launch and before declaring any SOTA.
- When exploring multiple independent scenarios or major hypotheses in parallel,
  isolate each track in its own **git worktree**, Modal app/volume namespace,
  and budget ledger.

### Mode B — Fast Single-File Git-Ratchet Loop (Best Once Sim & Eval Are Frozen)
- Freeze the simulator, data, and evaluation harness as read-only; concentrate
  edits inside a single mutable training script (`train.py`) guided by
  `program.md`.
- Run short, fixed wall-clock timeboxes (e.g. 5–15 minutes per run, excluding
  compile) with a hard 2× timeout kill.
- Redirect verbose logs to disk (never flood agent context) and record every
  run in untracked **`results.tsv`** (`commit`, `metric`, `cost`, `status`,
  `description`).
- **Git ratchet + Simplicity Criterion:** Keep the commit when validation
  improves — OR when a simplification deletes complexity with neutral metric;
  `git reset` cleanly on regressions. Run continuously until the budget/target
  stops the loop.

---

## 3. Clean Evaluation Lifecycle (No Selection Overfit)

1. **Strict 3-Tier Disjoint Seed Partitions:**
   - **Train seeds:** Used during rollouts and teacher generation.
   - **Validation seeds (fixed, `64–256+` seeds):** Used during research to
     compare runs and choose checkpoints. Evaluate both `det=True` (exposes
     loops/fragility) and `det=False` (or low-temp), with step cap `>= MAX_STEPS`.
   - **Locked Held-Out Final Test seeds:** Never tuned on; evaluated once at
     the end to report final performance honestly.
2. **Composite Selection & Hard Regression Vetoes:** Rank checkpoints by
   `(win_rate / primary_objective, mean_score)` and veto candidates that
   regress on protected constraints (truncation, exploits, smoothness/legality).
   Always save both `best.pt` and `last.pt` atomically (`write .tmp → rename`).
3. **Zero-LLM End-to-End Dry Run Before Unattended Campaigns:** Before letting
   an autonomous coding model spend cloud budget, run one cheap deterministic
   scripted check through `check → train → early-stop salvage → eval` to confirm
   the broker, Modal worker, Volume checkpointing, and evaluator all work.
4. **Mandatory Head-to-Head Tournaments & Versioned `O(1)` Anchor-Pool Elo Seasons:**
   Fixed scripted panels saturate quickly and poorly separate strong policies.
   - Always **stratify scores by map group / mode / ruleset** — never hide a
     collapse on one queue inside an aggregate average, and never omit queues
     with `0` eval games.
   - Start a **new versioned Elo season** whenever `engine_sha` changes gameplay
     rules, masks, or opponent fairness (never mix pre-fix and post-fix matches).
   - Scale ladders cleanly with **`O(1)` Anchor-Pool calibration** (evaluate each
     new candidate via paired-seat / team-aligned mirrored matches against a
     fixed anchor spine: `Fair Built-in AI = 1500`, `Random`, `Legacy Champ`,
     and current SOTA — using Bradley–Terry Elo + map-clustered bootstrap CIs,
     counting failed/unexported entries as forfeits).
   - **Hard Sanity Alarm:** If `Random` ever approaches or beats `Fair Built-in
     AI` on the Elo ladder, **HALT immediately** — takeover or team-carry
     contamination is present.

---

## 4. Native Model & Agent Adapters (One Workspace, Any Coding Model)

Never build a bespoke agent loop per game. Use **one uniform workspace**
(`instructions.md`, `game_rules/`, `simulator/`, `training/`, `configs/`,
`NOTES.md`, `budget_ledger.json`) and plug in any coding model through
[../assets/adapter_registry.py](../assets/adapter_registry.py):

| Adapter | Execution Model | Network & Credential Boundary | Built-In Guardrail |
|---|---|---|---|
| **`terminus-2`** | Host-side API driving an offline PTY container | Offline box; API key stays on host | ~10 KB output cap per turn; read in chunks, `--tail N`, send `C-c` alone |
| **`claude-code`** | CLI inside workspace/container | API egress only (`disable_web_search=true`) | Shell tool kills long-blocking calls: poll status/logs or loop `--timeout 60` |
| **`codex`** | CLI coding agent | External credentials; bounded shell waits | Enforce `$0` local smoke + `budget_ledger.py check` before cloud runs |
| **`local-interactive`** | Interactive IDE/chat agent (e.g. Antigravity) | Local workspace; detached cloud jobs | Run Modal detached (`--detach`/`spawn`), never rely on laptop staying awake |

### Structural Guardrails That Beat Prose Prompts
- **Free `$0` pre-flight check:** Catches syntax, mask, shape, BC, step-1 PPO,
  and export bugs before touching paid GPU allocation.
- **Automatic checkpoint salvage on stop/timeout:** Export early and often
  (before verbose logging) so stopped runs stay evaluable.
- **Persistent lab notebook (`NOTES.md`) + restarts:** Lets any agent resume
  cleanly after context compaction or early exit.
- **Clean-room reproducibility check:** Keep `.game_data/`, raw sprites,
  private eval seeds, and credentials out of git and out of any published bundle.

---

## 5. Observed Agent Pitfalls (And Exact Countermeasures)

| Failure Mode Seen Across Past Runs | Concrete Countermeasure |
|---|---|
| **Running long training before optimizing throughput** (staying on a slow Python sim or unoptimized eager PyTorch loop while top runs achieve 10×–25× higher SPS) | Enforce the Phase 3 2-minute Modal `L40S`/`H100` micro-benchmark + `profile_bottleneck.py` gate first |
| **Bouncing around / paradigm thrashing** (prompt-token bloat correlated `r = -0.91` with final Elo across campaigns) | Require one written hypothesis per run in `NOTES.md`; do not cancel before the first real eval unless metrics blow up |
| **Early quitting or dummy "finalburn" runs** | Check budget/target state programmatically; spend remaining budget on a real hypothesis or independent seed check |
| **Noisy small-panel selection losing 5–32 Elo** (`r = 0.46` among strong runs on tiny practice sets) | Use larger fixed validation seed banks (`64–256`), don't chase 1-win noise, and run head-to-head play among top candidates |
| **Self-play metric illusion** (100% self-play win rate hiding collapse vs simple baselines) | Always anchor self-play against fixed unseen baselines and diverse frozen past checkpoints |
| **Oversized slow models / silent export forfeits** | Keep initial architectures lean until GPU is under-utilized; verify export/reload in `$0` smoke |
| **Conflating feature edits with speed benchmarks** | Separate parity/feature commits from pure-speed commits and benchmark on identical scenarios |
| **Invisible production-server side effects** (AFK kickout → takeover bot, unwired prerequisites, cheating built-in AI, voluntary quit) | Run the 5-subagent Onboarding Deep Scan (`GAME_ONTOLOGY.md`) + `tests/truth_gate.py` before any `>$10` spend |
| **Blind multi-GPU reward shaping on unproven long-horizon macro** | Screen uncertain hypotheses via `$5–$15` surgical overrides first; fix broken rewards/buried logits directly; use minimal kickstart BC only for true sparse cliffs |
| **Scripted-teacher / KL-tether ceiling** (piling `if/else` scripts into offline BC + KL anchor fights PPO) | Route by problem type: surgical logit unburying for dead single verbs; drop KL tether (`kl → 0`) into pure-outcome PFSP + Exploiter RL |
| **Stale engine binaries & aggregate Elo hiding map collapses** | Embed `git_sha + obs_schema_hash` in binaries (abort on mismatch); stratify all reports by map/mode; run fresh-context `BehaviorChecker` before SOTA claims |
| **Premature parallel Rust engine rewrite** (chasing parity for days while rules/actions still evolve) | Freeze `GAME_ONTOLOGY.md` + Truth Gate first; only rewrite if profiling proves raw sim SPS is the sole bottleneck |
| **Scale-before-truth & patch-and-pray full sends** | Enforce a 2-minute local behavioral proof (`count > 0`) after every fix + 15-min behavioral stop-loss on cloud runs |
