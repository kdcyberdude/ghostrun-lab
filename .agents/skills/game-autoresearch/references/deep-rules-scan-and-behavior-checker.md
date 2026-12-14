# Deep Rules Scan, Truth Gate, Behavior Runner & Checker Agent

Use this guide in **Phase 1 (immediately after onboarding/decompilation)**, **Phase 2 (before any `>$10` cloud spend)**, and **continuously across Phases 4–5**.

Its purpose is to eliminate the two biggest failure modes in complex, long-horizon, or live-server games:
1. **Flying blind on game rules** (missing hidden win/loss rules, map-queue differences, takeover bots, or built-in AI cheats for days).
2. **Flying blind on scalar curves** (optimizing Elo or episode reward while the policy silently leaks resources, ignores key mechanics, or collapses on specific maps).

---

## 1. Onboarding Deep Code & Rules Scan ("Game Archaeologist Swarm")

Immediately after onboarding the game (local decompile into `.game_data/`, open-source/native repo checkout, or BYOG inspection) — and **before writing RL rewards, masks, or trainers** — launch a **parallel swarm of read-only research subagents** to deeply scan all source code, data tables/CSVs/JSONs, and built-in AI scripts.

*(If your model adapter does not support parallel subagents, run the same 5 passes sequentially and merge them into `GAME_ONTOLOGY.md`.)*

### The 5 Parallel Archaeologist Subagents

| Subagent Role | Scope to Scan | Required Output (with `file:line` citations) |
|---|---|---|
| **1. Rules, Horizon & Map-Queue Archaeologist** | Match lifecycle, timers, FSM phases, victory/defeat/tie-break logic, scoring formulas, map/mode configs | Exact true match horizon (`T_end`), every phase transition, elimination/sudden-death triggers, exact score/win math, and a **Map/Mode Matrix** listing every distinct queue/ruleset and its starting-state differences. |
| **2. Economy, Progression & Ceiling Archaeologist** | Resource generation/sinks, building/unit/item tables, tech prerequisites, cap/limit constants | Complete resource & progression tech tree, theoretical per-map ceilings (e.g., max mines/upgrades/units), scarce bottlenecks, and late-game snowball/attrition curves. |
| **3. Human Core Loop & Strategy Archaeologist** | All player input/RPC handlers, UI commands, tutorial/meta docs, high-level game loop | **100% Legal Human Action Inventory** classified into *(a) Strategic RL Action*, *(b) Zero-Downside Auto-Housekeeping*, or *(c) Explicitly Masked/Disabled* (quit, chat, surrender). Document the **intuitive human core loop** (early/mid/late priorities, core trade-offs, human pro priors, and what "obviously sensible" vs. "obviously broken" play looks like). |
| **4. Server Side-Effects & Opponent-Cheat Archaeologist** | Built-in AI scripts/BTs, AFK/disconnect handlers, matchmaking/bot-fill logic, difficulty modifiers | Exhaustive search for hidden hijacks and asymmetry: bot takeover, AFK/disconnect kick, auto-play, built-in AI cheats, grace/protection timers, surrender/quit, rubber-banding, resource/speed bonuses, immunity, and loadout overrides. List **every** code path that can take over a seat, terminate a player, or give built-in opponents unfair advantages. |
| **5. Traces & Interface Opportunity Archaeologist** | Replay formats, match logs, server DBs, existing bots, obs/action boundaries | **Trace Availability Verdict:** Can we collect or parse human replays, server logs, or strong bot traces as an imitation-learning shortcut? Also flag potential **action conflation**, **observation aliasing**, and **map-conditioning** traps before designing the RL interface. |

### Synthesis Output: `GAME_ONTOLOGY.md`
Merge all 5 subagent reports into a single concise, checked-in **`GAME_ONTOLOGY.md`** at the project root. Every downstream agent — trainer, Behavior Runner, and Fresh-Context Behavior Checker — uses `GAME_ONTOLOGY.md` as its shared ground truth for what the game's rules are and what intuitive human play looks like.

---

## 2. Pre-Flight Adversarial Truth Gate (`tests/truth_gate.py`)

**Hard Rule:** Package these 6 automated invariants into a `$0` local `tests/truth_gate.py` command. **No cloud GPU training or evaluation run (`>$10`) may launch after any simulator, mask, obs, or reward edit unless `truth_gate.py` passes on the exact git commit and compiled binary SHA.**

| Gate Check | What It Proves | Classic Silent Bug It Kills on Day 1 |
|---|---|---|
| **1. Milestone Reachability Probe** | Drives 1 RL seat using **only legal RL actions** (zero debug cheats) through every major milestone in `GAME_ONTOLOGY.md` and asserts `count > 0` for each | Unwired prerequisites, broken masks, or unreachable upgrades/buildings/objectives |
| **2. Zero-Takeover Invariant** | Runs a full `0 → T_end` episode on **every** map/mode group; asserts `bot_takeover == False`, `afk_kicked == False`, and `voluntary_quit == False` on **100.0%** of RL steps | Mid-match AFK kickouts silently handing RL seats to built-in AI, or policies triggering voluntary quit/surrender |
| **3. Opponent Fairness (`ZERO_CHEAT`) Audit** | Verifies all hidden resource grants, speed multipliers, wipeout immunities, and loadout asymmetries are stripped on benchmark opponent AI (while preserving symmetric neutral/system NPCs) | Benchmarking against cheating built-in AI that prints free resources or ignores survival rules |
| **4. Random-Floor Sanity Alarm** | Evaluates `Random` vs. `Fair Built-in AI` on the **exact full-horizon eval harness**; **FAILS** if `Random` approaches or beats Built-in AI | Eval contamination (takeover bots playing for `Random`, team-carrying, or broken reward/outcome attribution) |
| **5. Terminal-Once & Mask Exactness** | Asserts terminal win/loss reward fires **at most once** per seat/agent, dead/padded seats are zeroed (`alive_mask == 0`), 0-tick loops are blocked, and `action_ok ≈ 100%` | Repeated terminal penalties per step, zombie-seat gradients, and infinite 0-tick spin loops |
| **6. Engine Binary & Schema SHA Lock** | Embeds `git_sha + obs_schema_hash` in the compiled native/WASM library; training and evaluation scripts **abort immediately on mismatch** | Stale `.so`/`.dylib` binaries on remote eval boxes silently zeroing newly added observation channels |

---

## 3. The Behavior Runner Loop (`scripts/behavior_runner.py`)

Visual HTML5 replays are invaluable, but **never rely solely on eyeballing replays — and never fly blind if a visual viewer is skipped.** Run a lightweight, automated **Behavior Runner** at every milestone:
- After every cheap surgical-override ablation arm
- Immediately after Behavioral Cloning (zero-script retention check)
- At every early RL checkpoint (e.g., 10–15 min stop-loss check)
- Before promoting any SOTA candidate

### Mandatory 4-Table Behavioral Forensics Output

Every Behavior Runner pass must emit these 4 compact tables (saved to disk + summarized concisely):

1. **Table 1 — Execution & Invariant Health:**
   - `action_ok%`, failed-action breakdown by verb, `takeover_rate` (must be `0.0%`), `truncation_rate`, and override/trigger fire counts.
   - *Rule:* If an intended override or newly added mechanic fires `0` times (`count == 0`), **stop immediately** — you just found a mask, precondition, or wiring bug.
2. **Table 2 — Resource Flow & Drain Attribution by Verb:**
   - Exact spend of every scarce resource (currency, materials, energy, ammo, HP, action budget) broken down by top 5–10 action verbs.
   - *Why it matters:* Instantly exposes silent resource leaks (e.g., one overloaded upgrade verb or low-value tech verb burning 70%+ of a critical currency before the policy can ever afford late-game milestones).
3. **Table 3 — Milestone Attainment vs. Ceiling + Verb/Logit Census:**
   - Every core milestone from `GAME_ONTOLOGY.md` compared against its **theoretical ceiling** (e.g., max tier reached, resource buildings vs. map max, key unlocks, survival/objective timing).
   - Full verb usage histogram + pre-mask mean/min logits: flags **buried/dead verbs** (`0%` usage, `logit < -12`) and **spammed/fidget verbs**.
4. **Table 4 — Stratified Per-Map / Per-Mode Scorecard:**
   - Separate W-T-L, primary objective rate, and ΔElo for **every** map group, mode, or ruleset tier — never hide a ruleset collapse inside an overall average, and explicitly flag any queue with `0` eval games.

### Single-Seat Microscope & Insight → Agent-Upgrade Loop
Whenever Table 1–4 shows an anomaly (high elimination on one map, stalled progression, or student underperforming a teacher), run a **1-episode step-by-step single-seat microscope trace** (`t=0 → T_end`) on a failing seed to surface concrete upgrades to the agent:

| Behavioral Signal Surfaced by Runner | Root Cause to Check | Concrete Upgrade to Add to Agent / Env |
|---|---|---|
| Resource leak or student drops teacher milestones | **Action conflation** (one button does both high-value and junk ops) | Split overloaded verb/argument into distinct clean actions |
| Policy confuses distinct tiles/units/goals | **Observation aliasing** (unrelated entities packed into one channel) | Separate spatial/entity/global observation channels |
| Policy dominates Map Group A, collapses on Group B | **Cross-ruleset conflict** | Add explicit map/ruleset conditioning (or train per-ruleset specialists) |
| High-leverage single verb sits at `0%` usage | **Dead-verb logit burial** (`logit < -12`) or misaligned reward | Verify reward alignment + apply **surgical logit unburying** (reset buried bias toward `0`; never blunt global `z_loss`) |
| Policy dies to an unexpected phase/mechanic | **Missing rule / observation / mask** | Add clean observation feature, mask guard, or HWM shaping for the sparse cliff |
| Intuitive human play suggests an untested macro shift | **Unverified strategic hypothesis** | Test via a `\$5–\$15` **surgical-override ablation** *before* retraining RL |

---

## 4. Fresh-Context Truth & Behavior Checker Agent (`BehaviorChecker`)

Main research threads develop **sunk-cost optimism** — rationalizing anomalies, glossing over omitted maps, or trusting headline Elo gains. To replace ad-hoc human spot-checking, automatically invoke a **fresh-context, read-only `BehaviorChecker` (Red-Team Auditor) subagent** with zero exposure to the Main Run's narrative:

- **When to invoke (mandatory):**
  1. Before launching any **`>\$50`** training run (verifies the premise, Truth Gate, and 2-min trace).
  2. After any **claimed SOTA** or **promotion to production/leaderboard**.
  3. Whenever a run plateaus or shows unexpected win-rate/Elo swings across maps or checkpoints.

### Copy-Ready `BehaviorChecker` Subagent Prompt

```text
You are an independent, adversarial Truth & Behavior Checker Agent.
Assume the Main Run's latest SOTA claim or training premise has a hidden flaw
until the evidence proves otherwise. You have read-only access and zero sunk-cost
bias.

Inputs to inspect:
1. GAME_ONTOLOGY.md (ground-truth game rules, core human loop, ceilings, and
   server side-effects).
2. Exact engine binary SHA + obs/action schema hash used in BOTH training and eval.
3. Latest Behavior Runner 4-table forensics report + at least 1 uncherry-picked
   single-seat trace (and HTML5 replay screenshots if available).
4. Full stratified evaluation tables (including Random and Fair Built-in AI anchors).

Run this 6-point audit:
1. ENGINE & EVAL TRUTH: Do training and eval binary/schema SHAs match exactly?
   Is takeover/AFK-kick/voluntary-quit rate strictly 0.0% across the full horizon?
   Are all opponent cheats disabled? Does Random lose decisively to Fair Built-in AI?
2. RULE-GROUNDED BEHAVIORAL INTUITION: Comparing the trajectory against the
   actual game rules and core human loop in GAME_ONTOLOGY.md, does the agent's
   play intuitively make sense? Flag any nonsensical loops, self-sabotage,
   ignored win conditions, or proxy gaming.
3. RESOURCE & MILESTONE FORENSICS: Which verbs consume the most scarce resources?
   Are any high-leverage mechanics dead/buried (0% usage, logit < -12) or far
   below theoretical map ceilings?
4. STRATIFIED COVERAGE: Are ALL map groups / modes / queues reported separately?
   Flag any hidden collapse on a specific ruleset or any omitted queue (0 games).
5. STATISTICAL & HORIZON RIGOR: Does train horizon match eval horizon? Are seed
   splits disjoint (Train / Val / Locked Test) with sufficient sample CIs?
6. INSIGHT EXTRACTION: List the top 3 highest-leverage concrete improvements
   (env/mask fix, obs/action split, logit unburying, or cheap override hypothesis)
   surfaced by the trajectories.

Output format:
- VERDICT: PASS or BLOCK
- BLOCKING ANOMALIES (if any, with exact file/metric evidence)
- TOP 3 AGENT INSIGHTS TO ACT ON NEXT
```
