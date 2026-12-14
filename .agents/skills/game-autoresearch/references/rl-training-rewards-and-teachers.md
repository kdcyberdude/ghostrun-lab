# Trace Router, Surgical Overrides, BC, Outcome RL & Masking

Use this guide in **Phases 2, 4, and 5**. It routes training strategy by
**trace availability**, **horizon length**, and **exact behavioral bottleneck**
— avoiding both blind multi-GPU reward shaping and scripted-teacher ceilings.

---

## 1. Day-0 Trace & Horizon Router (Pick the Fastest Honest Path)

Before writing a single reward weight or scripted bot, consult
`GAME_ONTOLOGY.md`'s **Trace Availability Verdict** and **True Horizon**:

| Regime | Recommended Path | Why |
|---|---|---|
| **1. Traces Available** *(human replays, server match logs, or strong existing AI)* | **Collect & filter winning/elite traces → Imitation Learning (BC) → Behavior Runner retention check → Untethered Outcome RL (`kl → 0`) + PFSP + Exploiters** | Shortcut past months of reward engineering: BC supplies the human macro & action-space skeleton immediately, and pure-outcome RL + Exploiters push past human ceilings. |
| **2. Zero Traces + Short / Reactive Horizon** | **Pass Truth Gate → Scratch RL** (PPO / recurrent PPO + self-play for PvP) | Credit assignment is short enough that clean terminal/minimal shaping discovers strong play directly without heuristic bias. |
| **3. Zero Traces + Long-Horizon / Sparse Cliff** | **Cheap `$5–$15` Surgical-Override Hypothesis Compass → Route by Bottleneck (Section 2 below) → Untethered True-Horizon Outcome RL + PFSP + Exploiters** | Blind random exploration cannot discover 300-step saving/build chains, while giant `if/else` teachers create a BC ceiling. Test cheaply, fix root causes, then unleash pure RL. |

*Non-prescriptive rule:* Keep PPO + BC as the reliable baseline, not a rigid
mandate. Let the agent adopt recurrent memory, tree search, evolutionary search,
or supervised auxiliary heads whenever they beat the baseline on stratified
unseen validation seeds.

---

## 2. Long-Horizon Zero-Trace Routing (Avoid Both Blind PPO & Teacher Ceilings)

When improving a policy on a long-horizon zero-trace game, **do not run
`Override → Offline BC → KL-Tethered PPO` blindly for every problem.** Offline
BC typically retains only ~70–85% of a script and KL-to-BC actively pulls RL
back down toward the script's ceiling. Instead, route each bottleneck to its
cleanest fix:

| Bottleneck Surfaced by Behavior Runner | Cleanest, Highest-Ceiling Loop |
|---|---|
| **A. Broken rewards, masks, or silent self-sabotage** | **Fix env/mask + Truth Gate → Straight to Online RL** *(skip ablation & BC completely)*. |
| **B. Dead / underused single verb** *(1-step decision buried at `logit < -12`)* | **Quick `$5` override screen** (verify strategic value) → **Surgical Logit Unburying** (reset buried verb bias toward `0` at RL init) + **Online RL**. *Never* apply blunt global `z_loss` across all verbs (which destroys sharp learned policies). |
| **C. Multi-hour sparse exploration cliff** *(many-step chain with `~0` random discovery probability)* | **`$5–$15` surgical-override proof** (verify the strategy actually clears the cliff & wins on mirrored gauntlets) → **Minimal Kickstart BC** (or decaying teacher kickstart `p_teacher: 0.5 → 0.0`) *solely* to enter the survival/win basin → **Zero-Script Retention Check** → **Drop KL tether (`kl → 0`)**. |
| **D. Breaking past human / scripted ceilings** | **Pure-Outcome True-Horizon RL (`dense → 0`, `kl → 0`) + PFSP Pool (pinned historical kings) + Dedicated Exploiter** (frozen main agent opponent, `kl = 0`) → **Fold frozen Exploiter into PFSP** and harden. |

### Cheap Surgical-Override Hypothesis Screening (`$5–$15` Loop)
1. Write 2–6 concrete gameplay hypotheses grounded in `GAME_ONTOLOGY.md` (e.g.,
   *"save scarce resource for a late-tier upgrade"*, *"build frontline vision"*).
2. Implement each as a lightweight 10–30 line runtime override wrapper on top of
   the current SOTA neural checkpoint (**zero retraining**).
3. Run mirrored, **team-aligned** full-horizon gauntlets across **all map/mode
   groups**, and inspect the **4-Table Behavior Runner** output:
   - Did every override actually fire (`ovr_count > 0`)? If `0`, stop — you
     found an engine/mask bug!
   - Did it actually win on every map group, or win Map A while collapsing on
     Map B?

---

## 3. Environment Interface: Horizon Parity, Observations & Masks

### Keep Mechanics & Horizon Real
- **Horizon Parity (Non-Negotiable):** Train on the **true evaluation horizon**
  (`0 → T_end`). Training on truncated early-game chunks Goodharts short-term
  proxies and collapses on late-game objectives. For very long games, use
  **Episode-0 snapshot staggering** (mixing `t=0` starts with quality-filtered
  on-policy mid-game snapshots from winning/healthy games — never poisoned
  near-dead snapshots).
- Avoid fake macro shortcuts that turn the policy into a button-presser over a
  hardcoded bot. For real-time strategy or colony sims with idle periods, use an
  **event-driven clock** (0-tick planning pauses + fast time-skip / idle-night
  skip that auto-interrupts on crises/combat).
- **Force desired behaviors via physics, not hackable bribes:** Make core skills
  physically necessary rather than paying small per-click bonuses.

### Fix Action/Obs Factorization *Before* Throwing PPO at Retention Gaps
When a pure-neural BC student leaks resources or drops milestones relative to
its teacher, **do NOT throw PPO at it first** — inspect the Behavior Runner's
resource-drain and verb tables:
- **Action conflation:** If one overloaded button executes both high-value and
  junk upgrades (leaking scarce resources), **split the verb or argument**.
- **Observation aliasing:** If distinct resource nodes, threats, or structures
  share a spatial channel, **separate the channels**.
- **Cross-map conflict:** If different maps/queues require opposite tempos,
  **condition the network explicitly on map/ruleset ID** (or train per-ruleset
  specialists routed at inference).
- **Preserve local spatial precision:** Pair an un-pooled local crop (or 1:1
  U-Net with `(x, y)` coordinates) with wide context and entity vectors.
- **Separate Critic trunk (or CTDE Omni-Critic):** Giving the Critic its own
  encoder (and privileged training-time info in partially observable games)
  stabilizes value targets without leaking into the actor.
- **Block 0-tick loops & fix step-boundary cooldowns:** Mask idempotent toggles;
  always check `cooldown < ticks_per_step` (never `== 0`); mask conditional
  sub-head gradients on steps where that sub-action did not fire.

---

## 4. Reward Shaping & Anti-Hacking Principles

Scalar returns routinely go up while actual play gets worse. Guard upfront:

1. **Audit built-in score & terminal gradients first:** Never blindly copy a
   native score, and verify terminal outcomes actually separate winners from
   losers (e.g., never pay an identical flat penalty to all seats on time-limit
   draws — use zero-sum rank or objective-aligned terminal rewards).
2. **Shadow-log candidate reward terms before activating them:** Inspect their
   natural scale and side effects across baseline traces before enabling them.
3. **Scale continuous rewards strictly by `dt_sim_time`:** Pay `0` continuous
   reward on 0-tick planning actions.
4. **Pay milestones once on valid completed high-water marks (HWM):** Never pay
   for placing/destroying blueprints; pay once on valid completion.
5. **Close truncation & zombie-seat loopholes:** Pay `0` terminal bonus on
   unnatural truncation, guarantee terminal reward fires **at most once** per
   agent, and zero out dead/padded seats via `alive_mask`.
6. **Anneal dense proxies once macro is alive:** Once BC or early RL has
   entered the winning basin, shrink dense shaping toward `0` so pure win/loss
   outcome drives superhuman play.

---

## 5. Imitation (BC) & RL Stabilization Checklist

1. **Deterministic teachers / filtered traces:** Remove hidden RNG coin flips
   from scripted teachers (which blur spatial BC logits) and filter human/bot
   BC datasets to **winning / elite trajectories**.
2. **Handle class imbalance & masked targets in BC:** Upweight rare
   high-leverage planning/build actions against wait/no-op; pass
   `ignore_index=-100` for masked/illegal targets so `-1e9` logits never NaN.
3. **Avoid off-policy DAgger on stateful-queue teachers:** Use clean BC +
   Winning-Only Filtered Expert Iteration (or strictly Markovian experts).
4. **Stabilize the BC → RL handoff:**
   - Short **Critic-only warmup** (frozen actor, Huber value loss) so initial
     critic shock does not wipe out BC weights.
   - **Stagger initial env resets** across episode phases so parallel envs do
     not hit a mid-game crisis in the same batch.
   - **Tick-aware discounting** ($\gamma_t = \gamma_0^{\Delta t / \Delta t_{\text{ref}}}$)
     whenever actions span variable tick counts.
   - **Decay KL anchors quickly (`kl → 0`):** Only use Forward-KL briefly if
     needed to survive early critic shock; drop it before chasing superhuman
     play.
   - **Prevent self-play collapse:** Maintain a **PFSP pool** of pinned
     historical kings + fair baselines, and run periodic **Exploiter** passes
     (`kl = 0` against frozen main agent) folded back into PFSP.

---

## 6. Continuous Behavior Runner & Visual Replay Forensics

Run `scripts/behavior_runner.py` (see
[deep-rules-scan-and-behavior-checker.md](deep-rules-scan-and-behavior-checker.md))
alongside the local HTML5 visual verifier (see
[visual-replay-verifier.md](visual-replay-verifier.md)) at **every milestone**
(Override Screen → Post-BC → 15-min RL Stop-Loss → Mid Train → Final):
- Execution & takeover health (`action_ok%`, `takeover_rate == 0%`, override fire
  counts)
- Top resource drains by verb
- Milestone attainment vs. map ceiling + dead/buried verb logit census
- Stratified per-map/mode scorecard + uncherry-picked single-seat traces
