# Kaggle access

For host-side Kaggle commands in this project, use `scripts/kaggle-bin/kaggle`.
It reads the checkout's private `.kaggle/access_token`. Host scripts using the
Python API must call `kaggle_project.configure()` before importing `kaggle`.
If the project token is unavailable, leave Kaggle jobs paused. Scope credentials
to this checkout and keep them out of Git, notebook uploads, and logs.

# Objective (whole project)

One model that, in a single episode from power-on until game over (lives carry
over; no resets or saved starts), plays and wins every level in every play
style (Kage: all 15 stages x 8 styles). Second objective: reach it as fast as
possible. Training recipe, learning rates, architecture, reward function,
mega-kernels and GPU utilisation are all open choices in service of that.
Per-stage practice is only a means; measure progress by power-on
single-episode depth and wins per style.

# Play-style diversity standard (default for all games)

Style diversity must be visually unmistakable across the entire gameplay —
not single-stage tricks or small 10% deltas:
- Witness-verify every measured gameplay factor before optimizing or reporting
  it (e.g., independent no-attack control for enemy kills, non-farmable unique
  IDs, exact RAM/FactorReader checks).
- Optimize for dramatic full-game contrast across every stage (e.g., attacker
  kills most enemies across all stages vs. low-attacker bypassing almost all of
  them; fast visibly speedruns; careful minimizes total damage and protects HP;
  explorer sweeps upper/lower/side map regions; collector/equipped/boss push
  their respective extremes).
- Gate training and final evaluation on a full-game diversity audit showing
  every style is a clear #1 on its defining factor with strong contrast spread.

# Core research skills

Use `.agents/skills/game-autoresearch` frequently for RL research,
environment/reward changes, throughput profiling, and training campaigns
in this repository:
- Run deep game-rules/mechanics scans (`GAME_ONTOLOGY.md`) and local `$0`
  adversarial truth-gate checks before launching major training runs.
- Profile bottlenecks early (`scripts/profile_bottleneck.py`) and reuse
  FastStack primitives (`assets/fast_rl_primitives.py`) before scaling compute.
- Run behavioral forensics (4-table Behavior Runner) at key milestones and
  spawn a fresh-context `BehaviorChecker` red-team subagent before major
  launches or SOTA claims.
