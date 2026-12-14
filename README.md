# GhostRun training lab

The research code behind GhostRun's game players. It contains:

- a GPU reinforcement-learning trainer that runs thousands of NES consoles on one graphics card
- verified reward functions for 12 NES games
- the training configs
- evaluation and recording scripts
- model cards for two Super Mario Bros. players
- result tables and plots

This repository has no game files. You supply your own ROMs.

## How it relates to the GhostRun plugin

The [GhostRun Hermes plugin](https://github.com/kdcyberdude/ghostrun) runs a pipeline: the agent works out a game's reward, trains a player, then rebuilds the game in Three.js by watching that player. The plugin includes a copy of this trainer under `engine/` so it can set up and train new games by itself.

This lab is where that trainer was developed, and it is newer than the plugin's copy:

| In this lab, not yet in the plugin | Where |
|---|---|
| Rollback penalty in the reward for abrupt progress loss, which discourages maze loops. In Python and the CUDA port | `scripts/reward10/reward.py`, `rl/csrc/reward10.cuh` |
| Go-Explore *places* inside levels, focused level training (`--only-levels`) and a native level-clear episode end (`--episode-level-end`) | `rl/places.py`, `rl/train.py`, `rl/csrc/` |
| Lossless 6-bit packing of stored frames (`--obs-pack6`), which cuts pinned host memory for long rollouts by a quarter | `rl/train.py`, `rl/csrc/rlenv.cu` |
| Live terminal dashboard of per-level clear rates | `rl/watch.py` |
| Emulator speed benchmarks and NeSLE-vs-FCEUmm parity tools | `rl/bench/`, `scripts/nesle_check/` |
| Per-level recording of trained players, with replayable controller logs | `scripts/recording/` |
| Route finder (Go-Explore search on the GPU consoles, no network) and a backward curriculum over the routes it finds, for levels plain RL does not solve (mazes) | `rl/explore.py`, `rl/routes.py` |

The plugin has one trainer feature this lab lacks: `--restart-from`. It starts a new run from a checkpoint's weights only, for example after a reward change.

## Training architecture in brief

```
 8,192 NES consoles on the GPU (NeSLE + patch)        reward10 on the GPU (line-by-line port of the Python reward)
 4 frames per decision, button dropout, sticky moves  progress, new level, death, damage, capped score, win, stall
              │ pixels only (240x224 colour numbers)                │ reward never reaches the actor
              ▼                                                     ▼
 Policy: stem + Impoola CNN + SimBa blocks → GRU 512 → masked heads (d-pad, A, B, Start, Select), HL-Gauss value
              │
              ▼
 Recurrent PPO with per-game advantage normalisation, exact resume, background test plays (rl/evaluate.py)
 Exploration: level starts weighted by failure rate, moods with a diversity judge, optional curiosity (RND) and places
```

- **Environment** (`rl/csrc/`, `rl/rlenv.py`): one emulator per CUDA thread. The step makes 4 frames per decision and computes the reward and episode end on the device, then restarts finished games from a boot snapshot or a saved level entrance. A CPU build of the same code is bit-identical and checks the GPU build.
- **Reward** (`scripts/reward10/`): Python is the source of truth. `rl/scripts/gen_reward_consts.py` writes its constants as exact floats for `rl/csrc/reward10.cuh`, and `rl/tests/test_reward_replay.py` checks that Python and C++ agree bit for bit.
- **Policy** (`rl/model.py`): about 6.3M parameters. Its inputs are pixels, past controls and an optional mood; it never sees RAM, a game id or the reward.
- **Trainer** (`rl/train.py`): resumes exactly, including environments, RNG and optimizer. It saves a test play every N minutes (`eval/itN/`: `model.pt`, summary, pads, video).
- **Speed**: on one RTX 5090, about 8,000 to 10,000 decisions per second at 20 to 30% MFU.

## The 12 games

Reward modules are in `scripts/reward10/games/`. The exact reward for each game is in `scripts/reward10/reward_spec.json`. The ROM file names and SHA-256 hashes are in `rl/games_manifest.json`.

| Game | Genre | Levels | What a level is |
|---|---|---|---|
| Super Mario Bros. | platformer | 32 | world-level 1-1 to 8-4 in order |
| Castlevania | platformer | 19 | stage 0 to 18 |
| Contra | run-and-gun shooter | 8 | stage 1 to 8 |
| Excitebike | racing | 6 | challenge race, then main races 1 to 5 |
| Final Mission (S.C.A.T.) | shooter | 5 | stage 1 to 5 |
| Gradius | horizontal shooter | 7 | stage 1 to 7 |
| Kage (Shadow of the Ninja) | action platformer | 15 | stage 1-1 to 5-2 |
| Pac-Man | maze | endless | maze (round) |
| Mike Tyson's Punch-Out!! | boxing | 14 | opponent, Glass Joe to Mike Tyson |
| Tecmo Bowl | American football | 11 | games won this season |
| Tetris | puzzle | endless | speed level |
| The Legend of Zelda | action-adventure | 9 | Triforce pieces held |

## Setup

You need Linux, an NVIDIA GPU with CUDA, `nvcc`, a C++20 compiler and `ffmpeg`.

```bash
pip install -r requirements.txt
bash scripts/setup_nesle.sh            # NeSLE fork at the trainer's pinned commit
export NES_ROM_DIR=/path/to/your/roms  # file names as in rl/games_manifest.json (hashes are checked)
```

Run the CPU checks. The first needs no emulator. The others build the CPU environment and need ROMs:

```bash
python -m pytest tests/test_reward10.py
python rl/tests/test_env_cpu.py
python scripts/reward10/contract.py    # checks every game module, regenerates reward_spec.json
```

## Train

`configs/` holds the exact commands of the published runs. Run them from the repository root.

```bash
configs/smb_baseline.sh       # Mario only, plain recurrent PPO
configs/smb_v2_moods.sh       # the v2 player: moods, level starts, then the hard-level focus (phases listed inside)
configs/twelve_games.sh       # all 12 games in one network
```

Reuse a measured setup for repeat runs. For a new GPU or training workload, compare short trials on a representative checkpoint with the same decision budget and PPO settings. Use `decisions_per_gpu_hour` for training throughput and include startup, checkpoint writes, and evaluation when measuring whole experiment cycles. Compare held-out return and clear rate at the same decision budget when a change affects training behavior.

For the Kage level-0 route curriculum on Kaggle's RTX PRO 6000, six rollout streams reached about 4,496 decisions/s after warm-up and 4,180 decisions/s including startup and checkpoint writes. The matched two-stream run reached 4,313 and 3,827 decisions/s. Use these flags with the curriculum's existing game, route, and run arguments.

```text
--envs-per-game 6144 --steps 64 --minibatch-envs 32 --obs-host 1 --obs-pack6 1
--infer-chunk 1024 --rollout-split 6 --compile 0 --lag 0
```

### Kage play styles

`--play-styles kage` trains one policy with four named episode goals. Initial environments are spread across the
styles. Each environment samples a new style on subsequent resets and keeps it until that attempt ends. The style
ID is an input to the policy. The reward reads game state separately.
Every style earns one point per stage advance and five for the game clear, with a smaller reward for new route or
boss progress. Game over, death-ending attempts, stalls, and time limits carry a one-point penalty.

- **fast** pays a small cost per decision.
- **careful** favors retaining HP at a clear and slightly penalizes observed HP loss outside the thunder attack.
- **equipped** favors melee range and available ammunition at a clear. Range is scaled by its maximum tier and
  ammunition by the pickup size for the current weapon (20 shuriken or five bombs, capped at one).
- **explorer** favors the first visit to each 64-pixel region in the current attempt. A stage is part of the region
  identity. Waiting, repeat visits, and pit reposition frames earn no exploration credit.

The style bonus at a clear is capped at 0.35. Per-decision style costs or bonuses have a discounted absolute bound
of 0.35 over an entire attempt. HP, equipment, and exploration use the state sampled at decision boundaries, so
brief events can be missed and the clear snapshot is the state before the clearing decision. Kage's game over still
ends the episode. If measuring diversity, compare successful plays from the same start, with multiple independent
seeds. Compare completion time, retained HP, equipment, and regions reached alongside the recorded paths. A style
that currently fails can still be selected and recorded.

```bash
python rl/train.py --run runs/rl/kage-styles --games kage --play-styles kage \
    --envs-per-game 64 --steps 64 --total-iters 100 --dropout 0
python rl/evaluate.py runs/rl/kage-styles/ckpt_rank0_latest.pt runs/rl/kage-styles/explorer \
    --style explorer --sample --seed 42
```

Omit `--style` to record all four in the same evaluation. `summary.json` contains native outcome and return as well
as the selected style's return, newly visited regions, and HP and equipment at clears. Training logs record
decisions, clears, wins, and failures by style. A compatible Kage checkpoint can initialize a new style run using
`--init-from`. The existing route curriculum can train tough stage sequences from saved starts. Evaluate again
from power-on to measure complete runs.

#### Eight-style Kage pilot

`--play-styles kage-v2` adds Collector, Boss, Attacker, and Low attacker to the four existing styles.
All eight earn their style bonus at verified clears. The potential term is bounded at 0.12 and cancels
in the discounted return over each complete attempt, including failures. Each clear pays at most 0.35 of
style preference, in addition to native outcome credit.

Style training also charges a small cost on each decision without new route progress, new boss damage, a
stage clear, or a win. The cost exceeds the value of delaying a failure by one decision under discounting.
Stalls and time limits end with the same failure cost as one death. This catches repeated actions and loops
through previously reached states, while attacks that make new boss progress still earn credit. Live metrics
count stalls and verified progress separately for power-on, entrance, and mid-stage starts.

- Fast uses 80% pace and 20% low damage. Careful uses 60% low damage and 40% HP at clear.
- Equipped uses 70% range and 30% ammo at clear. Explorer uses 80% new regions and 20% sampled pickups.
- Collector uses 80% sampled pickups and 20% range. Boss uses 75% fast boss engagement and 25% HP when a boss was encountered.
- Attacker uses 80% confirmed optional kills and 20% pace. Low attacker uses 80% bypass when the optional enemy
  was encountered and 20% HP. The optional roster currently contains only the first-stage harbor sentinel.

Scales are 2,048 decisions for stage pace, 1,024 active boss decisions for boss pace, 16 HP, three range tiers,
20 shuriken or five bombs, 64 new regions, and four sampled pickups. Four-frame samples missed pickups on replay.
Evaluate collection against frame-by-frame counts and compare the two combat styles on matching starts before the sentinel.

The pilot starts from an existing pixel policy with fresh PPO optimizer state. It seeds entrances and midstage
places from a CPU-verified replay. At most half of resets use saved states. All styles can add to and draw from
the same rarity-weighted archive. If all eight finish recent power-on or stage-entrance attempts without improving
their clear frontier, the runner makes one bounded search from an existing replay frontier. Its new states are
replay-verified before admission. Saved attempts end at their current stage clear and measure the remaining section.

The Kaggle pilot attaches the Generalist Gaming Agent competition, requests one RTX PRO 6000, and runs offline.
The `pro6000` profile uses 4,096 environments, 32 decisions per rollout, 32 environments per PPO minibatch,
six rollout streams, and inference chunks up to 1,024. Observations use lossless six-bit packing in pinned host
memory. The previous Kage route curriculum validated this layout family with 6,144 environments. This pilot starts
with 4,096 because archive capture and style scoring add work. GPU utilization, memory and power are sampled in
`gpu.csv`. Live logs also show rollout time, PPO update time, and peak PyTorch GPU memory.

The RTX PRO 6000 throughput benchmark compares the current layout with parallel RAM export and fewer
host-to-device transfers, then tests keeping rollout frames on the GPU. All cases resume the same eight-style
checkpoint and keep the environment count, rollout length, PPO minibatch, and number of candidate save slots
per decision fixed. The benchmark checks emulator output parity before timing. On the eight-style checkpoint,
the GPU-memory layout reached 4,420 decisions/s warm and 4,137 end to end, compared with 935 and 853 for the
baseline. The optimized pinned-memory layout reached 4,358 and 3,478. The GPU-memory layout uses one rollout
stream with six candidate saves per decision. A candidate must improve both steady and end-to-end throughput
to be selected.

In a follow-up throughput test with fresh parallel environments initialized from the same policy and optimizer,
4,096 environments with 32 steps reached 5,080 decisions/s, 8,192 with 16 steps reached 7,549, and 16,384 with
eight steps reached 10,113. Each case used 131,072 decisions per update and 1,024 per minibatch. The largest
case averaged 331 W and peaked at 45.4 GiB of allocated PyTorch memory. These short trials measured speed.
Changing the sequence length changes PPO's learning horizon, so the checkpoint handoff uses the tested
4,096-environment layout.

A second RTX PRO 6000 sweep reached 11,838 decisions/s with 32,768 environments, four steps, and 2,048
decisions per minibatch. It averaged 390 W and peaked at 63.9 GiB of PyTorch memory. Overlapping rollout and
learning reached 11,870 decisions/s and raised peak memory to 84.7 GiB. The 16,384-environment control reached
10,026 decisions/s in the same sweep. All cases used 131,072 decisions per update and six measured updates
including warm-up and checkpoint completion.

The long Kaggle run resumes the full eight-style PPO checkpoint, including the optimizer and the shared archive.
One trainer runs through the session, saves about every ten minutes, and logs rewards, clears, and progress by
playstyle as it trains. Evaluations are run separately on request. The trainer leaves 15 minutes before Kaggle's
12-hour GPU notebook limit for the last checkpoint and output publication. The shared archive keeps collecting
new places during training.

The training host checks Kaggle every 30 minutes and downloads completed checkpoints. A launch requires a
specific predecessor version supplied with `--launch-after`. On the training host, use
`journalctl --user -u ghostrun-kage-style-training.service -n 30` to see checks and checkpoint downloads.

The pilot has ten minutes of trainer time, with setup, search and evaluation accounted for separately.
Use measured after-startup throughput to scale these provisional milestones. The lower planning band below
was for the small smoke layout, and the earlier route benchmark is a reference for the larger profile:

- **1 minute, 6k–60k decisions.** Check finite losses, exposure for each style and valid archive admissions.
- **10 minutes, 60k–600k decisions.** Compare clear counts by start origin and behavior among successful attempts.
  A short pilot may leave the eight styles indistinguishable in held-out play.
- **1 hour, 360k–3.6M decisions.** Compare at least 20 matched entrance attempts per style and look for separation
  with retained clear rates relative to the warm policy.
- **1 day, 8.6M–86M decisions.** If quota permits multiple sessions, repeat across seeds and measure whole-game
  wins from power-on. Learning time for diverse wins is unknown.

A +1 stage clear 576 decisions away contributes about 0.56 to the return at gamma .999, compared with 0.056
at .995. The pilot uses lambda .99 to extend credit assignment. PPO policy loss starts near zero after advantage
centering. Uniform logits over 101 value bins give cross-entropy of about 4.615 nats. In the warm CPU dry run,
value loss started at 6.92 then reached approximately 2.4–2.7, while mean reward was initially about -0.0042
to +0.0017. These are diagnostics from the dry run, and can shift with the mix of start states and clear rates.

Use `kaggle kernels logs --follow OWNER/SLUG` to see per-style exposure and stage clears, archive size, and PPO
diagnostics. `kaggle kernels status OWNER/SLUG` reports the job state. Output includes `ppo/metrics.jsonl`,
`pilot.json`, a checkpoint and same-seed before/after evaluation summaries.

### Hard levels: routes and the backward curriculum

Plain RL from a level's entrance did not solve the maze castles (4-4, 7-4, 8-4), whatever the reward. Two parts fix where episodes start instead:

1. `rl/explore.py` searches every level with save-states and semi-random buttons until a console clears it, and keeps the saved states along that play as the level's *route*. It needs only a game's notion of a place (for SMB: room and 32-pixel position). On one RTX 5090 it cleared all 32 SMB levels in about 6 minutes.
2. `rl/train.py --routes DIR` starts each level's episodes near the end of its route and moves the start towards the entrance as the policy clears the level from there (`rl/routes.py`). Every episode is one attempt at one level. A level's share of episodes is its failure rate from the entrance.

```bash
python rl/explore.py --entrances ENTRANCES.npy --out runs/routes/smb    # ENTRANCES.npy: a run's saved level entrances
python rl/train.py --run runs/rl/NAME --games smb --level-starts 1.0 \
    --routes runs/routes/smb --entrances runs/routes/smb/entrances.npy --init-from CHECKPOINT.pt   # plus the usual flags
python rl/scripts/routes_status.py runs/rl/NAME                         # per level: curriculum position, entrance clear rate
```

To follow a run:

```bash
python rl/watch.py runs/rl/<run>           # live per-level clear rates
python rl/plot_run.py runs/rl/<run>        # progress.png
python rl/evaluate.py runs/rl/<run>/eval/itN/model.pt OUT --games smb   # greedy test play, video and pads
python scripts/summarize_run.py runs/rl/<run> results/tables            # the CSVs in results/
```

To stop cleanly, run `touch runs/rl/<run>/STOP`. Restarting the same command resumes exactly.

## Record the Mario players on all 32 levels

`scripts/record_all_levels.sh` writes an MP4 and a controller log for each level and each model:

- **v2**: every mood plays the level from its saved entrance, and the mood with the most progress is kept. A clear wins first, then the furthest x, then the longest play. A second pass replays the kept moves and checks every pad byte before it renders the video.
- **v1**: the fixed-route-assisted player runs once and the recording is cut per level. The external reference lab or documented PNG-only `pixel-player` supplies the native frames. Clips hold each decision’s final image for its 7/8-frame duration and contain no audio.

```bash
export GHOSTRUN_V2_POLICY=model.pt                     # from kdcyberdude/ghostrun-smb-policy-v2
export GHOSTRUN_V2_STARTS=runs/rl/smb-20261110c-moods/ckpt_rank0_latest.pt   # level entrances (or a cut .npy)
export GHOSTRUN_REFERENCE_LAB=/path/to/run-reference-lab.sh                  # v1's emulator and player
export GHOSTRUN_SMB_ROM=$NES_ROM_DIR/"Super Mario Bros (JU) (PRG 0).nes"
scripts/record_all_levels.sh --dry-run      # checks inputs and tests the writers; loads no model
scripts/record_all_levels.sh --out recordings
```

The output goes to `recordings/v{1,2}/<level>/smb_v{1,2}_<level>.{mp4,actions.json,pads.bin}`, with a `summary.json` for each model. Each action log is JSON with these fields:

- `level`, `model`, `mode`
- `frames`: one NES controller byte per frame
- `actions`: the same stream run-length encoded in the Three.js tools' native-trace bit order, so it replays in `tools/harness/model-play.mjs`
- `start`, `clock`, `result`

See `scripts/recording/action_log.py` for the format and [the v1 capture report](docs/V1_RECORDING.md) for the PNG-only command, verified results, and limitations.

## Models

| | Result | Link |
|---|---|---|
| v1 | Fixed-route-assisted player; fresh capture visited all 32 levels and reached the Princess room; ending-text win not verified | [kdcyberdude/ghostrun-smb-policy-v1](https://huggingface.co/kdcyberdude/ghostrun-smb-policy-v1) |
| v2 | RL only, 8 moods, partly trained; best power-on run reached 4-4 | [kdcyberdude/ghostrun-smb-policy-v2](https://huggingface.co/kdcyberdude/ghostrun-smb-policy-v2) |

The full model cards are in [models/README.md](models/README.md). `scripts/upload_models.sh` publishes both.

## Results

- `results/plots/`: training progress for Mario v2 and the Mario baseline.
- `results/tables/`:
  - every test play (`*_eval_history.csv`)
  - training curves (`*_training.csv`)
  - v2's per-level clear rates (`smb_v2_moods_level_clear.csv`)
  - the greedy check on 4-4, 7-4, 8-3 and 8-4 (`smb_v2_hard_levels_check.json`)

## Layout

```
rl/                 trainer, model, environment (csrc/ CUDA + CPU), route finder, evaluation, ONNX player export, tests
scripts/reward10/   reward functions for the 12 games, contract checker, reward_spec.json
scripts/nesle_check NeSLE host wrapper and parity tools against FCEUmm
scripts/recording/  per-level recording of the Mario players
configs/            training commands of the published runs
models/             model cards; v1 architecture
data/routes/        v1's recorded all-32 controller route
results/            plots and tables
third_party/        NeSLE extensions patch and licences
```

## Licence

MIT, see [LICENSE](LICENSE). Third-party parts are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
