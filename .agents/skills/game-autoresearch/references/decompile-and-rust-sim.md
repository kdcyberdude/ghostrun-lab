# Decompile, Native/Web Wrapping & Fast Rust Simulator

Use this guide in **Phase 1** to decide whether to **wrap an existing game**
or **build a clean-room Rust simulator**, and how to make it fast and verified.

---

## 1. Path C: Existing Web Games & Open-Source Native Games (Assess First!)

Many targets — browser/JS/TS/WASM games, open-source C++/Go/Rust engines, or
deterministic emulators — **already have runnable native code**. Never rewrite
into Rust blindly before measuring whether the existing code is fast enough.

### Rewrite vs. Wrap Assessment Checklist
1. **Can the simulation step without a browser/window/GPU renderer?**
   - *Web games (JS/TS):* Check if game state/rules can run headlessly in Node,
     Bun, or V8 (or compiled WASM) without DOM/Canvas/WebAudio calls.
   - *Open-source native engines (C++/Go/Rust):* Check if a headless mode or
     small bridge patch can drive ticks directly from localhost.
2. **Measure pure headless throughput first (10-minute benchmark):**
   - Measure steps/s across `1..32` workers on CPU.
   - Compare against your target training budget: if native/Node stepping
     already hits **>= 5,000–10,000+ steps/s** (or keeps GPU utilization high
     without starving training), **wrap it instead of rewriting**.
   - If the native code is single-threaded, tangled with browser DOM/physics,
     leaks memory on reset, or stays stuck at hundreds of steps/s → **extract
     its rules/data tables into a clean headless Rust simulator** and use the
     original game as your differential parity oracle.
   - **Hard Freeze Gate Before Rewriting:** Never launch a parallel Rust rewrite
     of a runnable native/production server *before* `GAME_ONTOLOGY.md`, the
     full human action space, and Phase 2's Truth Gate invariants (reachability,
     zero-takeover, zero-cheat) are locked — otherwise every rule/mask fix
     triggers days of parity churn.
3. **Embed a binary & schema SHA lock:** Export `engine_git_sha()` and
   `obs_schema_hash()` from the native/WASM bridge so training and remote
   evaluation scripts abort loudly on binary mismatch across machines.

### Clean Wrapping Pattern (When Native/Web Code Wins)
- **Local process / headless bridge:** Expose a minimal JSONL or binary
  request/response protocol (`hello` capabilities, `reset`, `step`, `observe`,
  `save_state`).
- **Optimistic concurrency / state-version checks:** Pass `expectedVersion` on
  every action so drifted or stale calls fail loudly instead of silently
  corrupting rollouts.
- **Leak-free isolated resets:** Give each parallel worker its own temporary
  data directory and port (or clean VM/isolate), resetting from an immutable
  baseline snapshot.
- **Engine-validated candidate actions:** When action spaces are large, let the
  engine emit valid candidates + masks so policies cannot submit illegal moves.
- **Automated acceptance fingerprint test:** Verify `reset → pause → SHA-256
  state fingerprint → real actions with exact tick deltas → reset → identical
  SHA-256 fingerprint` before training.

---

## 2. Path A: Local Decompilation & Clean-Room IP Hygiene

When targeting a closed-source game you legally own locally, inspect it
strictly on your machine, comply with applicable local laws and license terms,
never bypass DRM, anti-cheat, or online-service protections, and **never commit
or redistribute copyrighted game code, binaries, or assets**.

| Engine / Runtime | How to Inspect Locally | Data / Asset Strategy | Parity Difficulty |
|---|---|---|---|
| **Unity Mono** (`Assembly-CSharp.dll`) | `ilspycmd -p Assembly-CSharp.dll -o .game_data/decompiled/` | Plain XML/JSON defs + `UnityPy` for sprites | **Very clean** — unobfuscated C#, muted headless `-batchmode -nographics -nosound` bridge mod |
| **XNA / MonoGame / .NET** (`*.exe`) | `ilspycmd -p Game.exe -o .game_data/decompiled/` | XNA `.xnb` decoder + live server oracle | **Very clean** — exact C# logic & RNG |
| **Java / Lua / GDScript / JS** | `cfr`/`jadx` for JARs; direct inspection for scripts | Plain-text scripts/JSON inside bundle | **Clean** — small state spaces, fast port |
| **Source 2 / C++ + Scripts** | Parse `.vdata`/`.lua`/`.sjson` directly; `Source2Viewer-CLI` | Exact data tables; approximate or instrument C++ physics | **Medium–Hard** — 100% authentic tables, harder bit-exact physics |

### Clean-Room Repository Rules
- Keep all decompiled source, game binaries, and extracted sprites/audio inside
  gitignored `.game_data/`.
- Commit only your clean-room simulator, clean extracted numeric rule tables
  (or local extractor script), and user-side texture extractors.
- Never commit private evaluation seeds, API keys, or cloud credentials.

---

## 3. Canonical 5-Crate Rust Simulator Architecture

```text
Cargo.toml               # workspace (release: opt-level=3, lto="thin", panic="abort")
crates/
├── <game>-defs/         # Baked Data-Oriented Design: parse XML/JSON once into dense u16 arrays
├── <game>-sim/          # Pure deterministic headless core, flat grids/SoA, mutator, save I/O
├── <game>-env/          # VecEnv, CoW Arc snapshots, custom spin-wait FastPool, scripted bots
├── <game>-py/           # Zero-JSON #[repr(C)] C-ABI writing into caller-owned pinned buffers
└── <game>-viewer/       # Zero-dep local HTTP server for the HTML5 visual replay verifier
reference/               # Local muted live-game differential oracle (never shipped to prod)
```

- **Baked Data-Oriented Design:** Parse game definitions once at startup into
  contiguous `Vec`s indexed by typed dense `u16` IDs (`ThingDefId(u16)`,
  `NpcDefId(u16)`). Avoid both C#-style runtime OOP (`HashMap<String>`) and
  30,000 lines of hand-hardcoded constants.
- **Parallel Visual Verifier Track:** Immediately after `.game_data/` is
  extracted and the replay/frame schema is frozen, spawn a parallel subagent to
  build `<game>-viewer`, `web/`, and `scripts/extract_textures.py` — see
  [visual-replay-verifier.md](visual-replay-verifier.md).

---

## 4. Side-Track Master Rust Builder & Parallel Subagent Swarm

Recreating a complex game simulator sequentially with a single agent is slow and
prone to context overload. Whenever you choose to build a Rust simulator —
either in **Path A (local decompile)** or in **Path C (once `GAME_ONTOLOGY.md`
and Phase 2's Truth Gate are frozen and profiling confirms sim SPS is a
bottleneck)** — run a dedicated **Master Rust Builder Agent** on an **isolated
side track** (separate git worktree/branch, e.g., `rust-sim-port`) so it builds
at maximum speed without ever blocking or destabilizing the Main RL thread.

### 3-Wave Master-Worker Reconstruction Protocol

```text
Master Rust Builder Agent (isolated side worktree: rust-sim-port)
  ├── Wave 1 (Parallel Read-Only Codebase Audit — 5–6 subagents):
  │     ├── Defs & Data-Tables Reader     (XML/JSON/CSV/binary -> dense u16 schema)
  │     ├── World, Map & Pathfind Reader  (grid, collision, FoW, spatial queries)
  │     ├── Economy & Progression Reader  (resources, buildings, tech, shops, limits)
  │     ├── Combat, Physics & AI Reader   (damage, cooldowns, NPCs, ZERO_CHEAT AI)
  │     └── Lifecycle, RNG & I/O Reader   (PRNG, scheduler/FSM, win/loss, snapshots)
  │
  ├── Wave 2 (Master Interface Freeze — Single Source of Truth):
  │     Lock Cargo workspace, dense u16 IDs, WorldState structs, module traits,
  │     obs/mask #[repr(C)] C-ABI + engine_git_sha/obs_schema_hash, & oracle schema
  │
  └── Wave 3 (Parallel Module Reconstruction + Continuous Parity Swarm):
        ├── Worker Subagents (disjoint files/crates: defs, world, economy, combat/AI, env+FFI)
        ├── Dedicated Parity & Oracle Verifier Subagent (active differential probes vs real game)
        └── Parallel Visual Verifier Subagent (Track B: <game>-viewer + 100%-real-asset HTML5 UI)
```

1. **Wave 1 — Parallel Codebase Scan:** Master spawns read-only subagents in
   parallel across every subsystem of `.game_data/decompiled/` or the native
   source repo. Each subagent produces exact formulas, edge cases, constants,
   and `file:line` citations for its subsystem — eliminating single-context
   truncation.
2. **Wave 2 — Master Interface Freeze (Zero Merge Collisions):** Before any
   worker writes implementation code, the Master Agent commits compiling
   skeleton crates with **locked shared types** (`<game>-defs` IDs, `<game>-sim`
   `WorldState` fields & subsystem method signatures, `<game>-env` obs/mask
   layout, `<game>-py` C-ABI + `engine_git_sha()`/`obs_schema_hash()`, and the
   oracle comparison schema).
3. **Wave 3 — Parallel Reconstruction & Continuous Differential Parity:**
   - Master fans out **disjoint worker subagents** across crates/modules so
     parsing, world/pathfinding, economy, combat/AI, and `FastPool`/C-ABI are
     reconstructed simultaneously.
   - Simultaneously, a **dedicated Parity & Oracle Verifier subagent** runs
     active differential oracle checks against the real game / native server
     (static table fingerprints, combat/economy micro-traces, full-horizon
     rollouts) and routes exact divergence traces straight back to the owning
     worker until `0` blocking mismatches remain.
   - *(If your model adapter does not support parallel subagents, run Waves 1–3
     sequentially while keeping the exact same frozen-interface discipline.)*
4. **Strict Handoff Gate Back to Main RL:** Keep Main RL running on the wrapped
   native/web server (Path C) while the side-track Rust swarm builds. Only cut
   training/eval over to Rust after the Master Rust Builder delivers:
   **(a)** 100% pass on Section 7 invariants + differential oracle parity,
   **(b)** 100% pass on Phase 2's `tests/truth_gate.py`, and
   **(c)** verified end-to-end SPS speedup over native.

---

## 5. Phased Build & Live Differential Oracle Parity

1. **Measure the real game's uncapped headless tick rate first** so every
   speedup multiple is grounded in reality.
2. **Build a vertical slice + end-to-end scripted bot early:** Port exact RNG,
   calendar/tick cadence, and minimal playable loop first; prove a scripted bot
   can beat the game through the public RL action API (zero debug cheats).
3. **Run active differential oracle probes (not just idle frames):**
   - Avoid the **Shallow Passive Oracle** (checking only a few idle frames) and
     the **Library Parity Illusion** (unit-testing standalone functions while
     the live tick loop still calls placeholders).
   - Compare static table fingerprints, active multi-tick trajectories (combat,
     physics, economy, crafting, liquids/power), Monte Carlo trials for
     stochastic formulas, and bidirectional native save-file round-trips where
     applicable.

---

## 6. High-Throughput Rust Optimization Playbook (100% Bit-Exact)

Keep speed commits separate from feature commits so regressions are never
masked. Gate every optimization with the invariants in Section 7.

- **Exact discrete-event jump scheduling:** Skip empty ticks via linear scan
  (small entity counts) or a fixed-size O(1) bitset timing wheel (`trailing_zeros`)
  with multi-cell walk jumps (10×–40× faster than tick-by-tick loops).
- **Copy-on-Write (`Arc`) snapshots:** Wrap large static/map arrays in CoW
  containers so episode resets copy tiny headers (`<1 µs`) and allocate only on
  mutation.
- **Custom spin-wait `FastPool`:** Replace `rayon` on short per-step parallel
  batches to remove wakeup/barrier overhead; align per-worker stamps to 128-byte
  cache lines, release the Python GIL during FFI, and respect container cgroup
  CPU quotas / P-core counts.
- **L1-resident SoA & sparse dirty caches:** Pack hot entity fields into small
  contiguous structs, keep job/action types `Copy` (zero `String` clones), use
  flat generation-stamped pathfinding scratch buffers, and scan only active
  entities/buildings.
- **Zero-JSON C-ABI + compiler flags:** Write observations, masks, rewards, and
  dones directly into caller-owned NumPy/CUDA-pinned buffers. Build Linux cloud
  binaries with `RUSTFLAGS="-C target-cpu=x86-64-v3"` (AVX2) and local builds
  with `target-cpu=native`.
- **BYOG acceleration rule (Amdahl's Law):** Profile where CPU time actually
  goes before rewriting rules. Removing debug logging/stacktraces and
  HTTP/protobuf/JSON IPC loops often recovers 5×–20× immediately.

---

## 7. Mandatory Simulator Invariants

1. **Scheduler bit-exactness:** `step_ticks(N) == N × step_single_tick()` across
   peaceful, combat, high-entity, and multi-biome soaks.
2. **Parallel determinism:** Multi-threaded `VecEnv` output == sequential
   execution across odd and large env counts (`1, 3, 7, 16, 32, 64`).
3. **Cross-architecture determinism:** Local ARM64 and cloud Linux `x86-64`
   produce identical state fingerprints.
4. **Cache & state integrity (`verify_invariants()`):** Fuzz randomized actions
   and snapshot resets, asserting all caches match uncached truth with zero
   NaNs, Infs, or dangling IDs.
5. **Version-lock checkpoints on parity fixes:** Whenever simulator mechanics
   change, namespace new checkpoint folders and rebuild bindings + viewer in
   lockstep.
