# Modal `L40S`/`H100` Defaults, FastStack & Early Throughput Profiling

Use this guide in **Phase 3** (and again in **Phase 5** whenever mechanics or
models change). **Optimize and benchmark throughput BEFORE launching long
training runs.**

---

## 1. Compute Default: Modal `L40S` and `H100` (Plus Multi-Tier Scaling)

Default to **Modal** with **NVIDIA `L40S`** and **`H100`** GPUs for cloud
training (plus local CPU/MPS for `$0` smoke tests). Only scale up to multi-node
**`H200` / `B200`** fleets or add an owned `$0` GPU cluster (e.g., local multi-GPU
box) once profiling proves it wins on **`$/1M steps`** or wall-clock turnaround.

### Hard Pre-Optimization Gates (Save Thousands Before Scaling)
- **No premature engine rewrites:** Never start a parallel Rust/C++ rewrite of a
  working wrapped native/web server until `GAME_ONTOLOGY.md` and Phase 2's
  `truth_gate.py` are frozen *and* profiling proves raw sim SPS (not env bugs or
  strategy discovery) is the sole bottleneck.
- **No "patch-and-pray" full sends (`>$20`):** After any gameplay, reward, or
  mask fix, run a **2-minute `$0` local behavioral trace** proving the target
  mechanic fires (`count > 0`) with zero regressions before launching multi-GPU
  RL.
- **Binary & schema SHA lock across machines:** Embed `git_sha + obs_schema_hash`
  in every compiled `.so`/`.dylib`/WASM library and assert exact equality before
  training or remote evaluation so stale remote binaries can never silently
  zero new observation channels.

### Why Compare `L40S` vs. `H100` Early (Never Guess by Hourly Price!)
Always run a **2-minute speed & cost comparison** across `L40S` and `H100`
(with matched CPU counts, e.g. `16–64` vCPU) before scaling up, optimizing for
**`$/1M steps`** — NOT hourly rate:
- **Compute / memory-bandwidth bound models** (e.g. spatial U-Nets, larger
  Transformers): `H100` (`3.35 TB/s`) often runs **2×–4× faster AND 30–50%
  cheaper per 1M steps** than `L40S` (`864 GB/s`) or `L4` (`300 GB/s`).
- **Smaller / moderate policies or balanced sims:** `L40S` often gives the best
  `$/1M steps` (20–38% cheaper per sample than `H100` when the GPU is not
  saturated).
- **CPU-sim-bound workloads (`sim_wait > 60%`):** Upgrading to a bigger single
  GPU leaves it idle! First profile/speed up the simulator or increase vCPUs;
  if still CPU-bound at 64 vCPU, scale horizontally across multiple Modal
  containers (`W × (GPU + 64c)`) rather than paying for an idle H100.
- **Cheap parallel fan-out:** Use Modal **CPU-only `.map()` workers** (e.g.
  `8× 32 vCPU`) for scripted teacher BC shard generation and parallel unseen
  evaluation — pennies and 3–5 minutes instead of tying up an H100.

Run [../scripts/profile_bottleneck.py](../scripts/profile_bottleneck.py) on
every 2-minute benchmark (`pure_sim_sps`, `ppo_sps`, `sim_wait_sec`,
`gpu_upd_sec`, `eval_sec`, `hourly_usd`) to see exact `$/1M steps`, bottleneck
class, and Amdahl's Law ceilings before committing real budget.

---

## 2. Modal Operational Playbook (Must-Follow Rules)

1. **Order Modal image layers so trainer edits stay instant:**
   ```python
   image = (
       modal.Image.from_registry("rust:1.83-slim", add_python="3.12")
       .apt_install("build-essential", "pkg-config")
       .pip_install("torch", "numpy")
       # 1. Copy Rust/sim sources & data tables ONLY (exclude target/, Textures/, decompiled/, replays/)
       .add_local_dir("crates", "/app/crates", copy=True, ignore=["**/target/**"])
       .add_local_file("Cargo.toml", "/app/Cargo.toml", copy=True)
       .add_local_file("Cargo.lock", "/app/Cargo.lock", copy=True)
       # 2. Build optimized Linux x86-64 AVX2 bindings BEFORE adding Python trainers
       .run_commands(
           'RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --manifest-path /app/Cargo.toml'
       )
       # 3. Add frequently edited Python training code LAST (zero Rust rebuild on trainer edits!)
       .add_local_dir("training", "/app/training")
   )
   ```
2. **Always persist checkpoints mid-run to a Modal Volume (`/vol`):**
   - Save both `best.pt` and `last.pt` atomically (`write .tmp → os.replace`)
     and call `vol.commit()` after each eval milestone.
   - Never return checkpoints only at function exit — early-canceling a run or
     a network blip will otherwise lose trained weights.
   - Download large artifacts from the Volume *after* the GPU container exits
     so slow links never burn paid GPU minutes.
3. **Launch long runs detached (never depend on a laptop staying awake):**
   - Use `modal run --detach ...` or `fn.spawn(...)` + polling (`FunctionCall`
     IDs). A sleeping laptop or flaky Wi-Fi must never abort a paid training run.
4. **Match `cpu` / `memory` reservations to real load:**
   - Modal bills `max(reservation, actual)` every second (and Sandboxes cost
     more per CPU/RAM than Functions). Keep idle helper/coordinator boxes at
     minimal reservations (`0.125–0.25 CPU / 128 MiB–1 GiB`) with higher free
     burst limits.
   - Avoid pinning narrow regions (e.g. `us-west`) unless required — region
     surcharges can add up to +75% cost.
5. **Parallel worktree safety:**
   - If running parallel tracks in git worktrees, give each track its own Modal
     app name, Volume (or namespaced `/vol/<track>/` path), and budget ledger,
     and resolve gitignored `.game_data/` with a parent-repo fallback.
6. **Compare GPUs on matched update indices (excluding compile warmup):**
   - Measure steady-state SPS after `torch.compile` warmup on identical update
     counts so compile latency or changing episode lengths do not skew `L40S`
     vs `H100` comparisons.
7. **15-Minute Behavioral Stop-Loss & Straggler Cleanup (Mandatory on `>$20` Runs):**
   - Save checkpoints every ~5–15 minutes and trigger **decoupled async evals**
     (0% GPU stall on training workers).
   - At minute 10–15 (first early checkpoints), pull the early checkpoint, run a
     fast **Behavior Runner** trace, and **immediately `modal app stop`** if:
     - `takeover_rate > 0` or `action_ok < 95%`,
     - core macro milestones from `GAME_ONTOLOGY.md` collapse, or
     - policy entropy collapses (`< 0.10`), explodes (`> 1.5`), or logits spike
       (`|logit_max| > 20`).
   - The moment Worker 0 commits the final target checkpoint & summary to `/vol`,
     **stop straggler containers immediately** so trailing workers never burn
     idle GPU minutes.

---

## 3. The 8-Point PyTorch FastStack Checklist

Once your simulator is fast, an unoptimized eager FP32 Python loop typically
spends **80%–93%** of wall time in Python/sync overhead (making `L40S` and
`H100` look equally slow). Reuse [../assets/fast_rl_primitives.py](../assets/fast_rl_primitives.py):

1. **BF16 Tensor Cores + TF32 + `channels_last` (NHWC):** Enable
   `set_float32_matmul_precision("high")`, `allow_tf32 = True`,
   `cudnn.benchmark = True`, `autocast("cuda", dtype=torch.bfloat16)`, and
   allocate spatial rollout buffers natively in NHWC to avoid per-minibatch
   layout transposes.
2. **Replace `torch.distributions.Categorical`:** Use fused `F.log_softmax` +
   CUDA-Graph-safe Gumbel-Max sampling and NaN-proof entropy (eliminates CPU
   validation syncs).
3. **Split `torch.compile`:** `mode="reduce-overhead"` (CUDA Graphs) for
   rollout inference + `mode="default"` for the PPO update step +
   `Adam(..., fused=True)` + 0-D GPU tensor LR (prevents Dynamo recompiles on
   LR decay).
4. **Zero per-step CPU↔GPU syncs:** No `.item()`, `np.random.shuffle()`, or
   pageable `torch.from_numpy(...).to(device)` inside the inner loop. Keep
   `randperm`, GAE, and static masks (`register_buffer`) on GPU.
5. **Zero-copy pinned host buffers (`pin_memory=True`):** Pass `.numpy()` views
   of CUDA-pinned host tensors directly into your Rust/C-ABI step call, then
   copy with `non_blocking=True`.
6. **Strict on-policy `AsyncDoubleBuffer`:** Split `N` envs into 2 halves (`0`
   and `1`). Use a `cuda.Event` + 1 background thread so GIL-free native
   stepping on half `0` runs concurrently with GPU inference on half `1`.
7. **Lean spatial conditioning:** Prefer FiLM (`gamma * feat + beta`) over
   broadcasting scalar channels across `(H, W)` (~4× fewer Conv2d FLOPs).
8. **Decouple blocking evals:** Inline multi-hundred-episode evaluations inside
   the training loop easily steal 20–30% of GPU wall time; run evals on a clean
   cadence, with compiled inference, or on separate cheap CPU/Modal workers.

### Note on Multi-Container Scaling & External Libraries
- **Don't blindly wrap a native Rust `FastPool` inside PufferLib** — wrapping a
  native C-ABI pool in a Python/flat-byte emulation layer usually adds overhead.
  Keep your native pool and adopt the GPU FastStack optimizations above.
- **Multi-container weight averaging (FedPPO):** Avoid lossy 7-bit BF16 packing
  when syncing weights across containers on precision-sensitive discrete spatial
  tasks; use clean FP32 weight sync (or finish precision fine-tuning on a single
  `H100` with TF32).
