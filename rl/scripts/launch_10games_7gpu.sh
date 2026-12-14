#!/usr/bin/env bash
# Turnkey 7-GPU (3x RTX 5090 + 4x RTX 4090) 3-Stage Launcher for All 10 Dedicated NES Games.
#
# DO NOT RUN WHILE GPUs ARE PAUSED FOR OTHER WORK!
# Once GPUs 0..6 are free, run one game at a time:
#   bash rl/scripts/launch_10games_7gpu.sh kage bc
#   bash rl/scripts/launch_10games_7gpu.sh kage ppo
#   bash rl/scripts/launch_10games_7gpu.sh kage eval
#
# Supported games:
#   kage | smb | finalmission | adventureisland | bomberman
#   chipndale | superc | supertank | tinytoon | snowbros
set -euo pipefail

GAME="${1:?Usage: $0 <game> <bc|ppo|eval>}"
STAGE="${2:?Usage: $0 <game> <bc|ppo|eval>}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export NES_ROM_DIR="${NES_ROM_DIR:-/home/kd/Desktop/roms}"
export OMP_NUM_THREADS=4

RUN_BC="${ROOT}/runs/rl/${GAME}/stage2_bc"
RUN_PPO="${ROOT}/runs/rl/${GAME}/stage3_ppo"
LIB_5090="${ROOT}/rl/build/librlenv_cuda_sm120.so"
LIB_4090="${ROOT}/rl/build/librlenv_cuda_sm89.so"

# Default route paths per game
STYLE_ROUTES="${ROOT}/runs/rl/${GAME}/diverse_routes"
FALLBACK_ROUTE="${ROOT}/runs/rl/${GAME}/seed_base/full_win_route.npz"
if [[ "${GAME}" == "kage" ]]; then
  STYLE_ROUTES="${ROOT}/runs/rl/kage-3gpu/diverse_routes_hv_final"
  FALLBACK_ROUTE="${ROOT}/runs/rl/kage-3gpu/diverse_routes_hv_final/fast/full_win_route.npz"
fi

case "${STAGE}" in
  bc)
    echo "[launch] Stage 2 BC (7-GPU DDP) for ${GAME} -> ${RUN_BC}"
    torchrun --standalone --nproc_per_node=7 \
      "${ROOT}/rl/scripts/multigame_3stage_trainer.py" \
      --game "${GAME}" \
      --stage bc \
      --device cuda \
      --run-dir "${RUN_BC}" \
      --style-routes "${STYLE_ROUTES}" \
      --fallback-route "${FALLBACK_ROUTE}" \
      --cuda-lib-5090 "${LIB_5090}" \
      --cuda-lib-4090 "${LIB_4090}" \
      --batch-envs 2048 \
      --batch-envs-4090 1024 \
      --minibatch 256 \
      --chunk 16 \
      --passes 1 \
      --host-obs 1 \
      --pack6 1 \
      --lanes-5090 8 \
      --lanes-4090 32 \
      --lr 2e-4 \
      --compile 1 \
      --max-hours 4.0
    ;;
  ppo)
    INIT_CKPT="${RUN_BC}/ckpt_latest.pt"
    if [[ "${GAME}" == "kage" && ! -f "${INIT_CKPT}" && -f "${ROOT}/runs/rl/kage-3gpu/final_8style/ckpt_latest.pt" ]]; then
      INIT_CKPT="${ROOT}/runs/rl/kage-3gpu/final_8style/ckpt_latest.pt"
    fi
    echo "[launch] Stage 3 Win-Gated Style-PPO (7-GPU DDP) for ${GAME} (init=${INIT_CKPT}) -> ${RUN_PPO}"
    torchrun --standalone --nproc_per_node=7 \
      "${ROOT}/rl/scripts/multigame_3stage_trainer.py" \
      --game "${GAME}" \
      --stage ppo \
      --device cuda \
      --run-dir "${RUN_PPO}" \
      --init "${INIT_CKPT}" \
      --cuda-lib-5090 "${LIB_5090}" \
      --cuda-lib-4090 "${LIB_4090}" \
      --batch-envs 1024 \
      --batch-envs-4090 512 \
      --minibatch 128 \
      --chunk 32 \
      --passes 2 \
      --lanes-5090 8 \
      --lanes-4090 32 \
      --lr 5e-5 \
      --kl-coef 0.05 \
      --style-coef 0.05 \
      --ent-coef 0.005 \
      --fail-penalty 1.0 \
      --compile 1 \
      --max-hours 4.0
    ;;
  eval)
    CKPT="${RUN_PPO}/ckpt_latest.pt"
    [[ -f "${CKPT}" ]] || CKPT="${RUN_BC}/ckpt_latest.pt"
    echo "[launch] Power-On 8-Style Diversity Audit for ${GAME} (${CKPT})"
    python3 "${ROOT}/rl/scripts/multigame_final_eval.py" \
      --game "${GAME}" \
      --ckpt "${CKPT}" \
      --device cuda \
      --max-steps 30000 \
      --out-json "${ROOT}/runs/rl/${GAME}/final_eval_audit.json"
    ;;
  *)
    echo "Unknown stage: ${STAGE} (expected bc|ppo|eval)" >&2
    exit 1
    ;;
esac
