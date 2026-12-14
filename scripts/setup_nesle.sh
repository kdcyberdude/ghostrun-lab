#!/usr/bin/env bash
# Fetch the pinned GhostRun NeSLE fork, which includes the emulator APIs used by the trainer, and build the
# CPU host library. Paths match the defaults of rl/rlenv.py (NESLE_INC, NESLE_ROM_CPP) and
# scripts/nesle_check/neslenes.py (NESLE_HOST_LIB). The rollout environment itself is compiled by rl/rlenv.py on first
# use (CPU build with c++, GPU build with nvcc).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
URL=https://github.com/kdcyberdude/NeSLE.git
REV=fb2547df532c0d8e3c5fafd27ee087592e746494
SRC=.cache/nesle-training-src
if [[ ! -d "$SRC/.git" ]]; then
    mkdir -p .cache
    git clone -q "$URL" "$SRC"
fi
git -C "$SRC" checkout -q --detach "$REV"
HOST_LIB=${NESLE_HOST_LIB:-.cache/nesle-check/libnesle_host.so}
mkdir -p "$(dirname "$HOST_LIB")"
c++ -O2 -std=c++20 -shared -fPIC -I"$SRC/cpp/include" scripts/nesle_check/nesle_capi.cpp "$SRC/cpp/src/rom.cpp" \
    -o "$HOST_LIB"
echo "NeSLE ${REV:0:8} ready: $SRC, $HOST_LIB"
