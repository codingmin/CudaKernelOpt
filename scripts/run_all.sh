#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"

if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
  echo "==== configure ===="
  cmake -B "$BUILD_DIR" -S "$ROOT"
fi

echo "==== build ===="
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "==== ctest ===="
ctest --test-dir "$BUILD_DIR" --output-on-failure

echo "==== run gemm ===="
"$BUILD_DIR/gemm"

echo "==== run relu ===="
"$BUILD_DIR/relu"

echo "==== run softmax ===="
"$BUILD_DIR/softmax" -k softmax_v0_naive,cudnn,copy
