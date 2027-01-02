#!/usr/bin/env bash
# Build CitrusMaxima (CLI, server and tests).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${CITRUS_BUILD_DIR:-$ROOT/build}"
BUILD_TYPE="${CITRUS_BUILD_TYPE:-Release}"
ARCHS="${CITRUS_CUDA_ARCHS:-86}"
CUDA_HOME="${CUDA_HOME:-}"

if [[ -n "$CUDA_HOME" && -x "$CUDA_HOME/bin/nvcc" ]]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
if ! command -v nvcc >/dev/null 2>&1; then
  echo "error: nvcc not found. Install CUDA Toolkit 12.8+ or set CUDA_HOME." >&2
  exit 1
fi

CMAKE_ARGS=(
  -S "$ROOT" -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE"
  -DCITRUS_CUDA_ARCHS="$ARCHS"
)
if [[ "${CITRUS_ENABLE_TEST_HOOKS:-0}" == "1" ]]; then
  CMAKE_ARGS+=(-DCITRUS_ENABLE_TEST_HOOKS=ON)
fi
if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi
if [[ -n "$CUDA_HOME" && -x "$CUDA_HOME/bin/nvcc" ]]; then
  CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME")
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "$BUILD_DIR" -j "$(nproc)"
echo
echo "Built:"
echo "  $BUILD_DIR/citrus_cli"
echo "  $BUILD_DIR/citrus_server"
echo "  $BUILD_DIR/citrus_m5"
echo "  $BUILD_DIR/citrus_m5_server"
echo "  $BUILD_DIR/citrus_mg"
echo "  $BUILD_DIR/citrus_mg_server"
echo "  $BUILD_DIR/m5_host_down_sidecar"
echo "  $BUILD_DIR/citrus_server_host_test"
echo "  $BUILD_DIR/citrus_m5_sampler_test"
echo "  (plus M5 and Muse Glimmer self-test binaries; see CMakeLists.txt)"
