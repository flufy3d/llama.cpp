#!/usr/bin/env bash
# Builds llama.cpp (shared, CUDA) and the _backbone_llama extension.
#   CUDA_ARCH          CUDA architectures (default 120)
#   LLAMA_BUILD_DIR    llama.cpp build directory (default <repo>/build)
#   SKIP_LLAMA_BUILD   1 to reuse an existing llama.cpp build
#   PYTHON_EXECUTABLE  interpreter that will import the extension (default python3)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CUDA_ARCH="${CUDA_ARCH:-120}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-$ROOT_DIR/build}"
SKIP_LLAMA_BUILD="${SKIP_LLAMA_BUILD:-0}"
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python3}"
BB_BUILD_DIR="$SCRIPT_DIR/build"

if [ "$SKIP_LLAMA_BUILD" != "1" ]; then
    cmake -S "$ROOT_DIR" -B "$LLAMA_BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_CURL=OFF \
        -DGGML_CUDA_GRAPHS=OFF \
        -DBUILD_SHARED_LIBS=ON
    cmake --build "$LLAMA_BUILD_DIR" --config Release
fi

cmake -S "$SCRIPT_DIR" -B "$BB_BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DLLAMA_BUILD_DIR="$LLAMA_BUILD_DIR" \
    -DPython3_EXECUTABLE="$PYTHON_EXECUTABLE"
cmake --build "$BB_BUILD_DIR" --config Release

echo "built: $(ls "$SCRIPT_DIR"/python/backbone_llama/_backbone_llama*.so)"
