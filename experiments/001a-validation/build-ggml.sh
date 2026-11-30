#!/bin/sh
# Isolated pinned CPU reference; does not modify the existing llama.cpp tree.
set -eu
LLAMA_SOURCE=${LLAMA_SOURCE:-/Users/<user>/dev/llama.cpp}
REV=fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
SRC=build/pinned-ggml-source
BIN=build/pinned-llama-build
mkdir -p "$SRC" "$BIN"
git -C "$LLAMA_SOURCE" archive "$REV" | tar -xf - -C "$SRC"
cmake -S "$SRC" -B "$BIN" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$BIN" --target ggml-cpu -j 8
shasum -a 256 "$BIN/bin/libggml-cpu.dylib"
