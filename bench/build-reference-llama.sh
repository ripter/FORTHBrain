#!/bin/sh
# Build the pinned independent llama.cpp / GGML CPU reference libraries and capture tools.
# Does not hardcode user-specific absolute paths or modify historical experiment archives.
#
# Usage:
#   LLAMA_SOURCE=/path/to/local/llama.cpp sh bench/build-reference-llama.sh
#   # Or omit LLAMA_SOURCE to fetch pinned commit from GitHub (requires network access).
set -eu

REV=fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
UPSTREAM_URL=https://github.com/ggml-org/llama.cpp.git
SRC=build/pinned-ggml-source
BIN=build/pinned-llama-build
JOBS=${JOBS:-4}

mkdir -p build "$SRC" "$BIN"

if [ ! -f "$SRC/CMakeLists.txt" ]; then
    if [ -n "${LLAMA_SOURCE:-}" ]; then
        git -C "$LLAMA_SOURCE" cat-file -e "${REV}^{commit}" 2>/dev/null || {
            echo "error: LLAMA_SOURCE ($LLAMA_SOURCE) does not contain pinned commit $REV" >&2
            exit 1
        }
        git -C "$LLAMA_SOURCE" archive "$REV" | tar -xf - -C "$SRC"
    else
        TMP_REPO="build/tmp-llama-git"
        rm -rf "$TMP_REPO"
        git init -q "$TMP_REPO"
        git -C "$TMP_REPO" remote add origin "$UPSTREAM_URL"
        git -C "$TMP_REPO" fetch --depth 1 origin "$REV"
        git -C "$TMP_REPO" archive "$REV" | tar -xf - -C "$SRC"
        rm -rf "$TMP_REPO"
    fi
fi

cmake -S "$SRC" -B "$BIN" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_METAL=OFF \
    -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build "$BIN" --target ggml-cpu llama -j "$JOBS"

for tool in model block tok-gen; do
    clang -O2 -arch arm64 \
        -I"$SRC/include" -I"$SRC/ggml/include" \
        "reference/llama-capture-${tool}.c" \
        -L"$BIN/bin" -lllama -lggml -lggml-base \
        -Wl,-rpath,"$PWD/$BIN/bin" \
        -o "build/llama-capture-${tool}"
done

shasum -a 256 "$BIN/bin/libggml-cpu.dylib" "$BIN/bin/libllama.dylib" \
    build/llama-capture-model build/llama-capture-block build/llama-capture-tok-gen
