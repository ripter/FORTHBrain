#!/bin/sh
set -eu
mkdir -p build

GFORTH_BIN="${FORTHBRAIN_GFORTH:-${GFORTH:-$(command -v gforth 2>/dev/null || true)}}"
if [ -z "$GFORTH_BIN" ]; then
    echo "error: gforth not found; set FORTHBRAIN_GFORTH or add Gforth 1.0.2 to PATH" >&2
    exit 1
fi

# Ensure Experiment 002 Forth-authored dot-product dylib exists (unmodified)
if [ ! -f build/libforth_q4q8.dylib ]; then
    "$GFORTH_BIN" src/arm64/generate-q4_0-q8_0.fs > build/dot-q4_0-q8_0-forth-neon.s
    clang -c -arch arm64 -mcpu=native+dotprod build/dot-q4_0-q8_0-forth-neon.s -o build/dot-q4_0-q8_0-forth-neon.o
    clang -arch arm64 -dynamiclib build/dot-q4_0-q8_0-forth-neon.o -o build/libforth_q4q8.dylib
fi

# Forth-authored ARM64 NEON+SDOT GEMV kernels (Candidates B and C)
"$GFORTH_BIN" src/arm64/generate-gemv-q4_0-q8_0.fs > build/gemv-q4_0-q8_0-forth-neon.s
clang -c -arch arm64 -mcpu=native+dotprod build/gemv-q4_0-q8_0-forth-neon.s -o build/gemv-q4_0-q8_0-forth-neon.o
clang -arch arm64 -dynamiclib build/gemv-q4_0-q8_0-forth-neon.o -o build/libforth_gemv_q4q8.dylib

# Independent C NEON+SDOT GEMV competitors (no -ffast-math)
clang -O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64 \
    -dynamiclib reference/gemv-q4_0-q8_0.c -o build/libc_gemv_q4q8.dylib

# Pinned GGML CPU GEMV driver (links against isolated pinned libggml-cpu & libggml-base)
GGML_INC=build/pinned-ggml-source/ggml/include
GGML_BIN=build/pinned-llama-build/bin
if [ -f "$GGML_BIN/libggml-cpu.dylib" ] && [ -f "$GGML_BIN/libggml-base.dylib" ]; then
    clang -O3 -arch arm64 -I"$GGML_INC" -dynamiclib reference/ggml-gemv-driver.c \
        -L"$GGML_BIN" -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/$GGML_BIN" \
        -o build/libggml_gemv_driver.dylib
fi

# GEMV timing shim (measurement infrastructure only, no numerical kernels)
clang -O2 -arch arm64 -dynamiclib bench/timer-gemv-q4_0-q8_0.c -o build/libtimer_gemv_q4q8.dylib

# Write disassembly into build/ by default (set FORTHBRAIN_UPDATE_ARCHIVES=1 to update archived copy)
DIS=build/disassembly-003.txt
if [ "${FORTHBRAIN_UPDATE_ARCHIVES:-0}" = "1" ]; then
    mkdir -p experiments/003-matrix-vector
    DIS=experiments/003-matrix-vector/native-code-disassembly.txt
fi
{
    echo "=== FORTH-AUTHORED ARM64 NEON+SDOT GEMV (libforth_gemv_q4q8.dylib) ==="
    objdump --disassemble build/libforth_gemv_q4q8.dylib
    echo "=== INDEPENDENT C NEON+SDOT GEMV (libc_gemv_q4q8.dylib) ==="
    objdump --disassemble build/libc_gemv_q4q8.dylib
    echo "=== GEMV TIMER SHIM (libtimer_gemv_q4q8.dylib) ==="
    objdump --disassemble-symbols=_timed_batch_gemv,_timed_batch_ggml_plan build/libtimer_gemv_q4q8.dylib
} > "$DIS"
