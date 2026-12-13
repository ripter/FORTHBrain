#!/bin/sh
set -eu
mkdir -p build

GFORTH_BIN="${FORTHBRAIN_GFORTH:-${GFORTH:-$(command -v gforth 2>/dev/null || true)}}"
if [ -z "$GFORTH_BIN" ]; then
    echo "error: gforth not found; set FORTHBRAIN_GFORTH or add Gforth 1.0.2 to PATH" >&2
    exit 1
fi

# 1. Forth-authored ARM64 NEON+SDOT Q8_0 x Q8_0 kernels
"$GFORTH_BIN" src/arm64/generate-q8_0-q8_0.fs > build/q8_0-q8_0-forth-neon.s
clang -c -arch arm64 -mcpu=native+dotprod build/q8_0-q8_0-forth-neon.s -o build/q8_0-q8_0-forth-neon.o
clang -arch arm64 -dynamiclib build/q8_0-q8_0-forth-neon.o -o build/libforth_q8_0.dylib

# 2. Forth-authored ARM64 NEON+SDOT Q4_1 x Q8_1 kernels
"$GFORTH_BIN" src/arm64/generate-q4_1-q8_1.fs > build/q4_1-q8_1-forth-neon.s
clang -c -arch arm64 -mcpu=native+dotprod build/q4_1-q8_1-forth-neon.s -o build/q4_1-q8_1-forth-neon.o
clang -arch arm64 -dynamiclib build/q4_1-q8_1-forth-neon.o -o build/libforth_q4_1.dylib

# 3. Forth-authored ARM64 NEON activation quantizers (if present)
if [ -f src/arm64/generate-quantize.fs ]; then
    "$GFORTH_BIN" src/arm64/generate-quantize.fs > build/quantize-forth-neon.s
    clang -c -arch arm64 -mcpu=native+dotprod build/quantize-forth-neon.s -o build/quantize-forth-neon.o
    clang -arch arm64 -dynamiclib build/quantize-forth-neon.o -o build/libforth_quantize.dylib
fi

# 4. Independent optimized C NEON+SDOT competitors (no -ffast-math)
clang -O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64 \
    -dynamiclib reference/opt-kernels-007a.c -o build/libc_opt_007a.dylib

# 5. Independent pinned GGML CPU driver (optional; requires build/pinned-ggml-source and build/pinned-llama-build)
GGML_INC=build/pinned-ggml-source/ggml/include
GGML_BIN=build/pinned-llama-build/bin
if [ -f "$GGML_INC/ggml.h" ] && [ -f "$GGML_BIN/libggml-cpu.dylib" ] && [ -f "$GGML_BIN/libggml-base.dylib" ]; then
    clang -O3 -arch arm64 -I"$GGML_INC" -dynamiclib reference/ggml-opt-driver.c \
        -L"$GGML_BIN" -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/$GGML_BIN" \
        -o build/libggml_opt_driver.dylib
else
    echo "note: skipping libggml_opt_driver.dylib (pinned GGML source/build not present; run bench/build-reference-llama.sh if needed)"
fi

# 6. Write disassembly into build/ by default (set FORTHBRAIN_UPDATE_ARCHIVES=1 to update archived copy)
DIS=build/disassembly-007a.txt
if [ "${FORTHBRAIN_UPDATE_ARCHIVES:-0}" = "1" ]; then
    mkdir -p experiments/007a-model-optimization
    DIS=experiments/007a-model-optimization/native-code-disassembly.txt
fi
{
    echo "=== FORTH-AUTHORED ARM64 NEON+SDOT Q8_0 x Q8_0 (libforth_q8_0.dylib) ==="
    objdump --disassemble build/libforth_q8_0.dylib
    echo "=== FORTH-AUTHORED ARM64 NEON+SDOT Q4_1 x Q8_1 (libforth_q4_1.dylib) ==="
    objdump --disassemble build/libforth_q4_1.dylib
    if [ -f build/libforth_quantize.dylib ]; then
        echo "=== FORTH-AUTHORED ARM64 NEON QUANTIZE (libforth_quantize.dylib) ==="
        objdump --disassemble build/libforth_quantize.dylib
    fi
    echo "=== INDEPENDENT C NEON+SDOT COMPETITOR (libc_opt_007a.dylib) ==="
    objdump --disassemble build/libc_opt_007a.dylib
} > "$DIS"
echo "Built Experiment 007A native libraries and archived disassembly."
