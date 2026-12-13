#!/bin/sh
# Build Experiment 009H Forth-authored ARM64 NEON FP16 and BF16 native libraries
# and independent pinned GGML / llama.cpp reference benchmark helpers.
# Outputs strictly to build/ unless FORTHBRAIN_UPDATE_ARCHIVES=1 is explicitly set.
set -eu
mkdir -p build
if [ -n "${FORTHBRAIN_GFORTH:-}" ]; then
    GFORTH_BIN="$FORTHBRAIN_GFORTH"
elif [ -n "${GFORTH:-}" ]; then
    GFORTH_BIN="$GFORTH"
elif command -v gforth >/dev/null 2>&1; then
    GFORTH_BIN="$(command -v gforth)"
elif [ -n "${HOME:-}" ] && [ -x "$HOME/local/gforth-1.0.2/bin/gforth" ]; then
    GFORTH_BIN="$HOME/local/gforth-1.0.2/bin/gforth"
else
    echo "error: gforth 1.0.2 not found; set FORTHBRAIN_GFORTH or add gforth to PATH" >&2
    exit 1
fi

# 1. Forth-authored ARM64 NEON FP16 kernels
"$GFORTH_BIN" src/arm64/generate-f16.fs > build/f16-forth-neon.s
clang -c -arch arm64 build/f16-forth-neon.s -o build/f16-forth-neon.o
clang -arch arm64 -dynamiclib build/f16-forth-neon.o -o build/libforth_f16.dylib

# 2. Forth-authored ARM64 NEON BF16 kernels
"$GFORTH_BIN" src/arm64/generate-bf16.fs > build/bf16-forth-neon.s
clang -c -arch arm64 build/bf16-forth-neon.s -o build/bf16-forth-neon.o
clang -arch arm64 -dynamiclib build/bf16-forth-neon.o -o build/libforth_bf16.dylib

# 2b. Forth-authored ARM64 NEON Gated DeltaNet + causal convolution kernels
"$GFORTH_BIN" src/arm64/generate-ssm.fs > build/ssm-forth-neon.s
clang -c -arch arm64 build/ssm-forth-neon.s -o build/ssm-forth-neon.o
clang -arch arm64 -dynamiclib build/ssm-forth-neon.o -o build/libforth_ssm.dylib

# 2c. Forth-authored ARM64 NEON+SDOT batched GEMM kernels (Q8_0, BF16, FP16)
"$GFORTH_BIN" src/arm64/generate-gemm.fs > build/gemm-forth-neon.s
clang -c -arch arm64 -mcpu=native+dotprod build/gemm-forth-neon.s -o build/gemm-forth-neon.o
clang -arch arm64 -dynamiclib build/gemm-forth-neon.o -o build/libforth_gemm.dylib

# 2d. 009I.5B qualified strict-parity R002 BF16/FP16 GEMV candidates
# (only the strict fused2 pre-widened LDNP kernels are emitted)
"$GFORTH_BIN" src/arm64/emit-r002-strict-bf16.fs > build/r002-strict-bf16.s
clang -c -arch arm64 build/r002-strict-bf16.s -o build/r002-strict-bf16.o
clang -arch arm64 -dynamiclib build/r002-strict-bf16.o -o build/libforth_r002_strict_bf16.dylib
"$GFORTH_BIN" src/arm64/emit-r002-strict-f16.fs > build/r002-strict-f16.s
clang -c -arch arm64 build/r002-strict-f16.s -o build/r002-strict-f16.o
clang -arch arm64 -dynamiclib build/r002-strict-f16.o -o build/libforth_r002_strict_f16.dylib

# 2e. 009I.5C qualified R002 BF16/FP16 batched GEMM candidates
# (only b4_pw, l1tile, and internal callee f64x are emitted per format)
"$GFORTH_BIN" src/arm64/emit-r002-gemm-bf16.fs > build/r002-gemm-bf16.s
clang -c -arch arm64 build/r002-gemm-bf16.s -o build/r002-gemm-bf16.o
clang -arch arm64 -dynamiclib build/r002-gemm-bf16.o -o build/libforth_r002_gemm_bf16.dylib
"$GFORTH_BIN" src/arm64/emit-r002-gemm-f16.fs > build/r002-gemm-f16.s
clang -c -arch arm64 build/r002-gemm-f16.s -o build/r002-gemm-f16.o
clang -arch arm64 -dynamiclib build/r002-gemm-f16.o -o build/libforth_r002_gemm_f16.dylib

# 2f. 009I.6 Forth-authored ARM64 NEON elementwise and normalization kernels
"$GFORTH_BIN" src/arm64/generate-elementwise.fs > build/elementwise-forth-neon.s
clang -c -arch arm64 build/elementwise-forth-neon.s -o build/elementwise-forth-neon.o
clang -arch arm64 -dynamiclib build/elementwise-forth-neon.o -o build/libforth_elementwise.dylib

# 3. Independent pinned GGML FP16/BF16 validation driver (never linked into FORTHBrain)
GGML_INC=build/pinned-ggml-source/ggml/include
LLAMA_INC=build/pinned-ggml-source/include
GGML_BIN=build/pinned-llama-build/bin
if [ -d "$GGML_BIN" ]; then
    clang -O3 -arch arm64 -I"$GGML_INC" -dynamiclib reference/ggml-f16-bf16-driver.c \
        -L"$GGML_BIN" -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/$GGML_BIN" \
        -o build/libggml_f16_bf16_driver.dylib
    clang -O2 -arch arm64 -I"$LLAMA_INC" -I"$GGML_INC" reference/llama-bench-qwen35.c \
        -L"$GGML_BIN" -lllama -lggml -lggml-base -Wl,-rpath,"$PWD/$GGML_BIN" \
        -o build/llama-bench-qwen35
fi

# 4. Write disassembly into build/ by default
DIS=build/disassembly-009h.txt
{
    echo "=== FORTH-AUTHORED ARM64 NEON FP16 (libforth_f16.dylib) ==="
    objdump --disassemble build/libforth_f16.dylib
    echo "=== FORTH-AUTHORED ARM64 NEON BF16 (libforth_bf16.dylib) ==="
    objdump --disassemble build/libforth_bf16.dylib
    echo "=== FORTH-AUTHORED ARM64 NEON SSM (libforth_ssm.dylib) ==="
    objdump --disassemble build/libforth_ssm.dylib
    echo "=== FORTH-AUTHORED ARM64 NEON+SDOT GEMM (libforth_gemm.dylib) ==="
    objdump --disassemble build/libforth_gemm.dylib
    echo "=== 009I.5B STRICT-PARITY R002 BF16 (libforth_r002_strict_bf16.dylib) ==="
    objdump --disassemble build/libforth_r002_strict_bf16.dylib
    echo "=== 009I.5B STRICT-PARITY R002 FP16 (libforth_r002_strict_f16.dylib) ==="
    objdump --disassemble build/libforth_r002_strict_f16.dylib
    echo "=== 009I.5C R002 BF16 BATCHED GEMM (libforth_r002_gemm_bf16.dylib) ==="
    objdump --disassemble build/libforth_r002_gemm_bf16.dylib
    echo "=== 009I.5C R002 FP16 BATCHED GEMM (libforth_r002_gemm_f16.dylib) ==="
    objdump --disassemble build/libforth_r002_gemm_f16.dylib
    echo "=== 009I.6 ELEMENTWISE & NORM (libforth_elementwise.dylib) ==="
    objdump --disassemble build/libforth_elementwise.dylib
} > "$DIS"
echo "Built Experiment 009H/009H.1/009I.4D/009I.5B/009I.5C/009I.6 native libraries."
