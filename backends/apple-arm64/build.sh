#!/bin/sh
# Build Experiment 009H Forth-authored ARM64 NEON FP16 and BF16 native libraries
# and independent pinned GGML / llama.cpp reference benchmark helpers.
# Outputs strictly to build/ unless FORTHBRAIN_UPDATE_ARCHIVES=1 is explicitly set.
set -eu
mkdir -p build

# 1. Forth-authored ARM64 NEON FP16 kernels
gforth src/arm64/generate-f16.fs > build/f16-forth-neon.s
clang -c -arch arm64 build/f16-forth-neon.s -o build/f16-forth-neon.o
clang -arch arm64 -dynamiclib build/f16-forth-neon.o -o build/libforth_f16.dylib

# 2. Forth-authored ARM64 NEON BF16 kernels
gforth src/arm64/generate-bf16.fs > build/bf16-forth-neon.s
clang -c -arch arm64 build/bf16-forth-neon.s -o build/bf16-forth-neon.o
clang -arch arm64 -dynamiclib build/bf16-forth-neon.o -o build/libforth_bf16.dylib

# 2b. Forth-authored ARM64 NEON Gated DeltaNet + causal convolution kernels
gforth src/arm64/generate-ssm.fs > build/ssm-forth-neon.s
clang -c -arch arm64 build/ssm-forth-neon.s -o build/ssm-forth-neon.o
clang -arch arm64 -dynamiclib build/ssm-forth-neon.o -o build/libforth_ssm.dylib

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
} > "$DIS"
echo "Built Experiment 009H/009H.1 FP16, BF16, and SSM native libraries."
