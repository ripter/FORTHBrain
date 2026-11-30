#!/bin/sh
set -eu
mkdir -p build experiments/002-quantized-dot-product

# Independent C scalar competitors (vectorization & FP contraction disabled)
clang -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off \
    -arch arm64 -dynamiclib reference/q4_0-q8_0.c -o build/libq4q8_scalar.dylib

# Independent C optimized NEON+SDOT competitor (no -ffast-math)
clang -O3 -mcpu=native+dotprod -ffp-contract=fast \
    -arch arm64 -dynamiclib reference/q4_0-q8_0.c -o build/libq4q8_neon.dylib

# Forth-authored ARM64 NEON+SDOT assembly -> object -> dylib
gforth src/arm64/generate-q4_0-q8_0.fs > build/dot-q4_0-q8_0-forth-neon.s
clang -c -arch arm64 -mcpu=native+dotprod build/dot-q4_0-q8_0-forth-neon.s -o build/dot-q4_0-q8_0-forth-neon.o
clang -arch arm64 -dynamiclib build/dot-q4_0-q8_0-forth-neon.o -o build/libforth_q4q8.dylib

# Quantized timer shim (infrastructure only, no numerical kernels)
clang -O2 -arch arm64 -dynamiclib bench/timer-q4_0-q8_0.c -o build/libtimer_q4q8.dylib

# Archive disassembly for verification
DIS=experiments/002-quantized-dot-product/native-code-disassembly.txt
{
    echo "=== FORTH-AUTHORED ARM64 NEON+SDOT (libforth_q4q8.dylib) ==="
    objdump --disassemble build/libforth_q4q8.dylib
    echo "=== INDEPENDENT C NEON+SDOT (libq4q8_neon.dylib: _dot_q4_0_q8_0_neon) ==="
    objdump --disassemble-symbols=_dot_q4_0_q8_0_neon build/libq4q8_neon.dylib
    echo "=== INDEPENDENT C SCALAR (libq4q8_scalar.dylib: _dot_q4_0_q8_0_scalar, _dot_q4_0_q8_0_scalar_f64) ==="
    objdump --disassemble-symbols=_dot_q4_0_q8_0_scalar,_dot_q4_0_q8_0_scalar_f64 build/libq4q8_scalar.dylib
    echo "=== QUANTIZED TIMER SHIM (libtimer_q4q8.dylib: _timed_batch_q) ==="
    objdump --disassemble-symbols=_timed_batch_q build/libtimer_q4q8.dylib
} > "$DIS"

GGML_CPU_LIB=${GGML_CPU_LIB:-build/pinned-llama-build/bin/libggml-cpu.dylib}
if [ -f "$GGML_CPU_LIB" ]; then
    {
        echo "=== PINNED GGML CPU KERNEL ($GGML_CPU_LIB: _ggml_vec_dot_q4_0_q8_0) ==="
        objdump --disassemble-symbols=_ggml_vec_dot_q4_0_q8_0 "$GGML_CPU_LIB"
    } >> "$DIS"
fi
