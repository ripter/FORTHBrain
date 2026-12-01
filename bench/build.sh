#!/bin/sh
set -eu
mkdir -p build
clang -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off -dynamiclib reference/dot-product.c -o build/libscalar.dylib
clang -O3 -ffp-contract=fast -dynamiclib reference/dot-product.c -o build/libneon.dylib
gforth src/arm64/generate.fs > build/dot-forth-neon.s
clang -c build/dot-forth-neon.s -o build/dot-forth-neon.o
clang -dynamiclib build/dot-forth-neon.o -o build/libforthneon.dylib
clang -O2 -dynamiclib bench/timer.c -o build/libtimer.dylib
DIS=build/disassembly-001.txt
if [ "${FORTHBRAIN_UPDATE_ARCHIVES:-0}" = "1" ]; then
    mkdir -p experiments/001-dot-product
    DIS=experiments/001-dot-product/native-code-disassembly.txt
fi
objdump --disassemble build/libforthneon.dylib > "$DIS"
objdump --disassemble build/libneon.dylib >> "$DIS"
objdump --disassemble build/libscalar.dylib >> "$DIS"
objdump --disassemble-symbols=_timed_batch build/libtimer.dylib >> "$DIS"
GGML_CPU_LIB=${GGML_CPU_LIB:-build/pinned-llama-build/bin/libggml-cpu.dylib}
if [ -f "$GGML_CPU_LIB" ]; then
    objdump --disassemble-symbols=_ggml_vec_dot_f32 "$GGML_CPU_LIB" >> "$DIS"
fi
