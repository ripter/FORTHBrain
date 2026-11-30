#!/bin/sh
set -eu
mkdir -p build experiments/001-dot-product
clang -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off -dynamiclib reference/dot-product.c -o build/libscalar.dylib
clang -O3 -ffp-contract=fast -dynamiclib reference/dot-product.c -o build/libneon.dylib
gforth src/arm64/generate.fs > build/dot-forth-neon.s
clang -c build/dot-forth-neon.s -o build/dot-forth-neon.o
clang -dynamiclib build/dot-forth-neon.o -o build/libforthneon.dylib
clang -O2 -dynamiclib bench/timer.c -o build/libtimer.dylib
objdump --disassemble build/libforthneon.dylib > experiments/001-dot-product/native-code-disassembly.txt
objdump --disassemble build/libneon.dylib >> experiments/001-dot-product/native-code-disassembly.txt
objdump --disassemble build/libscalar.dylib >> experiments/001-dot-product/native-code-disassembly.txt
objdump --disassemble-symbols=_timed_batch build/libtimer.dylib >> experiments/001-dot-product/native-code-disassembly.txt
GGML_CPU_LIB=${GGML_CPU_LIB:-/Users/<user>/dev/llama.cpp/build/bin/libggml-cpu.dylib}
if [ -f "$GGML_CPU_LIB" ]; then
    objdump --disassemble-symbols=_ggml_vec_dot_f32 "$GGML_CPU_LIB" >> experiments/001-dot-product/native-code-disassembly.txt
fi
