#!/bin/sh
# Rebuild Experiment 001 candidates without touching its archived disassembly.
set -eu
mkdir -p build
clang -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off \
    -dynamiclib reference/dot-product.c -o build/libscalar.dylib
clang -O3 -ffp-contract=fast -dynamiclib reference/dot-product.c \
    -o build/libneon.dylib
gforth src/arm64/generate.fs > build/dot-forth-neon.s
clang -c build/dot-forth-neon.s -o build/dot-forth-neon.o
clang -dynamiclib build/dot-forth-neon.o -o build/libforthneon.dylib
clang -O2 -dynamiclib bench/timer.c -o build/libtimer.dylib
