#!/bin/sh
set -eu
mkdir -p build experiments/003a-parallel-gemv

# Ensure Experiment 002 & 003 Forth-authored dylibs exist (unmodified numerical kernels)
if [ ! -f build/libforth_q4q8.dylib ] || [ ! -f build/libforth_gemv_q4q8.dylib ] || [ ! -f build/libc_gemv_q4q8.dylib ]; then
    sh bench/build-gemv-q4_0-q8_0.sh
fi

# Independent multithreaded C competitor + read-only memory bandwidth probe
clang -O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64 -pthread \
    -dynamiclib reference/parallel-gemv-c.c \
    -L"$PWD/build" -lc_gemv_q4q8 -Wl,-rpath,"$PWD/build" \
    -o build/libparallel_gemv_c.dylib

# ThreadSanitizer-instrumented C concurrency stress binary (for race detection)
clang -O2 -g -fsanitize=thread -mcpu=native+dotprod -arch arm64 -pthread \
    -dynamiclib reference/parallel-gemv-c.c reference/gemv-q4_0-q8_0.c \
    -o build/libparallel_gemv_c_tsan.dylib

# Pinned GGML persistent-threadpool multithreaded CPU driver
GGML_INC=build/pinned-ggml-source/ggml/include
GGML_BIN=build/pinned-llama-build/bin
if [ -f "$GGML_BIN/libggml-cpu.dylib" ] && [ -f "$GGML_BIN/libggml-base.dylib" ]; then
    clang -O3 -arch arm64 -I"$GGML_INC" -dynamiclib reference/ggml-parallel-driver.c \
        -L"$GGML_BIN" -lggml-cpu -lggml-base -Wl,-rpath,"$PWD/$GGML_BIN" \
        -o build/libggml_parallel_driver.dylib
fi
