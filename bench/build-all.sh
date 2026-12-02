#!/bin/sh
# Build all FORTHBrain Forth-authored ARM64 native libraries and independent C/GGML test competitors.
# Outputs strictly to build/ and never modifies archived files in experiments/ unless
# FORTHBRAIN_UPDATE_ARCHIVES=1 is explicitly set.
set -eu

if [ ! -f build/pinned-llama-build/bin/libggml-cpu.dylib ] || [ ! -f build/llama-capture-tok-gen ]; then
    sh bench/build-reference-llama.sh
fi

sh bench/build.sh
sh bench/build-q4_0-q8_0.sh
sh bench/build-gemv-q4_0-q8_0.sh
sh bench/build-parallel-gemv.sh
sh bench/build-opt-007a.sh
sh bench/build-attn-007d.sh
sh backends/apple-arm64/build.sh

echo "Built all FORTHBrain native libraries and reference tools in build/."
