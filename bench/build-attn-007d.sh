#!/bin/sh
set -eu
mkdir -p build

GFORTH_BIN="${FORTHBRAIN_GFORTH:-${GFORTH:-$(command -v gforth 2>/dev/null || true)}}"
if [ -z "$GFORTH_BIN" ]; then
    echo "error: gforth not found; set FORTHBRAIN_GFORTH or add Gforth 1.0.2 to PATH" >&2
    exit 1
fi

# 1. Forth-authored ARM64 NEON cached attention kernels
"$GFORTH_BIN" src/arm64/generate-attn-cached.fs > build/attn-cached-forth-neon.s
clang -c -arch arm64 -mcpu=native build/attn-cached-forth-neon.s -o build/attn-cached-forth-neon.o
clang -arch arm64 -dynamiclib build/attn-cached-forth-neon.o -o build/libforth_attn_cached.dylib

# 2. Independent C NEON cached attention competitor (no -ffast-math)
clang -O3 -mcpu=native -ffp-contract=fast -arch arm64 \
    -dynamiclib reference/attn-cached-007d.c -o build/libc_attn_007d.dylib

# 3. Write disassembly into build/ by default (set FORTHBRAIN_UPDATE_ARCHIVES=1 to update archived copy)
DIS=build/disassembly-007d.txt
if [ "${FORTHBRAIN_UPDATE_ARCHIVES:-0}" = "1" ]; then
    mkdir -p experiments/007d-native-attention
    DIS=experiments/007d-native-attention/native-code-disassembly.txt
fi
{
    echo "=== FORTH-AUTHORED ARM64 NEON CACHED ATTENTION (libforth_attn_cached.dylib) ==="
    objdump --disassemble build/libforth_attn_cached.dylib
    echo "=== INDEPENDENT C NEON CACHED ATTENTION COMPETITOR (libc_attn_007d.dylib) ==="
    objdump --disassemble build/libc_attn_007d.dylib
} > "$DIS"
echo "Built Experiment 007D native attention libraries and archived disassembly."
