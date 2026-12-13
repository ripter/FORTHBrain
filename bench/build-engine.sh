#!/bin/sh
# Build all 16 FORTHBrain Forth-authored Apple ARM64 native engine libraries in build/.
# Engine-only build: requires Gforth 1.0.2 and Apple Clang; does NOT require
# llama.cpp, GGML, CMake, network access, or C reference competitors.
set -eu

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

mkdir -p build

if [ -n "${FORTHBRAIN_GFORTH:-}" ]; then
  GFORTH_BIN=$FORTHBRAIN_GFORTH
elif [ -n "${GFORTH:-}" ]; then
  GFORTH_BIN=$GFORTH
elif command -v gforth >/dev/null 2>&1; then
  GFORTH_BIN=$(command -v gforth)
elif command -v gforth-fast >/dev/null 2>&1; then
  GFORTH_BIN=$(command -v gforth-fast)
elif [ -n "${HOME:-}" ] && [ -x "$HOME/local/gforth-1.0.2/bin/gforth" ]; then
  GFORTH_BIN="$HOME/local/gforth-1.0.2/bin/gforth"
else
  echo "error: Gforth 1.0.2 (gforth) not found; install Gforth 1.0.2 or set FORTHBRAIN_GFORTH (see docs/installation.md)" >&2
  exit 1
fi

emit_dylib() {
  gen=$1
  stem=$2
  out=$3
  flags=${4:-}
  "$GFORTH_BIN" "$gen" > "build/${stem}.s"
  # shellcheck disable=SC2086
  clang -c -arch arm64 $flags "build/${stem}.s" -o "build/${stem}.o"
  clang -arch arm64 -dynamiclib "build/${stem}.o" -o "build/${out}"
}

emit_dylib src/arm64/generate.fs                dot-forth-neon          libforthneon.dylib
emit_dylib src/arm64/generate-q4_0-q8_0.fs      dot-q4_0-q8_0-forth-neon libforth_q4q8.dylib        "-mcpu=native+dotprod"
emit_dylib src/arm64/generate-gemv-q4_0-q8_0.fs gemv-q4_0-q8_0-forth-neon libforth_gemv_q4q8.dylib "-mcpu=native+dotprod"
emit_dylib src/arm64/generate-q8_0-q8_0.fs      q8_0-q8_0-forth-neon    libforth_q8_0.dylib        "-mcpu=native+dotprod"
emit_dylib src/arm64/generate-q4_1-q8_1.fs      q4_1-q8_1-forth-neon    libforth_q4_1.dylib        "-mcpu=native+dotprod"
emit_dylib src/arm64/generate-quantize.fs       quantize-forth-neon     libforth_quantize.dylib    "-mcpu=native+dotprod"
emit_dylib src/arm64/generate-attn-cached.fs    attn-cached-forth-neon  libforth_attn_cached.dylib "-mcpu=native"
emit_dylib src/arm64/generate-f16.fs            f16-forth-neon          libforth_f16.dylib
emit_dylib src/arm64/generate-bf16.fs           bf16-forth-neon         libforth_bf16.dylib
emit_dylib src/arm64/generate-ssm.fs            ssm-forth-neon          libforth_ssm.dylib
emit_dylib src/arm64/generate-gemm.fs           gemm-forth-neon         libforth_gemm.dylib        "-mcpu=native+dotprod"
emit_dylib src/arm64/emit-r002-strict-bf16.fs   r002-strict-bf16        libforth_r002_strict_bf16.dylib
emit_dylib src/arm64/emit-r002-strict-f16.fs    r002-strict-f16         libforth_r002_strict_f16.dylib
emit_dylib src/arm64/emit-r002-gemm-bf16.fs     r002-gemm-bf16          libforth_r002_gemm_bf16.dylib
emit_dylib src/arm64/emit-r002-gemm-f16.fs      r002-gemm-f16           libforth_r002_gemm_f16.dylib
emit_dylib src/arm64/generate-elementwise.fs    elementwise-forth-neon  libforth_elementwise.dylib

EXPECTED="
libforthneon.dylib
libforth_q4q8.dylib
libforth_gemv_q4q8.dylib
libforth_q8_0.dylib
libforth_q4_1.dylib
libforth_quantize.dylib
libforth_attn_cached.dylib
libforth_f16.dylib
libforth_bf16.dylib
libforth_ssm.dylib
libforth_gemm.dylib
libforth_r002_strict_bf16.dylib
libforth_r002_strict_f16.dylib
libforth_r002_gemm_bf16.dylib
libforth_r002_gemm_f16.dylib
libforth_elementwise.dylib
"
count=0
for lib in $EXPECTED; do
  if [ ! -f "build/$lib" ]; then
    echo "error: expected engine library build/$lib was not produced" >&2
    exit 1
  fi
  count=$((count + 1))
done

echo "Built $count Forth-authored ARM64 engine libraries in build/."
