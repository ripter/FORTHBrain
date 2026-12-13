#!/bin/sh
# 009I.6.R — independent correctness reproduction (numerical contracts, guards, negative self-tests).
# Sequential by design: no two CPU-heavy probes overlap.
# Usage: sh run_correctness.sh   (from repository root)
set -u
ROOT="$(pwd)"
OUT="$ROOT/build/tmp/009i6r/logs"
DATA="$ROOT/build/tmp/009i6r/data"
GFORTH="${FORTHBRAIN_GFORTH:-/Users/<user>/local/gforth-1.0.2/bin/gforth-fast}"
export FORTHBRAIN_LIBDIR="$ROOT/build"
export XDG_CACHE_HOME="$ROOT/build/tmp/009i6r/gforth-cache"
export OPENBLAS_NUM_THREADS=1
export TERM=xterm-256color
mkdir -p "$OUT" "$DATA" "$XDG_CACHE_HOME"
# The archived elementwise probe dumps its Python fixtures to this fixed path.
mkdir -p "$ROOT/build/tmp/009i6/data/pyref/rmsnorm" "$ROOT/build/tmp/009i6/data/pyref/silu_mul" \
         "$ROOT/build/tmp/009i6/data/pyref/sigmoid_mul" "$ROOT/build/tmp/009i6/data/pyref/vec_add"

P6="$ROOT/experiments/009i6-native-elementwise/probes"
rc_of() { echo "rc=$?"; }

run() { # run <logname> <cmd...>
  LOG="$OUT/$1"; shift
  echo "START $(date -u '+%H:%M:%S') $LOG" >> "$OUT/_run_order.log"
  START=$(date +%s)
  "$@" > "$LOG" 2>&1
  RC=$?
  END=$(date +%s)
  echo "END   $(date -u '+%H:%M:%S') $LOG rc=$RC secs=$((END-START))" >> "$OUT/_run_order.log"
  echo "rc=$RC" >> "$LOG"
}

# 1. Corrected GEMM guard validation: full positive sweep + 7 negative injections
run gemm-validation-main.log env TEST_INJECT=0 "$GFORTH" "$P6/009i6-gemm-validation-probe.fs"
for m in 1 2 3 4 5 6 7; do
  run "gemm-validation-inject-$m.log" env TEST_INJECT=$m "$GFORTH" "$P6/009i6-gemm-validation-probe.fs"
done

# 2. Elementwise/norm numerical contract probe: full sweep (also dumps Python fixtures) + 7 injections
run elem-numerical-main.log env TEST_INJECT=0 "$GFORTH" "$P6/009i6-elem-numerical-probe.fs"
for m in 1 2 3 4 5 6 7; do
  run "elem-numerical-inject-$m.log" env TEST_INJECT=$m "$GFORTH" "$P6/009i6-elem-numerical-probe.fs"
done

# 3. Independent Python IEEE-754 reference on the dumped native outputs
run python-independent-ref.log python3 "$P6/009i6_independent_ref.py" "$ROOT/build/tmp/009i6/data/pyref"
if [ -d "$ROOT/build/tmp/009i6/data/pyref" ]; then
  cp -R "$ROOT/build/tmp/009i6/data/pyref" "$DATA/pyref-009i6r"
fi

# 4. Durable maintained contract test (positive + 7 negative)
run elem-contract-main.log env TEST_INJECT=0 "$GFORTH" "$ROOT/tests/elem-contract-009i6.fs"
for m in 1 2 3 4 5 6 7; do
  run "elem-contract-inject-$m.log" env TEST_INJECT=$m "$GFORTH" "$ROOT/tests/elem-contract-009i6.fs"
done

# 5. Complete-model logit parity / persistent state (Qwen3.5-0.8B and SmolLM2-135M)
run model-validation-08b.log "$GFORTH" "$P6/009i6-model-validation.fs"
run elem-state-08b.log "$GFORTH" "$ROOT/tests/elem-state-009i6.fs"
run smollm2-validation.log "$GFORTH" "$P6/009i6-smollm2-validation.fs"

echo "ALL_DONE $(date -u '+%H:%M:%S')" >> "$OUT/_run_order.log"
