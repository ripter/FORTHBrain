#!/bin/sh
# Run the archived 009I.5A.4 independent probe C, unmodified, against the
# current canonical HEAD. The three F-1 cases carry positive assertions for the
# pre-correction behaviour, so a nonzero exit on those cases is the expected
# evidence that F-1 no longer reproduces.
set -u
repo=$PWD
out=$repo/build/tmp/009i5a6
probe=experiments/009i5a4-final-contract-verification/probes/probe-c-persistent-state.fs
export TERM=xterm-256color OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FORTHBRAIN_LIBDIR="$repo/build"
export XDG_CACHE_HOME="$out/gforth-cache"
export REVIEW_MODEL=/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
mkdir -p "$out/logs" "$out/captures"
: > "$out/logs/archived-probe-c-summary.txt"
for c in unchanged incompatible gap-batchcapable gap-qualify gap-forwarder; do
  for o in incremental fresh; do
    tag="archived-probe-c-$c-$o"
    TEST_STATE_CASE=$c TEST_STATE_ORDER=$o \
      TEST_LOGITS="$out/captures/$tag.bin" \
      gforth-fast "$probe" > "$out/logs/$tag.log" 2>&1
    rc=$?
    echo "$c $o exit=$rc $(grep -c '009I5A4_PROBE_C_OK' "$out/logs/$tag.log") ok-markers" \
      >> "$out/logs/archived-probe-c-summary.txt"
  done
done
cat "$out/logs/archived-probe-c-summary.txt"
