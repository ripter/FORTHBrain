#!/bin/sh
# Run the assignment-local corrected-expectation probe over all six 0.8B cases
# and both replay orders against the current canonical HEAD.
set -u
repo=$PWD
out=$repo/build/tmp/009i5a6
probe=experiments/009i5a6-f1-closure-verification/probes/probe-c-corrected.fs
export TERM=xterm-256color OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FORTHBRAIN_LIBDIR="$repo/build"
export XDG_CACHE_HOME="$out/gforth-cache"
export REVIEW_MODEL=/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
mkdir -p "$out/logs" "$out/captures"
: > "$out/logs/corrected-probe-summary.txt"
for c in unchanged incompatible gap-batchcapable gap-qualify gap-forwarder forwarded-gemv; do
  for o in incremental fresh; do
    tag="corrected-$c-$o"
    TEST_STATE_CASE=$c TEST_STATE_ORDER=$o \
      TEST_LOGITS="$out/captures/$tag.bin" \
      gforth-fast "$probe" 2>&1 | grep -v -E '^dlopen|^ld: warning' > "$out/logs/$tag.log"
    rc=$?
    echo "$c $o exit=$rc $(grep -c '009I5A6_PROBE_OK' "$out/logs/$tag.log") ok" \
      >> "$out/logs/corrected-probe-summary.txt"
  done
done
cat "$out/logs/corrected-probe-summary.txt"
