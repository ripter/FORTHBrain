#!/bin/sh
# 009I.6.R — second sequential phase. Waits for the first sequence driver to exit,
# then runs the remaining steps strictly one after another.
set -u
ROOT="$(pwd)"
WAIT_PID="${1:-}"
if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
fi
python3 build/tmp/009i6r/scripts/run_bench_sequence.py llama-repack1
python3 build/tmp/009i6r/scripts/run_bench_sequence.py qwen27b-reps5
sh build/tmp/009i6r/scripts/fresh_clone_test.sh
echo "PHASE2_DONE"
