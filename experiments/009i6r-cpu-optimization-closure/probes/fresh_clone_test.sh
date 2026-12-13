#!/bin/sh
# 009I.6.R — fresh-checkout build and smoke test (bounded, offline).
# Clones the committed repository into this assignment's temporary area, builds the
# engine's native libraries WITHOUT the pinned llama.cpp reference (which needs network
# and CMake), and runs portable CLI, native CLI, a model-free durable test, the activation
# demo and the standalone server against the small SmolLM2 model.
# Usage: sh build/tmp/009i6r/scripts/fresh_clone_test.sh   (repository root)
set -u
ROOT="$(pwd)"
C="$ROOT/build/tmp/009i6r/fresh-clone"
LOG="$ROOT/build/tmp/009i6r/logs"
PORT="${FRESH_PORT:-18777}"
rm -rf "$C"
git clone --quiet --no-hardlinks "$ROOT" "$C" || exit 1
cd "$C" || exit 1
git rev-parse HEAD > "$LOG/fresh-clone-head.txt"
mkdir -p build/models
cp "$ROOT/build/models/SmolLM2-135M-Instruct-Q4_0.gguf" build/models/
export FORTHBRAIN_LIBDIR="$C/build" XDG_CACHE_HOME="$C/build/gforth-cache" OPENBLAS_NUM_THREADS=1 TERM=dumb

: > "$LOG/fresh-clone-build.log"
for s in bench/build-q4_0-q8_0.sh bench/build-gemv-q4_0-q8_0.sh bench/build-parallel-gemv.sh \
         bench/build-opt-007a.sh bench/build-attn-007d.sh backends/apple-arm64/build.sh; do
  echo "== $s" >> "$LOG/fresh-clone-build.log"
  sh "$s" >> "$LOG/fresh-clone-build.log" 2>&1
  echo "rc=$?" >> "$LOG/fresh-clone-build.log"
done
ls build/*.dylib > "$LOG/fresh-clone-dylibs.txt" 2>&1

printf '/load smollm2\n/max-tokens 8\n/temperature 0\nHello\n/quit\n' \
  | FORTHBRAIN_PORTABLE_CORE=1 gforth-fast cli.fs > "$LOG/fresh-clone-cli-portable.log" 2>&1
echo "rc=$?" >> "$LOG/fresh-clone-cli-portable.log"

printf '/load smollm2\n/elem native\n/ops\n/max-tokens 8\n/temperature 0\nHello\n/quit\n' \
  | gforth-fast cli.fs > "$LOG/fresh-clone-cli-native.log" 2>&1
echo "rc=$?" >> "$LOG/fresh-clone-cli-native.log"

gforth-fast tests/elem-contract-009i6.fs > "$LOG/fresh-clone-elem-contract.log" 2>&1
echo "rc=$?" >> "$LOG/fresh-clone-elem-contract.log"

gforth-fast examples/activation-research-demo.fs > "$LOG/fresh-clone-activation-demo.log" 2>&1
echo "rc=$?" >> "$LOG/fresh-clone-activation-demo.log"

./tools/server/run-server.sh --model smollm2 --backend portable --port "$PORT" --context 256 --max-tokens 8 \
  > "$LOG/fresh-clone-server.log" 2>&1 &
SPID=$!
echo "$SPID" > "$ROOT/build/tmp/009i6r/pids/fresh-clone-server.pid"
i=0
while [ $i -lt 120 ]; do
  if grep -q "stop with SIGINT or SIGTERM" "$LOG/fresh-clone-server.log" 2>/dev/null; then break; fi
  i=$((i+1)); sleep 0.5
done
curl -s "http://127.0.0.1:$PORT/health" > "$LOG/fresh-clone-server-health.json" 2>&1
curl -sS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
  -d '{"model":"smollm2","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":8}' \
  > "$LOG/fresh-clone-server-chat.json" 2>&1
kill "$SPID" 2>/dev/null
wait "$SPID" 2>/dev/null
rm -f "$ROOT/build/tmp/009i6r/pids/fresh-clone-server.pid"
echo "FRESH_CLONE_TEST_DONE"
