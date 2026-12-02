#!/bin/sh
# Experiment 009G.3 — reproduce the archived CLI transcripts.
# The Qwen transcript uses `gforth cli.fs` exactly as the user-facing command and
# therefore takes about ten minutes for two short turns on this host. Use
# `gforth-fast cli.fs` for an interactive session if the faster engine is okay.
set -eu
cd "$(dirname "$0")/../../.."
mkdir -p experiments/009g3-qwen-generation-cli/evidence
mkdir -p build/scratch-009g3

cat > build/scratch-009g3/cli-qwen.in <<'EOF'
/load qwen35-0.8b
/max-tokens 4
/temperature 0
/context
Hi
/context
What can you do?
/context
/temperature 0.8
/top-k 40
/top-p 0.95
/seed 12345
/thinking
/thinking on
/thinking off
/info
/new
/forth
fb-info
q35m-len .
Variable obs 0 obs !
: observe-hook ( addr n layer -- ) 2drop drop 1 obs +! ;
' observe-hook is q35m-layer-hook
q35m-valid? .
Variable lbuf
fb-model-vocab 4 * allocate throw lbuf !
fb-sampler-greedy
q35m-reset
q35m-valid? .
9419 lbuf @ q35m-step
obs @ .
lbuf @ fb-model-vocab op-select-token .
' q35m-noop-layer-hook is q35m-layer-hook
q35m-reset
9419 lbuf @ q35m-step
lbuf @ fb-model-vocab op-select-token .
q35m-valid? .
chat-resume
/context
/unload
/quit
EOF

XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
  gforth cli.fs < build/scratch-009g3/cli-qwen.in \
  > experiments/009g3-qwen-generation-cli/evidence/cli-qwen.log 2>&1

cat > build/scratch-009g3/cli-smollm.in <<'EOF'
/load smollm2
/max-tokens 16
/temperature 0
Hi
/context
How are you?
/context
/unload
/load qwen35-0.8b
/info
/load smollm2
/unload
/quit
EOF

XDG_CACHE_HOME="$PWD/build/gforth-cache-009" FORTHBRAIN_LIBDIR="$PWD/build" \
  gforth cli.fs < build/scratch-009g3/cli-smollm.in \
  > experiments/009g3-qwen-generation-cli/evidence/cli-smollm2.log 2>&1

echo "wrote CLI evidence"
