#!/bin/sh
# Minimal launcher for the FORTHBrain standalone OpenAI-compatible server.
# Resolves the repository root, sets default native/cache env vars if unset,
# and execs Gforth on server.fs with all caller arguments intact.
set -eu

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

if [ -n "${FORTHBRAIN_GFORTH:-}" ]; then
  GFORTH_BIN=$FORTHBRAIN_GFORTH
elif command -v gforth-fast >/dev/null 2>&1; then
  GFORTH_BIN=$(command -v gforth-fast)
elif [ -x "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast" ]; then
  GFORTH_BIN="/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"
elif command -v gforth >/dev/null 2>&1; then
  GFORTH_BIN=$(command -v gforth)
elif [ -x "/Users/<user>/local/gforth-1.0.2/bin/gforth" ]; then
  GFORTH_BIN="/Users/<user>/local/gforth-1.0.2/bin/gforth"
else
  echo "error: Gforth 1.0.2 (gforth-fast or gforth) not found; set FORTHBRAIN_GFORTH" >&2
  exit 1
fi

: "${FORTHBRAIN_LIBDIR:=$REPO_ROOT/build}"
: "${XDG_CACHE_HOME:=$REPO_ROOT/build/gforth-cache-010b}"
: "${OPENBLAS_NUM_THREADS:=1}"
export FORTHBRAIN_LIBDIR XDG_CACHE_HOME OPENBLAS_NUM_THREADS

exec "$GFORTH_BIN" server.fs "$@"
