#!/bin/sh
# Run from repository root with model paths and Gforth configured as in the
# handoff. Only the empty scratch destination is populated; no git worktree.
set -eu
root=$PWD
tmp=$root/build/tmp/012c
revision=${FB_REPRO_REV:-b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4}
revision=$(git rev-parse --verify "$revision^{commit}")
base=$tmp/probe-before-$revision
probes=$root/experiments/012c-adversarial-runtime-remediation/probes
export FORTHBRAIN_LIBDIR=${FORTHBRAIN_LIBDIR:-"$root/build"}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$tmp/repro-cache"}
gf=${FORTHBRAIN_GFORTH:-gforth-fast}
case ${1:-} in
  prepare)
    mkdir -p "$tmp"
    mkdir "$base"
    git archive "$revision" \
      forthbrain.fs src architectures backends chat tools tests/test-paths.fs \
      | tar -xf - -C "$base"
    cp tests/*-012c.fs tests/load-catch.fs "$base/tests/"
    # The earlier CLI fixture measures prompt ownership without first
    # asserting strict backend setup (a different, later discovery).
    git show 376d303:tests/cli-prompt-012c.fs > "$base/tests/cli-prompt-012c.fs"
    mkdir -p "$base/build"
    cp "$FORTHBRAIN_LIBDIR"/libforth*.dylib "$base/build/"
    ;;
  before|after)
    version=$1
    case ${2:-} in
      stack|callback|allocation|stops|cli-prompt) script="tests/$2-012c.fs" ;;
      stranded|seed) script="" ;;
      *) echo "specify stack|callback|stranded|allocation|seed|stops|cli-prompt" >&2; exit 2 ;;
    esac
    if [ "$version" = before ]; then
      cd "$base"
      export FORTHBRAIN_LIBDIR="$base/build" XDG_CACHE_HOME="$tmp/repro-before-cache"
    fi
    if [ -n "$script" ]; then exec "$gf" "$script"; fi
    if [ "$2" = seed ]; then exec "$gf" tools/server/api.fs tests/test-paths.fs "$probes/seed-stream.fs"; fi
    exec "$gf" forthbrain.fs -e ": cb { p n t -- } p PROGRESS-LOAD = n 1 = and if -7111 throw then ; : load-s s\" FORTHBRAIN_SMOLLM2\" getenv 64 fb-load ; : show-code dup . ?dup if error\$ type then cr ; ' cb fb-set-progress ' load-s catch . fb-loaded? . brain-open? . cr fb-progress-off ' load-s catch show-code bye"
    ;;
  *) echo "usage: sh reproduce.sh prepare | before|after PROBE" >&2; exit 2 ;;
esac
