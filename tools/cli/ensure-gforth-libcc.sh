#!/bin/sh
# Link Gforth's installed libcc base libraries into the active Gforth cache.
# Gforth's libcc warns when its cache lacks libgflibc/libgfpthread/libgfmmap
# even though the installed copies are usable. This is a runtime-cache UX
# preflight for the CLI, not part of the neural engine.
set -u

gforth_bin="${FORTHBRAIN_GFORTH:-$(command -v gforth 2>/dev/null || command -v gforth-fast 2>/dev/null || true)}"
[ -n "$gforth_bin" ] || exit 0
prefix=$(cd "$(dirname "$gforth_bin")/.." 2>/dev/null && pwd) || exit 0
arch=$(uname -m)
libcc=$(find "$prefix/lib/gforth" -maxdepth 3 -type d -name libcc-named 2>/dev/null | head -n 1)
[ -n "$libcc" ] || exit 0

if [ -n "${XDG_CACHE_HOME:-}" ]; then
  cache_home=$XDG_CACHE_HOME
elif [ -n "${HOME:-}" ]; then
  cache_home=$HOME/.cache
else
  exit 0
fi
cache_root="$cache_home/gforth/$arch/libcc-tmp/.libs"
mkdir -p "$cache_root" 2>/dev/null || exit 0

for name in libgflibc libgfpthread libgfmmap libgfsocket; do
  for so in "$libcc/$name"*.so; do
    [ -e "$so" ] || continue
    ln -sfn "$so" "$cache_root/$(basename "$so")" 2>/dev/null || true
  done
done
exit 0
