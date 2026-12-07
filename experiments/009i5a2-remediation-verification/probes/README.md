# Reproducing the controls

Use the canonical checkout and the H001 paths in
[environment-comparison.json](../environment-comparison.json). The comparison
worktree was detached at `af1c6c70165a80312356f5cbc7fa217f1ee10c10`; the
passing evidence commit `cb98303` has identical non-experiment source. The
starting-source control uses a `git archive` of
`5649f7424eb9e31dcf14cf6427969964968159b4`. The corrected control overlays only
the one-word production change and its test. A new archive snapshot can be
staged under `build/tmp/009i5a2/` without checking out a second branch.

`prepare_build.py <checkout-or-snapshot> <canonical-build>` generates assembly
and dylibs from that checkout's Forth sources and stages immutable reference
inputs. The broad test expects `../localGGUF` to resolve to the existing model
directory from the run root; use a diagnostic symlink adjacent to a nested
snapshot. Keep native outputs and cache files private to each run root.
For archived-history assertions in a source snapshot, set
`GIT_DIR=<canonical>/.git`, `GIT_WORK_TREE=<snapshot>` and
`GIT_OPTIONAL_LOCKS=0`. Git is used by the tests to read prior trees.

From the selected run root:

```sh
export TERM=xterm-256color OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/tmp/009i5a2/regression-cache"
export TMPDIR="$PWD/build/tmp/009i5a2/system-tmp"
mkdir -p "$TMPDIR"
sh tools/cli/ensure-gforth-libcc.sh
python3 -m unittest discover -v -s tests
```

The fixtures also set cache paths, control terminal dimensions and set or
remove `FORTHBRAIN_LIBDIR`; see the recorded environment. Before the relevant
tests ran, the snapshot received the two byte-for-byte untracked draft copies
and the independent 0.8B stage-B reference fixture from canonical build inputs.

Model-free diagnosis used `gforth -e 'include src/model-native.fs .s cr bye'`
and the same expression with `gforth-fast`, plus:

```sh
gforth -e "$(cat "$PROBES/include-boundaries.fs")"
gforth -e '64 chars .s cr allot .s cr bye'
python3 "$PROBES/run_pool.py" "$PWD"
```

Here `$PROBES` is the absolute path to this directory. On the original source,
the narrow line instrumentation split `Create contract-diagnostic-buf 64 chars`
into `CREATE`, literal `64`, and `CHARS` with `.s` after each boundary. The
module load order controls used `include src/model-portable.fs include
src/interactive-parallel.fs` or `include src/kernel-contract.fs` ahead of
`include src/model-native.fs` in separate clean processes.

Real production gate and D2 tests (with `REVIEW_MODEL` set to the 0.8B GGUF):

```sh
gforth-fast forthbrain.fs "$PROBES/contract-adverse.fs"
TEST_MODE=incremental TEST_LOGITS="$PWD/build/tmp/009i5a2/incremental.bin" \
  gforth-fast forthbrain.fs "$PROBES/stale-state.fs"
TEST_MODE=fresh TEST_LOGITS="$PWD/build/tmp/009i5a2/fresh.bin" \
  gforth-fast forthbrain.fs "$PROBES/stale-state.fs"
```

`contract-adverse.fs` expects the remediated publisher API; `stale-state.fs`
works before and after it. The incumbent capture uses the previous
independent review's `probes/model.fs`: 0.8B `w2` in native and serial modes,
then 27B `long32` with `REVIEW_ACTION=force-step` to commit one real decode
token. Set `FORTHBRAIN_PORTABLE_CORE=1` and omit `FORTHBRAIN_LIBDIR` in the
serial process. The vector manifest retains SHA-256 and byte-difference
results; binary logits are generated into scratch.
