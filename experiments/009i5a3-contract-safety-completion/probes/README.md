# Reproduction

Run from the canonical checkout. Use arm64 Gforth 1.0.2, the existing local
models, and the build/cache setup from 009I.5A.2. All diagnostics belong under
`build/tmp/009i5a3/`. Start from source snapshots of `88b20f33` and this
assignment's completed commit (using `git archive <rev>`); the historical
and final checkouts must each have separate generated libraries, caches and
test outputs. For each full snapshot use:

```sh
python3 experiments/009i5a2-remediation-verification/probes/prepare_build.py \
  "$SNAPSHOT" "$PWD/build"
```

The helper prepares a private build and retains its original internal
`build/tmp/009i5a2/` layout inside each 009I.5A.3 snapshot. For broad discovery,
link `../localGGUF` relative to the snapshot to the existing local model
directory and copy `tests/qwen27b-exec-009i2b.fs` and
`tests/qwen27b-generate-009i2b.fs` byte-for-byte into its `tests/`.
Use `GIT_DIR` pointing to the canonical `.git`, `GIT_WORK_TREE` pointing to the
snapshot and `GIT_OPTIONAL_LOCKS=0` for tests that read historical trees.
The staged stage-B and R001 fixtures and pinned independent binaries are
prepared by the helper. Set `TMPDIR` to private assignment scratch.

From the selected snapshot root, export `TERM=xterm-256color`,
`OPENBLAS_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`,
`FORTHBRAIN_LIBDIR="$PWD/build"` and
`XDG_CACHE_HOME="$PWD/build/tmp/009i5a2/regression-cache"`. Then:

```sh
python3 -m unittest -v tests.test_009i5a_acceptance tests.test_pool_safety_009i4r3 \
  tests.test_batched_prefill_009i4d.TestBatchedPrefill009I4D.test_02_native_batched_gemm_exactness \
  tests.test_batched_prefill_009i4d.TestBatchedPrefill009I4D.test_03_smollm2_sequential_fallback_and_interventions
python3 -c 'import unittest; print(unittest.defaultTestLoader.discover("tests").countTestCases())'
python3 -m unittest discover -v -s tests
```

## Before/after and model checks

Export `REVIEW_MODEL` to the local 0.8B GGUF. On the start snapshot:

```sh
gforth-fast forthbrain.fs experiments/009i5a2-remediation-verification/probes/contract-adverse.fs
python3 experiments/009i5a2-remediation-verification/probes/run_pool.py "$PWD"
```

On the final snapshot, use `gforth-fast tests/production-contract-009i5a3.fs`
for the real gate and numerical controls. For the separate bounded 27B trial
set `REVIEW_LARGE=1` and `REVIEW_MODEL=<local 27B GGUF>`. For all incumbent,
hook, portable and serial parity cases:

```sh
python3 "$PROBES/run_models.py" "$BEFORE" "$AFTER" "$OUTPUT"
```

`$PROBES` is the absolute path of this directory. The raw-token state test
uses separate processes per `TEST_STATE_CASE=qualified`, `incompatible` or
`rowloop`. Run `gforth-fast tests/contract-state-009i5a3.fs` once each with
`TEST_STATE_ORDER=incremental` and `fresh` and distinct absolute
`TEST_LOGITS` paths. Compare those outputs with `cmp`. The discovery suite
does the same and requires that the rowloop-profile logits differ from the
qualified FUSED2 ones. To check D6 through the public engine, use
`FORTHBRAIN_PORTABLE_CORE=1 gforth-fast forthbrain.fs "$PROBES/lifecycle.fs"`.

For timing, run `gforth-fast forthbrain.fs "$PROBES/timing.fs"` in before,
after, after, before order with only one trial active. Each trial has one
startup sample and four warm repeats of the same 13-token prompt with seven
committed decode steps. Preserve startup samples; use the warm samples for
the sanity ratio.

`summarize.py` calculates parity statistics, digests and regression totals.
For its scratch layout, write the final model captures under `final-models/`
with `run_models.py`. Write standalone replay vectors to
`captures/final-<case>-<order>.bin` and their console output to
`logs/state-final-<case>-<order>.log`. Capture the four timing runs as
`logs/timing-final-<index>-<baseline|current>.log`. The checked-in regression
record also preserves the preliminary run, which was terminated before D6
stabilized.

## Pinned tooling controls

Use a separate `git archive 0fc0338...` snapshot from R002. Copy the
Forth-authored incumbent dylibs into its private `build/`, and copy the
four existing R002 dylibs into its private `build/r002/`. Rewrite only
the copied Mach-O IDs to `build/r002/<basename>` with
`install_name_tool -id`; ad-hoc sign with `codesign -f -s -`. Verify
`__TEXT,__text` digests do not change. Warm the base libcc wrappers with
`XDG_CACHE_HOME="$R002COPY/build/gforth-cache-r002" sh tools/cli/ensure-gforth-libcc.sh`.
Then run `python3 "$PROBES/run_pinned_tools.py" "$R002COPY"`. The runner uses
the unchanged pinned tool source in the snapshot and two A/B rounds for
status, binding, parameter and input validation. Its timings are outside
the model-level sanity assessment.
