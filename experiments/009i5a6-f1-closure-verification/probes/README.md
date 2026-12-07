# 009I.5A.6 — Reproduction

Narrow closure verification of F-1 on the canonical checkout at
`72f8e527acdeeacea206bd468df096c7c14a8c7f`. Nothing here modifies production
code or any historical archive.

## Environment

```sh
repo=$PWD
out=$repo/build/tmp/009i5a6
probe=$repo/experiments/009i5a6-f1-closure-verification/probes
mkdir -p "$out"/{logs,captures,data,gforth-cache}
export TERM=xterm-256color OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export FORTHBRAIN_LIBDIR="$repo/build"
export XDG_CACHE_HOME="$out/gforth-cache"
sh tools/cli/ensure-gforth-libcc.sh
export REVIEW_MODEL=/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
unset FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_BATCH_SIZE
```

`src/arm64/` and `architectures/` are unchanged between the previous
independent review commit and HEAD, so the canonical `build/` native libraries
are valid for this HEAD. The `dlopen` and `ld: warning` lines Gforth emits while
resolving the libcc cache are benign; the native dylibs load.

## 1. Archived 009I.5A.4 probe C, unmodified, against HEAD

```sh
sh "$probe/run_archived_probe_c.sh"
```

Ten runs. Expected result: `unchanged` and `incompatible` complete in both
orders; the three F-1 cases fail in `incremental` order at their first
`GAP ...: signature still matches` assertion and complete in `fresh` order.
That failure is the evidence the defect no longer reproduces. Summary:
`evidence/logs/archived-probe-c-summary.txt`.

## 2. Corrected-expectation adaptation

```sh
sh "$probe/run_corrected_probe.sh"
```

Twelve runs (six cases × two orders), all `009I5A6_PROBE_OK`. Each writes a
`RESULT` line and a complete 993,280-byte logit vector. Summary:
`evidence/logs/corrected-probe-summary.txt`.

### Adaptation notes

`probe-c-corrected.fs` is derived from
`experiments/009i5a4-final-contract-verification/probes/probe-c-persistent-state.fs`
and keeps its prompt, sentinel kernels and production entry points. The
adaptations, all confined to this file:

1. The three F-1 cases invert their expectations. The corrected signature must
   mismatch, the cache must be invalid, the pending continuation must throw, and
   the replay must recompute the whole prompt with reason `state-invalidated`.
2. The `unchanged` final policy registers a dormant qualification, so "unchanged
   retains incremental reuse" is tested against a real non-active configuration
   write rather than against the absence of any change.
3. A `forwarded-gemv` case (FUSED2 → rowloop forwarder retarget) is added using
   the fixture published by 009I.5A.5. It is the numerically non-benign control
   for the F-1 class; the archived probe C has no such case.
4. Every case prints one machine-readable `RESULT` line, including the
   execution path actually taken, and dumps full logits to `TEST_LOGITS`.
5. The `unchanged` batched-prefill assertion accepts any effective batch above
   one, because the reused-prefix length determines the chunk size.

`run-fresh` asserts that zero prefix tokens were reused, so an order-dispatch
regression cannot silently turn a fresh run into an incremental run. An earlier
draft of this probe did exactly that — it compared `TEST_STATE_CASE` instead of
`TEST_STATE_ORDER` — and was corrected before any result was accepted.

The probe's `require` path is `../../../forthbrain.fs`, matching the archive
depth, so it runs from this directory. The executed copy in
`build/tmp/009i5a6/scripts/` differs only in that one path.

## 3. Requested-chunk-size boundary

```sh
gforth-fast "$probe/chunk-size-boundary.fs"
```

One run. Measures whether the requested prefill chunk size participates in the
state signature. It does not; see `REPORT.md` and `integration-readiness.md`.
Log: `evidence/logs/chunk-size-boundary.log`.

## 4. Complete numerical comparisons

```sh
python3 "$probe/numerical_compare.py"
```

Decompresses every archived 009I.5A.5 logit vector, checks its length and
SHA-256 against `evidence/logit-manifest.json`, and compares it with the live
captures from step 2. Exit status 0 requires all of: live incremental equals
live fresh for all six cases; live fresh equals archived corrected fresh for all
six cases; archived corrected incremental equals archived corrected fresh for
all six cases; archived before-fresh equals after-fresh; the bounded 27B pair
agrees; all ten incumbent captures agree; the rowloop control genuinely differs
from the incumbent; and the public continuation control agrees. Output:
`evidence/data/numerical-comparisons.json`, `evidence/data/numerical-checks.txt`.

## 5. Archive integrity

```sh
python3 "$probe/verify_integrity.py"
```

Raw-byte comparison of every tracked blob against its pinned Git tree, for
`experiments/` at both the previous review commit and the starting HEAD, for
production paths at the starting HEAD, for the R002 worktree tree, HEAD and
status, and for the two untracked recovery drafts. Exit status 0 requires
`all_preserved`. Output is recorded in `archive-integrity.json`.

## 6. Focused acceptance tests

```sh
python3 -m unittest -v tests.test_009i5a_acceptance
```

Nine tests, including both policy regressions added by 009I.5A.5. These pass on
HEAD. The full broad suite was not rerun; the archived 282/282 run was verified
from its log and digests, and the current tree independently discovers 282
tests.
