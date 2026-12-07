# Reproduce 009I.5A.5

Run from the canonical checkout on Apple ARM64 with Gforth 1.0.2, the existing
local Qwen3.5-0.8B and Qwen3.8-27B models, and the pinned independent test
fixtures already present in the canonical `build/`. These commands use fresh
snapshot directories under the assignment's scratch area.

```sh
repo=$PWD
scratch=$repo/build/tmp/009i5a5
probe=$repo/experiments/009i5a5-execution-policy-state-compatibility/probes
before=e9aaaf82c0d0412b2c89298d2a08f58a0c374930
mkdir -p "$scratch"/baseline "$scratch"/candidate "$scratch"/system-tmp
export TERM=xterm-256color OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$scratch/system-tmp"
unset FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_BATCH_SIZE
git archive "$before" forthbrain.fs src architectures backends tools tests \
  experiments/009i5a3-contract-safety-completion/probes \
  experiments/009i5a4-final-contract-verification/probes |
  tar -xf - -C "$scratch/baseline"
git archive HEAD | tar -xf - -C "$scratch/candidate"
ln -s "$repo/../localGGUF" "$scratch/localGGUF"
cp tests/contract-state-009i5a5.fs "$scratch/baseline/tests/"
cp tests/qwen27b-exec-009i2b.fs tests/qwen27b-generate-009i2b.fs "$scratch/candidate/tests/"
```

Prepare each snapshot's own native libraries and libcc caches with the existing
builder below. It also stages the pinned reference binaries and rpaths, SmolLM2
fixtures and other inputs needed by broad regression. For the archived run, the
candidate was prepared with this helper. The baseline's smaller build used
009I.5A.4's `prepare_native.py`; its version-reporting step failed because this
Gforth prints its version to stderr. All eleven assembly files and libraries
had already been generated. The archived build log and separately warmed
baseline libcc cache record that attempt; the following builder works for both.

```sh
builder="$repo/experiments/009i5a2-remediation-verification/probes/prepare_build.py"
python3 "$builder" "$scratch/baseline" "$repo/build"
python3 "$builder" "$scratch/candidate" "$repo/build"
```

## Policy, state and byte-level parity

```sh
python3 "$probe/run_checks.py" "$scratch/baseline" "$scratch/candidate" "$scratch/replayed"
```

The replay driver launches a new model process per case and order. For
`incremental`, it produces a cached eight-token prefix and a pending token
under the initial policy, changes the policy, attempts `fb-continue`, and
extends the prompt to 16 tokens through `fb-generate-tokens-incremental`.
For `fresh`, it installs that same final policy **before** any prompt work,
then evaluates all 16 tokens once. The two processes write complete logits
to separate files. `TEST_STATE_OBSERVE=1` on the baseline bypasses only the
assertions that distinguish the corrected behavior so the stale vector can
also be captured. Individual runs can be reproduced in either snapshot with
`gforth-fast tests/contract-state-009i5a5.fs`, using `REVIEW_MODEL`,
`REVIEW_LARGE` (0 or 1), `TEST_STATE_CASE`, `TEST_STATE_ORDER`,
`TEST_STATE_OBSERVE` and an absolute `TEST_LOGITS` path. The six 0.8B cases
are listed in `run_checks.py`; the 27B policy run uses `gap-batchcapable`.

The original independent reproduction is also replayable from `baseline`
using the archived `probe-c-persistent-state.fs` in `incremental` order.
Its positive assertions for the old F-1 behavior are intentional.

On the candidate, run the original independent A and B controls and the
durable acceptance tests:

```sh
cd "$scratch/candidate"
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/tmp/009i5a2/regression-cache"
export REVIEW_MODEL="$repo/../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
export PROBE_OUT="$scratch/replayed/captures"
review=experiments/009i5a4-final-contract-verification/probes
gforth-fast "$review/probe-a-slices-qualification.fs"
gforth-fast "$review/probe-b-production-path.fs"
python3 -m unittest -v tests.test_009i5a_acceptance
```

The 0.8B continuation control commits a fixed non-EOG pending token after
replay or fresh prefill under the selected rowloop GEMV. Run both orders
from the candidate and compare the full logits after `fb-continue`:

```sh
continued=experiments/009i5a5-execution-policy-state-compatibility/probes/replayed-continuation.fs
for order in incremental fresh; do
  TEST_STATE_ORDER="$order" TEST_LOGITS="$scratch/replayed/captures/continued-$order.bin" \
    gforth-fast "$continued"
done
cmp "$scratch/replayed/captures/continued-incremental.bin" "$scratch/replayed/captures/continued-fresh.bin"
```

## Broad discovery, timing and integrity

From `candidate`, with the same library/cache environment:

```sh
export GIT_DIR="$repo/.git" GIT_WORK_TREE="$PWD" GIT_OPTIONAL_LOCKS=0
python3 -c 'import unittest; print(unittest.defaultTestLoader.discover("tests").countTestCases())'
python3 -m unittest discover -v -s tests
```

For the bounded timing, use the existing `timing.fs` under the 009I.5A.3
`probes/` folder. Run `gforth-fast forthbrain.fs "$timing_probe"` inside each
snapshot in baseline, candidate, candidate, baseline order. Use each
snapshot's own native libraries and libcc cache, the same 0.8B model and
one active trial at a time. Take sample 0 as startup and samples 1–4 as
warm measurements.

Run `python3 "$probe/verify_integrity.py"` with Git environment overrides
unset. It checks raw historical tracked bytes, the R002 tracked tree and
both untracked recovery drafts against their pinned identities.
