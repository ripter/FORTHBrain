# 009I.6 — GEMM Validation Harness Correction

## 1. Audit of Historical Probes and Maintained Tests

We audited the historical 009I.5C probe, the 009I.5C.R independent verification
probe, and the maintained durable contract test suite **without modifying any
historical experiment archive file**:

1. **`experiments/009i5c-batched-gemm-integration/probes/009i5c-numerical-probe.fs` (lines 170–175, preserved byte-for-byte):**
   - Inspection and a direct Gforth stack-delta check show that the actual
     committed file contains `+` on lines 171, 172, 173, 174, and 175 (leaving
     net stack depth unchanged when binding `{ cbad }`). The 009I.5C.R review
     (`experiments/009i5cr-batched-gemm-verification/numerical-contract-review.md:144-149`)
     misquoted lines 172 and 174 without those two `+` tokens.
   - **Real weaknesses remaining in the 009I.5C probe:**
     - All six guard-canary checks (`W-pre`, `W-post`, `X-pre`, `X-post`,
       `Y-pre`, `Y-post`) were summed into a single `cbad` scalar rather than
       tracked and verified independently.
     - Guard verification occurred outside the `depth`/`fdepth` balance assertion.
     - Negative self-testing (`TEST_INJECT=1`) injected corruption only into the
       `W-post` guard (1 of 6 guards), leaving `W-pre`, `X-pre`, `X-post`,
       `Y-pre`, and `Y-post` unverified by negative tests.
2. **`tests/r002-gemm-contract-009i5c.fs` (`check-raw-shape`, maintained durable test):**
   - Previously allocated 128-byte guard canaries only around `Yref` and
     `Ycand` (`W` and `X` had no guard canaries at all).
   - Had no negative guard-corruption self-tests.

## 2. Additive Corrections Implemented

### A. Successor Validation Probe
Created `experiments/009i6-native-elementwise/probes/009i6-gemm-validation-probe.fs`:
- Guards all six buffer boundaries independently with 64-byte `$A5` canaries
  and records separate failure counters: `w_pre_bad`, `w_post_bad`, `x_pre_bad`,
  `x_post_bad`, `y_pre_bad`, `y_post_bad`.
- Verifies `depth` and `fdepth` balance both across the kernel execution and
  across the entire guarded test case (`stack_fail`).
- Implements independent negative self-tests for every guard boundary and
  output ULP corruption (`TEST_INJECT=1..7`).

### B. Maintained Durable Contract Test Update
Updated `tests/r002-gemm-contract-009i5c.fs`:
- `check-raw-shape` now allocates 128-byte `$5A` guard canaries around `W`,
  `X`, `Yref`, and `Ycand`, verifies all eight guard boundaries independently
  (`W-pre`, `W-post`, `X-pre`, `X-post`, `Yref-pre`, `Yref-post`, `Ycand-pre`,
  `Ycand-post`), and checks `depth`/`fdepth` balance across the complete word.
- Added `check-guard-detection` negative self-test verifying that pre-guard and
  post-guard corruption are detected independently with zero stack leak.

## 3. Results

- Full corrected sweep (`TEST_INJECT=0`): **7,628 cases**, `fails=0`,
  `w_pre_bad=0`, `w_post_bad=0`, `x_pre_bad=0`, `x_post_bad=0`,
  `y_pre_bad=0`, `y_post_bad=0`, `guards_total_bad=0`, `bytes_differ=0`,
  `stack_fail=0`, `status=PASS`.
  - Adversarial binary64 cancellation (`K=264 -> $40780000`, `K=520 -> $40FC0000`):
    negative binary32 control mismatched on all 8 rows as required (`mismatches=8`);
    all 18 portable/incumbent/R002 kernel checks passed with `mismatches=0`.
  - Direct raw-kernel & dispatcher sweeps (`6 × 1,265 = 7,590` cases including
    unaligned `W+2`/`X+4`, `ldy > M`, `M=1025`, `K <= 16384`): `0` failures.
  - Dispatcher bounds (`K=16385`, `B=9`, `B=16`): `8` cases, `0` failures.
  - `B=1` fused2 GEMV parity (`M=65`, `K=1033, 5121`): `4` cases, `0` failures.
  - Exceptional values (`NaN`, `±Inf`, `-0.0`, subnormals, max finite): `6` cases, `0` failures.
- Negative self-tests (`TEST_INJECT=1..7`): all 7 exited with `rc=1` and
  reported the exact targeted fault (`w_pre_bad=1` for mode 1, `w_post_bad=1`
  for mode 2, `x_pre_bad=1` for mode 3, `x_post_bad=1` for mode 4,
  `y_pre_bad=1` for mode 5, `y_post_bad=1` for mode 6, `bytes_differ=1` for
  mode 7, with `stack_fail=0` across all runs).
- Durable regression suite `tests/test_009i5c_batched_gemm.py`: **4/4 passed**
  (`Ran 4 tests in 10.231s`, `OK`).
