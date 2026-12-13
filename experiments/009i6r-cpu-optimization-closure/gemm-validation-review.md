# 009I.6.R — Independent Review of the Corrected GEMM Validation Harness

**Assignment:** 009I.6.R (independent CPU verification and pre-release assessment)
**Reviewed implementation commit:** `6b75dfbe5e9b3b91a8fc4659c9965b7ef8ba5c35` / final `b986f5661a6c65921f27caec1127ef951031f41b`
**Starting HEAD for this review:** `b986f5661a6c65921f27caec1127ef951031f41b`
**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic model or subagent was used.

## 1. What was reviewed

The 009I.5C.R independent review found that the 009I.5C numerical probe accumulated its six
guard-canary results into a single scalar and exercised only one guard with a negative
injection. 009I.6 (Milestone 1, commit `4d4fe646720cfee353bd898fd67c78955c2e10ce`) delivered:

1. a successor probe, `experiments/009i6-native-elementwise/probes/009i6-gemm-validation-probe.fs`
   (407 lines, new file);
2. an additive update to the maintained durable test `tests/r002-gemm-contract-009i5c.fs`
   (`check-raw-shape` guards on `W`, `X`, `Yref`, `Ycand` with eight independently verified
   boundaries plus a `check-guard-detection` negative self-test);
3. an `AGENTS.md` benchmark-evidence rule.

This review verified the correction by source inspection and by independent re-execution.

## 2. Independent reproduction

Command (repository root, `FORTHBRAIN_LIBDIR=$PWD/build`, `XDG_CACHE_HOME=$PWD/build/tmp/009i6r/gforth-cache`):

```sh
gforth-fast experiments/009i6-native-elementwise/probes/009i6-gemm-validation-probe.fs            # TEST_INJECT=0
for m in 1 2 3 4 5 6 7; do TEST_INJECT=$m gforth-fast .../009i6-gemm-validation-probe.fs; done
```

| Run | Cases | Fails | W-pre | W-post | X-pre | X-post | Y-pre | Y-post | bytes_differ | stack_fail | Status | Exit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| main sweep (`TEST_INJECT=0`) | 7,628 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | PASS | 0 |
| inject 1 (W-pre) | 1 | 1 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | FAIL | 1 |
| inject 2 (W-post) | 1 | 1 | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | FAIL | 1 |
| inject 3 (X-pre) | 1 | 1 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | 0 | FAIL | 1 |
| inject 4 (X-post) | 1 | 1 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | FAIL | 1 |
| inject 5 (Y-pre) | 1 | 1 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | FAIL | 1 |
| inject 6 (Y-post) | 1 | 1 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | FAIL | 1 |
| inject 7 (1-ULP output) | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | FAIL | 1 |

Raw logs: `logs/gemm-validation-main.log`, `logs/gemm-validation-inject-{1..7}.log` in this archive.
The main sweep reproduces the archived counts exactly (7,628 cases; 7,590 direct raw-kernel and
dispatcher cases, 8 dispatcher-boundary cases, 4 `B=1` fused2 GEMV cases, 6 exceptional-value
cases, 18 adversarial binary64 cancellation cases and 2 negative controls).

## 3. Verification of the required properties

| Required property | Finding | Evidence |
|---|---|---|
| Independent W/X/Y guard checking | **Confirmed.** Six separate counters (`w_pre_bad`, `w_post_bad`, `x_pre_bad`, `x_post_bad`, `y_pre_bad`, `y_post_bad`) are accumulated and reported separately; each of the six boundaries is corrupted by exactly one injection mode and is the only counter that fires. | Source inspection of the probe; injection table above. |
| Data-stack and floating-point stack balance | **Confirmed.** `depth`/`fdepth` are sampled before and after the kernel and across the complete guarded case; `stack_fail=0` in all eight runs, including every negative run (so the harness does not report a stack leak while detecting an injected fault). | Logs above. |
| Detection of boundary corruption | **Confirmed.** All six boundaries are detected individually, with `rc=1`. | Injection modes 1–6. |
| Detection of injected numerical defects | **Confirmed.** A 1-ULP flip in the candidate output is reported as `bytes_differ=1` with `rc=1` and no guard counter set, i.e. output corruption and guard corruption are distinguishable. The two adversarial cancellation controls (`wrong.bf16.f32acc` at `K=264` and `K=520`) mismatch on all 8 rows while all 18 qualified kernel checks mismatch on 0 rows. | `logs/gemm-validation-main.log`. |
| Preservation of historical experiment files | **Confirmed.** `git diff --name-status ebe0864..HEAD -- experiments/` lists changes only under `experiments/009i6-native-elementwise/`; no file under `experiments/009i5c-batched-gemm-integration/` or any other historical archive was modified. The only pre-existing file changed by Milestone 1 is the maintained test `tests/r002-gemm-contract-009i5c.fs` and `AGENTS.md`. | `archive-integrity.json`. |

## 4. Findings

### F1 (minor, historical review wording) — the 009I.5C.R description of the 009I.5C probe is inaccurate for the committed file

`experiments/009i5cr-batched-gemm-verification/numerical-contract-review.md` §7 (and the
009I.5C.R `REPORT.md` summary) states that the 009I.5C probe "binds only the two Y-buffer
guards; the W and X guard results are computed and then discarded, and two stack cells leak
per case". The quoted snippet omits the `+` tokens that the committed file contains on lines
172 and 174:

```forth
170:   wb CANARY_SZ check-canary
171:   wb CANARY_SZ woff + wsz + + CANARY_SZ check-canary +
172:   xb CANARY_SZ check-canary +
173:   xb CANARY_SZ xoff + xsz + + CANARY_SZ check-canary +
174:   yb CANARY_SZ check-canary +
175:   yb CANARY_SZ ysz + + CANARY_SZ check-canary + { cbad }
```

With those tokens the six results are summed into one value: there is no stack leak and the
W/X guard results do contribute to `cbad`. The 009I.6 correction document
(`gemm-validation-correction.md`) identified this misquote correctly. The substantive weakness
that remains true is that the six guards share one scalar (so a single failure cannot be
attributed to a boundary), that the negative injection covered only `W-post`, and that guard
verification sat outside the stack-balance assertion. Those are exactly what the corrected
harness fixes.

**Impact:** none on the implementation or on the 009I.6 evidence. It matters only for readers
of the immutable 009I.5C.R archive, whose "two stack cells leak" sentence should be read
together with this note. No historical file was or should be edited.

### F2 (informational) — the durable test was updated in place

`tests/r002-gemm-contract-009i5c.fs` is a maintained test, not an experiment archive, so the
in-place update is legitimate. Its previous revision remains reachable in Git history. The
durable suite `tests/test_009i5c_batched_gemm.py` (4 tests) is re-run as part of the
independent focused regression (see `focused-regression-results.json`).

### F3 (informational) — scope of the corrected harness

The corrected probe validates the R002 BF16/FP16 batched GEMM kernels and their dispatchers.
It does not re-validate the Q8_0 GEMV/GEMM path, which remains covered by the 009I.4D and
009I.5A–009I.5B evidence. No claim in this review should be read as extending to Q8_0.

## 5. Assessment

The corrected GEMM validation harness is **verified**. The 7,628-case positive sweep and all
seven negative injection runs reproduce exactly as archived, the six guard boundaries are
checked independently, stack balance is asserted, boundary corruption and numerical corruption
are separately detectable, and no historical experiment file was modified.
