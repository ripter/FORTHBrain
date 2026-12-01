# Experiment 009 — Hardware- and Model-Specific Autotuning

**Starting commit:** `3b25cacd8ec5e38dd0b3978d304a5ac86bb546e3`  
**Scope:** Bounded, Forth-authored automatic selection of **existing** numerical
implementations for the Apple M3 Max + SmolLM2-135M Q4_0 reference configuration.
No new numerical kernels, no GPU, no model training, no cross-architecture claims.

**Bottom line: the mechanism works, but it did not find a better end-to-end
configuration than the existing static native default.** The autotuned profile is
correct and loadable, but on an independent workload it is about **20.5% slower**
than the static native default. A negative performance result is acceptable and
is reported as such.

## What was implemented

`src/autotune.fs` implements, in Forth:

- hardware and Brain identity capture;
- a bounded 21-candidate inventory over existing kernels;
- a correctness gate against existing portable scalar references;
- staged, median-based benchmarking with alternating candidate order;
- selection with a 2% uncertainty preference for established defaults;
- application through the existing DEFER operation boundaries and worker pool;
- in-memory configuration snapshot/restore;
- a versioned, non-executable `key=value` profile format;
- strict profile validation (hardware, Brain identity/checksum, version,
  candidate/quantizer names, worker counts, validation status, current gate);
- raw benchmark evidence under the shared `build/` output policy.

The optimization policy is not in Python or C. Python is used only for test
orchestration and parsing/recording results. The runnable demonstration is
`examples/autotune-demo.fs`.

## Candidate operations automatically evaluated

21 candidates in five families:

| Family | Candidates |
|---|---|
| Q4_0 x Q8_0 GEMV | scalar, rowloop, fused2, fused4 |
| Q8_0 x Q8_0 GEMV | scalar, rowloop, fused2, fused4 |
| Q4_1 x Q8_1 GEMV | scalar, rowloop, fused2, fused4 |
| Cached attention | portable, dotnative, NEON per-head stages, shared GQA-3 NEON |
| Worker pool | 1, 2, 4, 8, 12 workers with existing 5000-cycle spin |

Representative workloads used actual Brain tensors (`attn_q`, `ffn_gate`,
`token_embd`, `ffn_down`) and real captured activations for GEMV. Cached
attention used deterministic synthetic FP32 buffers at the Brain's true
dimensions and contexts 8, 64, 256, 512, 1023.

## How incorrect candidates were rejected

Every candidate ran on the same prepared buffers as its portable scalar
reference before any timing. GEMV tolerance was
`max(1e-4, max_abs(reference) * 1e-5)`; attention tolerance was
`max(1e-5, max_abs(reference) * 2e-5)`. Non-finite outputs were rejected.

A deliberately incorrect test-only candidate (`bad-fast-zero`) writes zero
outputs and is faster than every valid kernel. It failed the gate, was
benchmarked only for evidence, and was never selected. The test output records
`BAD_VALID=0`, `BAD_NOT_SELECTED=-1`.

## Selected configuration

| Field | Selected |
|---|---|
| Q4_0 GEMV | `gemv-q4-q8-forth-fused4` |
| Q8_0 GEMV | `gemv-q8_0-q8_0-forth-fused2` |
| Q4_1 GEMV | `gemv-q4_1-q8_1-forth-fused4` |
| Cached attention | `causal-gqa-attn-cached-neon-gqa3` |
| Workers / spin | 4 / 5000 |
| Quantizers | existing NEON Q8_0/Q8_1 defaults |

Measured operation medians (microseconds): Q4_0 combined 23, Q8_0 vocabulary 471,
Q4_1 ffn_down 20, cached attention combined 269, worker combined 193. Raw
per-candidate data is in [`raw-results.csv`](raw-results.csv).

## Does the winner depend on tensor shape or context length?

The bounded search used one combined Q4_0 shape workload and one combined
attention-context workload; it did **not** implement shape/context-dependent
dispatch. Attention context scaling was measured, and shared GQA-3 was the
fastest attention candidate across the tested contexts, so context dependence is
plausible but not separated into a dispatch policy. Shape-dependent Q4 dispatch
remains an untested hypothesis: adding a dispatch test per call would itself
cost time, and this experiment did not establish that the gain would repay it.

## Does it outperform the previous static native defaults?

**No.** Independent workload: 16-token prompt from a token sequence distinct
from the tuning sequence, 8 greedy tokens generated through the existing cached
boundaries.

| Configuration | Prefill µs | Decode µs | Total µs | Relative to B |
|---|---:|---:|---:|---:|
| A: fully portable | 3,725,997 | 1,957,369 | 5,683,366 | 72.5x slower |
| B: static native default | 51,528 | 26,866 | 78,394 | 1.00x |
| C: autotuned | 62,520 | 31,916 | 94,436 | **1.205x slower** |
| D: manual strong (8 workers all ops + GQA-3) | 109,583 | 50,125 | 159,708 | 2.04x slower |

Context prefill scaling (µs), C vs B:

| Context | B native | C autotuned | C/B |
|---:|---:|---:|---:|
| 16 | 50,438 | 60,824 | 1.206 |
| 128 | 448,710 | 553,115 | 1.233 |
| 384 | 1,638,810 | 1,994,655 | 1.217 |
| 768 | 4,222,420 | 4,755,398 | 1.126 |
| 1023 | 6,571,700 | 7,266,201 | 1.106 |

The autotuned profile never beats the static default in this independent
evaluation. The most likely cause is worker-pool dispatch/synchronization
overhead on these relatively small row counts and short sequence, which the
isolated kernel benchmark did not price.

## Does any improvement generalize?

No improvement was found to generalize. The operation-level winner was a valid
and measurable kernel (fused4/fused2/GQA-3), but the complete model configuration
selected by combining isolated medians was slower end to end. This is the central
scientific result: **faster isolated kernels do not imply a faster configuration.**

## Total tuning cost, profile load, amortization

- Total tuning time (9 reps, 21 candidates, validation + benchmarks): **1,065,772 µs ≈ 1.07 s**.
- Profile load + compatibility validation: **1,307 µs ≈ 1.3 ms**.
- Amortization: **not achievable for this profile on this workload**. C is
  slower, so there is no faster-inference interval that recovers tuning cost.
  The profile adds about **+16.0 ms per 8-token generation** relative to B.
- Empty pool-dispatch overhead measured in the evaluation: 1 µs at 4 workers
  (C); 22 µs at 8 workers (D). The selected 4-worker pool is not the dominant
  cost by itself, but the parallel path still loses to direct static kernels on
  this workload.

## Can incompatible profiles be rejected?

Yes. The profile loader rejected all mutated profiles:

- hardware identity mismatch;
- Brain structural identity mismatch;
- unsupported version;
- invalid worker count (`3`);
- unknown Q4 candidate name;
- non-`pass` validation status;
- unknown quantizer name.

It accepted a valid direct-worker profile (`workers=1`). It also re-validates
the selected candidates against the current correctness gate before applying.
Rejection evidence is in [`profile-validation-results.json`](profile-validation-results.json).

## Does interactive neural programmability remain intact?

Yes. Applying a profile changes only the tuned operation boundaries. A custom
user binding of `op-transformer-block-cached` survived profile application, cache
invalidation, explicit reset, and restore. Existing portable selectors,
activation intervention tests, KV-cache tests, quantizer tests, and generation
regressions all passed (13/13 combined focused + regression tests; no tolerances
relaxed).

## Correctness and regression evidence

- Focused autotuning tests: **5/5 passed**.
- Combined focused + existing regression tests: **13/13 passed**, 0 failures.
- Portable Q4_0 reference path remains exact (`max_abs_diff == 0.0`).
- KV cache is invalidated on neural configuration change and becomes valid again
  only after explicit `kv-reset`.
- Profile save/load/apply/restore round-trip reproduces the same selected tokens
  under the same applied profile (demo `roundtrip_match=-1`).
- Different valid attention candidates (GQA-3 vs NEON per-head) can change greedy
  tokens; this is a floating-point reduction-order effect, not a correctness
  failure.

## Archive, Git, and scope

All 311 tracked archive files present at the starting commit remain unchanged
(sorted manifest SHA-256 `76798e3e60cf2c7c340546b3b117101752a25de7c489337c76251fe705ccadce`).
Generated profiles, raw CSV, and logs are archived under this experiment; ordinary
reproduction writes under `build/autotune`. No historical archive was modified.

**This experiment does not claim** security review, production readiness, legal
clearance, cross-platform support, GPU support, new kernels, or validated semantic
control. It establishes a bounded Forth autotuning mechanism and reports its
actual, negative end-to-end usefulness on this host and model.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic
models, no model advisors. No push or publication.
EOF