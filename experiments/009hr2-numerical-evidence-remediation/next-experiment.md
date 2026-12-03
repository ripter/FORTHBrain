# Next experiment proposal

## Priority 1 — close the extended numerical attribution (bounded)

Goal: determine whether the remaining 19-position absolute/cosine failures are
caused by a specific operation boundary or are irreducible chaotic amplification
under the current arithmetic contract.

Suggested bounded steps:

1. Replay the captured layer-0 inputs and compare the exact quantization
   decisions at every token/block, not only token 9 block 21. Record which
   blocks change `fp16(d)` and which change `int8 qs`.
2. Replace one operation at a time (RMSNorm rounding, Q8_0 quantizer tie rule,
   FP16 GEMV accumulation order) while keeping the rest of the execution fixed.
   Re-run the 19-position workload and report the change in the failure set.
3. Treat the block-21 token-9 scale flip as an observation, not a proven cause.
   Search for the earliest downstream tensor whose difference actually changes a
   discrete quantization decision.
4. Stop when either (a) a specific operation change removes the failures under
   the unchanged bounds, or (b) the remaining failures are shown to be sensitive
   to a documented arithmetic choice that would require a new contract.

Do not relax `0.5` absolute or `0.9995` cosine bounds.

## Priority 2 — explain the intermediate hidden position-2 observation

Goal: decide whether the `0.5437` absolute / `0.0251` relative final-hidden
difference at position 2 is expected under the established arithmetic or is a
defect.

Suggested steps:

1. Compare prefill and sequential step at position 2, with the same inputs and
   workers.
2. Trace layer 23 output and the final RMSNorm at position 2 against pinned
   llama.cpp.
3. Determine whether the 009G.2 final-hidden bound is intentionally
   final-position-only. If per-position parity is required, define that contract
   explicitly before applying the bound.

## Priority 3 — 27B readiness gate

Only after Priorities 1 and 2 are bounded:

1. Write a 27B-specific numerical, memory and performance acceptance plan.
2. Obtain explicit authorization for a limited 27B probe (metadata plus a small
   number of layers or tokens).
3. Keep the complete 27B execution out of scope until that plan is approved.

## Deferred implementation work

- Worker-pool abort/release protocol.
- Mutable hook-policy invalidation contract.
- SiLU hook coverage.
- General refactoring.

These remain outside the numerical-evidence scope and should not be bundled into
the next numerical experiment unless a corrected test produces a minimal
implementation reproducer.

## Cost control

Use the existing captured tensors and the existing 0.8B Brain. Do not download
models, add GPU paths, add new kernels, or execute the complete 27B model.
Commit each bounded milestone.
