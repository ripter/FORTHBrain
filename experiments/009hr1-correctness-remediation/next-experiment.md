# Next experiment — 009HR.2

Experiment 009HR.1 closed the demonstrated public state-transaction failures, the
native DeltaNet scalar tail, the convolution ABI lifetime defect, the recurrent
exception-propagation defect, the recurrent Q8 scratch under-allocation, the
convolution tensor-type check and several tightly scoped P2/P3 items. It did not
attempt to eliminate the extended numerical differences or to run the 27B model.

## Recommended scope for 009HR.2

1. **Numerical attribution and parity methodology.** Reproduce the 19-position
   capture analysis with the corrected rounding-mode reconstruction, and determine
   which positions remain outside the absolute-error and cosine checks. Keep
   top-1, absolute error and cosine as separate reported quantities.
2. **Recurrent validation coverage.** Expand native DeltaNet and convolution
   coverage beyond the current model-shaped widths, including unaligned tails,
   multiple steps, nonzero initial state, head ratios other than 1:1 and 3:1, and
   independent binary64 references. Preserve exact portable/native comparisons
   where the contract requires them.
3. **Worker-pool error protocol.** Add a pool-wide error/abort path so a kernel
   exception releases `pool-busy`, wakes/joins workers, and rethrows the original
   exception. Add a fault-injection test.
4. **Hook-policy invalidation.** Decide whether mutable hook parameters are part of
   the supported contract. If so, add an explicit dirty/invalidate operation and
   document when rebuild is required.
5. **27B readiness.** With the corrected scratch sizing and F32 convolution check,
   re-evaluate memory capacity and a bounded 27B execution plan. Do not execute the
   complete model until the guard is deliberately replaced by a validated
   configuration and the numerical checks are established.
6. **Historical archive-test policy.** Keep the corrected addition-tolerant
   predicate and consider consolidating the repeated archive-integrity checks into
   one manifest-based test.

## Non-goals

- No API server, Brainware, GPU support, training, new hardware targets, broad
  autotuner work or general architectural rewrite.
- No relaxation of existing numerical tolerances.
- No rewriting of historical experimental evidence.
