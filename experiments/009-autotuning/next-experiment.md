# Next Self-Optimization Experiment

The negative end-to-end result suggests the next step should not be a larger
kernel sweep. It should be an **objective-aligned** autotuner:

1. **Tune the composed path, not isolated medians.** Score candidate
   configurations on short cached prefill + incremental decode, with isolated
   kernel timings only as a prefilter.
2. **Price dispatch and synchronization explicitly.** Include pool wake/join,
   quiescent checks, and cache-signature work in the objective. The selected
   4-worker pool lost to direct kernels on this workload despite winning the
   isolated Q4/Q8 pair benchmark.
3. **Add shape/context-aware dispatch only when the expected gain exceeds the
   dispatch cost.** Measure per-shape Q4_0 winners and per-context attention
   winners, then charge a per-call branch budget.
4. **Tune worker spin/sleep policy.** Compare blocking, bounded-spin, and
   smaller worker counts on short versus long sequences.
5. **Add an amortization-aware objective.** Report tuning cost, profile load
   cost, and the number of inferences needed to repay the search.
6. Keep the same correctness gate, non-executable profile format, immutable
   archives, and user-intervention preservation.
7. Only after selection policy is stable, consider generating new kernels.
