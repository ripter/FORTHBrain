# Next Experiment — Composed Workload Selection with Incumbent Retention

Experiment 009A established modular backends but deliberately did not improve the
optimization strategy. The next experiment should:

1. Select on the composed cached prefill/decode workload, not isolated kernel
   medians.
2. Retain the current static native incumbent unless the candidate configuration
   is faster with a measured uncertainty margin; unsuccessful attempts must leave
   the incumbent active and unchanged.
3. Price worker-pool dispatch, synchronization, and cache-signature overhead.
4. Support context/shape-dependent dispatch only when the expected gain exceeds
   the added branch cost.
5. Reuse backend registry metadata and stable candidate IDs; do not hardcode
   hardware candidates again.
6. Keep profile application/quiescence/cache invalidation and user-intervention
   preservation intact.
7. Preserve the 009 negative result as historical evidence; do not rewrite it.

A later experiment may add a Linux ARM64 / Raspberry Pi package, but only after
demonstrated execution and numerical validation on that hardware.
