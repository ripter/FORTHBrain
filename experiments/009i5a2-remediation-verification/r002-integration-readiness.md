# R002.C integration readiness

**Overall disposition: C — significant unresolved contract correctness
problem. Do not authorize Step 2.**

**A. Contract architecture correctness.** Incumbent raw/inline dispatch,
registered equivalent forwarding, C3/C4/D4, and the D2 raw/inline/profile
invalidation passed. B2, C1, C2 and C5 remain incomplete. The decisive
finding is C5: a real Qwen prefill accepted an explicitly different
rowloop GEMM with the incumbent FUSED2 GEMV at B=8. There are also proven
restricted-worker checks that pass the wrong address/dimensions or leak
stack cells.

**B. Regression environment and production readiness.** A small production
load-time regression was identified and corrected. The incumbent passes
the clean broad-run criterion: 277 discovered, 277 executed, 277 passed with
zero failures, errors, or skips. See [regression-results.json](regression-results.json).
Incumbent coverage does not qualify the adverse contract configurations.
The wider native worker stability risk remains open.

## Bounded follow-up

1. Preserve the first failing family and field through a complete
   batch-eligibility query, and rerun B2 for all three families and missing
   token kinds.
2. Qualify the concrete GEMV, raw GEMM, and inline GEMM identities against
   the numerical tier, with verified equivalent forwarders. Exercise
   both unpublished token mutation and deliberately mixed publication;
   keep the D2 mutation and independent fresh-replay control.
3. Fix actual GEMV arguments and validate worker start/count restrictions
   on both dispatch paths. Assert no work, unchanged canaries, and unchanged
   data-stack depth on refusals and on accepted restricted dispatches.
4. Re-run the adverse Step 1 cases and require a fresh clean broad result
   after those changes. Track the wider worker instability separately.
