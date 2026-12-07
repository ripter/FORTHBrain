# R002.C Step 1 integration readiness

**Assessment: B — specific additional correction or validation required.**

Step 1 is **not yet cleared** for Step 2 production kernel integration.

## What is verified and ready

- The four contract-safety defects corrected by 009I.5A.3 — B2 binding
  diagnostics, C1 worker-slice parity, C2 worker-slice alignment, and C5
  numerical qualification — are independently verified sound. Each was
  reproduced with a probe written for this assignment, on all three kernel
  families where applicable, including the boundary conditions the assignment
  asked for.
- The frozen partition-plan lifetime, pool ownership, exception cleanup and
  stale-plan isolation are all verified. The validated partition plan is the
  plan the executing workers consume, and no subsequent dispatch inherits a
  stale plan.
- The separation between trusted concrete kernel qualification and mutable
  active publication behaves as documented. Conflicting qualifications are
  rejected, registration cannot silently convert a known incompatible
  implementation into a compatible one, opaque wrappers cannot gain pooled
  compatibility by declaring a target, structural forwarding words preserve the
  intended execution relationship, and mixed numerical tiers fall back before
  any incompatible kernel executes.
- 27 applicable pinned acceptance requirements pass on their pinned criteria,
  with zero applicable failures. The six deferrals — E1, E2, E3, E4, E5 and
  F7 — are correct and none of them is required to fix anything found here.
- The archived 280/280 broad regression, the native build provenance, the 16
  archived logit vectors and the bounded performance comparison all verify.

## What blocks Step 2

**Finding F-1.** `q35m-sig` does not cover three execution-policy mutations
that flip batch eligibility. Two of the three are introduced by mechanisms that
009I.5A.3 added — `contract-qualify-kernel` and `contract-forwarder:`. In all
three cases the signature still matches, the pending continuation is accepted,
and a cached prefix computed under one execution policy is reused under the
other.

The gate itself is correct in every case: the incompatible kernel never
executes. The defect is confined to state reuse. For the incumbent 0.8B
configuration it is numerically benign, because batched and sequential prefill
are byte-identical. It is **not** benign in general, and Step 2 is precisely the
context in which it matters: the entire candidate risk model is that a
candidate's batched path may differ from its sequential path, and this gap would
let a candidate silently mix the two within one sequence.

Reproduction: `probes/probe-c-persistent-state.fs` with
`TEST_STATE_CASE=gap-batchcapable`, `gap-qualify` and `gap-forwarder`, and
`TEST_STATE_ORDER=incremental`. Raw logs: `evidence/logs/probe-c.log`.

## Recommended bounded correction

Not implemented during this independent review, as instructed.

Extend `q35m-snapshot` and `q35m-sig-matches?` in `src/qwen35-model.fs` so that
the signature captures the execution policy that actually determines which path
runs, not only which tokens are published. The minimal set is:

1. **The eligibility-determining record fields, per family.** Add
   `contract-batch-capable`, `contract-worker-invariant`, `contract-pool-safe`,
   `contract-m-parity`, `contract-min-align-field`, `contract-min-k`,
   `contract-max-b`, `contract-k-blk`, and the extended-layout marker cell, for
   `kernel-contract-q8`, `kernel-contract-f16` and `kernel-contract-bf16`.
   `contract-batch-capable` alone closes the `gap-batchcapable` reproduction.

2. **The resolved tier of each executing token.** Instead of recording only the
   raw and single dispatch token addresses, record
   `contract-kernel-tier` of the `contract-forward-target`-resolved token for
   the GEMV, raw and inline roles of each family. This closes `gap-qualify`
   without exposing the qualification table itself, and it keeps the signature
   stable for a kernel whose qualification never changes.

3. **The resolved target of each registered forwarder that is actually
   published.** Record `contract-forward-target` of each published dispatch
   token alongside the token address. This closes `gap-forwarder`.

Items 1–3 together make any mutation that changes which execution path runs
invalidate persistent state, which is D2's stated intent.

Two further changes are worth considering but are not required to close F-1:

4. **Qualification and forwarder table capacity.** Production uses 27 of 48
   qualification entries and 0 of 8 forwarder entries. Both fail closed by
   throwing, so this is a planning constraint rather than a defect, but four
   R002 candidate configurations across three families and three ABI roles
   would need 36 additional qualification entries and would exceed the table.
   Raising `MAX-CONTRACT-QUALIFICATIONS` before Step 2 avoids a mid-integration
   failure.

5. **Diagnostic buffer bounds.** `contract-gate-diagnostic$` appends into a
   fixed 64-byte buffer with no bounds check. The longest current diagnostic is
   56 bytes, so there is no overflow today. A bounds check would make the
   diagnostic robust to future reason strings.

## Conditions for re-clearing Step 1

1. Apply items 1–3 above.
2. Re-run `probes/probe-c-persistent-state.fs` for all five cases and both
   orders. All three `gap-*` cases must report `q35m-sig-matches?` false, a
   refused pending continuation, and zero prefix reuse, while the `unchanged`
   case still reports `reused=8`.
3. Re-run `probes/probe-a-slices-qualification.fs` and
   `probes/probe-b-production-path.fs` to confirm no regression in the four
   corrected requirements.
4. Re-run the broad regression and confirm 280/280 with zero failures, errors
   and skips.
5. Re-run the archive-integrity check.

## Authorization

- **No unqualified R002 kernel is authorized.** No R002 experimental kernel was
  bound into production during this assignment or by this review.
- **No numerical-contract change is authorized.** No numerical profile was
  introduced and the contract mechanism was not redesigned.
- **The qualified strict-parity R002 BF16/FP16 candidates may not yet proceed
  to a separate production integration assignment.** They may proceed only
  after the correction above is applied and re-verified under the conditions
  listed. Once Step 1 is re-cleared, a separate production integration
  assignment remains the correct vehicle, and E1–E5 and F7 remain its scope.
- **Step 2 was not begun.**

## Remaining limitations

- The historical intermittent worker mismatch and the wider-module native
  SIGILL risk remain unresolved. They are pre-existing, are not attributable to
  the contract architecture, and were not reopened during this assignment.
- `pool-plan-contract-slice` validates that each worker range lies inside
  `[0,M)` but does not verify that the ranges together partition `[0,M)`
  exactly. Coverage is a partitioner-correctness property rather than a contract
  precondition and is outside the pinned C1/C2 scope.
- Probe A cannot assert `depth 0=` because Gforth 1.0.2 leaves a data-stack
  residue on some multi-operand boolean expressions; this reproduces with no
  production code loaded, so it is a probe artifact rather than a production
  finding.
