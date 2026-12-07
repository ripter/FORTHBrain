# Targeted finding dispositions — B2, C1, C2, C5 and the new state finding

Every row below was independently reproduced during 009I.5A.4 with probes
written for this assignment. No 009I.5A.3 fixture was reused.

## B2 — binding diagnostics

**Original defect (009I.5A.2, commit `88b20f3`).** The public engine selected
`B=1/custom-op` for a missing Q8_0 raw, FP16 GEMV or BF16 inline token, but the
diagnostic emitted `<none>` for Q8_0 and FP16. `q35m-ops-batch-compatible?`
evaluated all three families through an `and` chain, and each later successful
`contract-pair-eligible?` call began with `contract-gate-clear`, so a
successful later family erased the earlier failure code.

**Correction inspected.** `q35m-ops-batch-compatible?` now calls
`contract-gate-clear` once, then short-circuits: each pre-gate check records its
own family and reason through `pair-fail` and exits, and each family pair check
exits on failure before the next family is evaluated.

**Independent reproduction** (`probe-b-production-path.fs`, real 0.8B through
`fb-generate-tokens`):

| Case | Observed diagnostic |
|---|---|
| q8 gemv-xt unset | `q8: gemv token unset` |
| q8 gemm-raw-xt unset | `q8: gemm-raw token unset` |
| q8 gemm-single-xt unset | `q8: gemm-single token unset` |
| f16 gemv-xt unset | `f16: gemv token unset` |
| f16 gemm-raw-xt unset | `f16: gemm-raw token unset` |
| f16 gemm-single-xt unset | `f16: gemm-single token unset` |
| bf16 gemv-xt unset | `bf16: gemv token unset` |
| bf16 gemm-raw-xt unset | `bf16: gemm-raw token unset` |
| bf16 gemm-single-xt unset | `bf16: gemm-single token unset` |

Each case also asserted `contract-gate-fail-rec` equals the family record,
`contract-gate-fail-code` equals the field's code, effective batch 1 and
fallback `custom-op`, and that restoring the field restores eligibility and
clears the diagnostic.

**Boundary conditions added by this assignment.**

- Two simultaneous defects (q8 raw unset **and** f16 GEMV unset): the reported
  failure is `q8: gemm-raw token unset`, i.e. the **first** relevant failure.
- Restoring only f16 leaves the q8 defect reported unchanged; a later
  successful family check cannot overwrite or obscure it.
- Pre-gate mutations report their own reason: a mutated `op-quant-q8_0-batch`
  gives `q8: op-quant-q8_0-batch is not the portable default`; a mutated
  `op-matvec-f32` gives `rec: op-matvec-f32 is not the portable default`.

**Disposition: sound.** The corrected mechanism addresses the underlying
defect and the first relevant failure is preserved.

## C1 — worker dispatch restrictions, parity

**Original defect.** At M=66 with two uniform 33-row slices, the B=1 GEMV path
executed both odd slices; `?gemm-slices-ok` was consulted only on the GEMM
path. It also left one zero per slice on the data stack when parity was
restricted and alignment was zero.

**Correction inspected.** `?gemm-slices-ok` is deleted. `pool-prepare-contract-slices`
validates **every** worker range for **both** GEMV and GEMM through
`pool-plan-contract-slice`, under the pool lock, before any worker-visible job
field is published. `pool-gemm-dispatch` and `pool-contract-gemv` both call it.

**Independent reproduction** (`probe-a-slices-qualification.fs`, real
production entry points, all three families):

- Odd whole M (67) refused on the GEMM worker path **and** the B=1 GEMV worker
  path, with zero kernel invocations and zero recorded slices.
- Even whole M with odd worker slices (M=66, two 33-row slices) refused on both
  paths with zero kernel invocations. This is the exact 009I.5A.2 case.
- Even slices (M=68, two 34-row slices) execute with exact, disjoint, complete
  row coverage reconstructed from the output buffer, and `ldy` equal to the
  whole M.
- Worker-count sweep nw = 1, 2, 3, 4 with even-slice shapes: all admitted, all
  with exact coverage, and the observed worker count equals `pool-nw`.
- The inline (M ≤ 64) path is still gated on the whole M: M=64 uses the inline
  token only, M=63 is refused with no kernel invocation, M=8 is admitted.
- No stack residue: `run` asserts the data-stack depth is unchanged across every
  dispatch, including refusals.

**Disposition: sound.**

## C2 — worker dispatch restrictions, alignment

**Original defect.** Direct GEMV accepted `W+2` when Y was aligned, because
`2 pick 1 pick 5 pick` passed the record address as K and Y as W. Separately,
aligned Q8 starts `(0,32)` with counts `(32,34)` were refused because the
validator stored `(r0 count)` in reverse.

**Correction inspected.** `pool-contract-gemv` takes named locals and calls
`rec M K W contract-check-gemv` with the real weight base, K and M.
`pool-plan-contract-slice` validates the address actually passed to each
nonempty worker, `W + r0 * rb`, with a separate count and a zero-alignment fast
path.

**Independent reproduction** (all three families):

- Misaligned **base** W (`W+2`) is refused with zero kernel invocations; an
  unaligned Y with an aligned W is admitted. This isolates the argument
  identity defect.
- A misaligned **worker start** is refused even when the base W is aligned:
  Q8_0 at K=32 gives `rb=34`, and with `min-align=16` the second uniform slice
  starts at `W + 33*34 = W + 1122`, which is `2 mod 16`.
- Aligned starts with **unequal** counts — the historical `(0,32)`/`(32,34)`
  shape under `partition-align4` — are admitted, with exact coverage, every
  worker address meeting `min-align`, and `ldy` equal to the whole M. The same
  shape also survives a parity restriction.
- The recorded worker addresses are exactly `base + r0*rb`, confirmed by
  reconstructing the partition from the output-buffer markers.
- Y alignment is independent of the W contract.

**Disposition: sound.**

## Frozen partition-plan lifetime, pool ownership and exception cleanup

These are the boundary conditions the assignment asked for specifically; all
were reproduced on the Q8_0 family and the GEMV/GEMM split on FP16 and BF16.

| Check | Result |
|---|---|
| A stateful partitioner that returns valid ranges for the first `nw` calls and poisoned ranges afterwards | Consulted exactly `nw` times; workers used the validated plan, not the live partitioner. Coverage exact. |
| An unrestricted dispatch immediately after a restricted one | Used the live partitioner, confirmed by a row marker that differs from the frozen plan's marker. No stale plan inherited. |
| A worker kernel that throws | Pool released, `pool-row-plan-active` cleared, stack balanced, and the pool reusable for the next dispatch with exact coverage. |
| A refusal during plan preparation | Pool released, plan not left active, zero slices reached a kernel, next dispatch unaffected. |
| `pool-set-partitioner` while the pool is held | Refused; the partitioner cannot change during parallel execution. |
| An empty-slice partitioner | Admitted; only the nonempty slice ran, coverage exact, no shape violation. |

`run` asserts `pool-busy = 0` and `pool-row-plan-active = 0` after **every**
dispatch, so pool ownership and plan lifetime are checked on every case rather
than only at the end.

**Disposition: sound.** The validated partition plan is the plan the executing
workers consume, and no subsequent dispatch inherits a stale plan.

## C5 — numerical qualification

**Original defect.** A published FUSED2 GEMV paired with the explicit
ALT-ROWLOOP raw and inline GEMMs remained batch-eligible at B=8; the real
rowloop raw GEMM ran 186 times and changed the complete logits. Republishing the
rowloop GEMV in the pool slot under a FUSED2 label also passed, because the gate
only checked that the raw/single tokens were nonzero and that the live GEMV
matched the recorded concrete GEMV.

**Correction inspected.** `contract-qualify-kernel` builds a table keyed by
(record, ABI role, exact execution token) → tier, separate from the mutable
active record. `contract-pair-eligible?` resolves each of the concrete GEMV,
raw GEMM and inline GEMM through `contract-forward-target` and requires its
independently established tier to equal the record's declared tier.
`contract-forwarder:` defines a structural forwarder whose body holds the
already-resolved target and which genuinely executes it.

**Independent reproduction, model-free** (`probe-a-slices-qualification.fs`):

| Check | Result |
|---|---|
| A consistently qualified FUSED2 record | Eligible. |
| Conflicting qualification of an already-qualified token | Throws; the original tier is preserved and the record stays eligible. |
| Relabelling a known rowloop GEMV as FUSED2 (q8, f16, bf16) | Throws in all three cases; the rowloop kernel keeps `TIER-ALT-ROWLOOP`. |
| Registration guards | Null token, `TIER-NONE`, `TIER-EXPERIMENTAL`, out-of-range ABI role and null record all throw. |
| An unqualified concrete GEMM token | Refused; restoring the qualified token restores eligibility. |
| A mixed-tier pair | Refused; restoring the tier-matched pair restores eligibility. |
| A registered structural forwarder | Resolves to its declared target, is eligible, and actually executes the target (verified by a hit counter). |
| An opaque wrapper that merely calls a qualified kernel | Refused; `contract-forward-target` returns the wrapper itself, so it has no qualification. |
| A forwarder body mutated to an unqualified kernel | Refused. Retargeting cannot launder a tier; restoring the target restores eligibility. |
| A consistently qualified rowloop trio | Refused without an explicit profile, admitted with it, refused again when the profile is cleared. A FUSED2 GEMV paired with rowloop GEMMs is refused even while the rowloop profile is active, and so is the reverse pairing. |

**Independent reproduction, production path** (`probe-b-production-path.fs`,
real 0.8B). Every row below is a full-logit comparison, not token agreement.

| Case | Effective batch | Fallback | Incompatible kernel calls | Diagnostic |
|---|---|---|---|---|
| Mixed publication (rowloop raw+inline, FUSED2 GEMV) | 1 | custom-op | 0 | `q8: raw GEMM tier does not match the record` |
| Raw-only mixed | 1 | custom-op | 0 | `q8: raw GEMM tier does not match the record` |
| Inline-only mixed | 1 | custom-op | 0 | `q8: inline GEMM tier does not match the record` |
| Opaque wrapper declared as the pool wrapper | 1 | custom-op | 0 | `q8: live bindings do not match the record` |
| Hidden GEMV substitution | 1 | custom-op | 0 | `q8: live bindings do not match the record` |
| Rowloop republished as FUSED2 | 1 | custom-op | 0 | `q8: actual GEMV tier does not match the declared tier` |
| Rowloop tier without an explicit profile | 1 | custom-op | 0 | `q8: tier is not batch-eligible` |
| Opaque pooled wrapper with the live op bound to it | 1 | custom-op | 0 | `q8: live bindings do not match the record` |
| Unqualified raw token | 1 | custom-op | 0 | `q8: raw GEMM tier does not match the record` |
| Registered equivalent replacement | **8** | none | 744 replacement raw calls | `<none>`; **0 logit bytes differ** |
| Consistently qualified rowloop with its profile | **8** | none | 744 rowloop raw calls | `<none>`; matches its own sequential replay, differs from FUSED2 |

**Disposition: sound.** Qualification associates a concrete execution token
with the correct family, ABI role and numerical tier; conflicting
qualifications are rejected; registration cannot silently convert a known
incompatible implementation into a compatible one; opaque wrappers cannot gain
pooled compatibility by declaring a target; structural forwarding words preserve
the intended execution relationship; and mixed numerical tiers fall back before
any incompatible kernel executes.

## New finding F-1 — state signature does not cover eligibility-determining mutations

**Discovered during the section 5 review.** `q35m-sig` captures cells 0–49:
map and generation identity, every op-level token, the pool GEMV and GEMM
kernels, partition identity and worker-count compatibility, the three record
addresses, the three tier fields, the profile **value**, and the raw/single GEMM
dispatch tokens per family. It does **not** capture:

- the record precondition and capability fields that decide whether batching is
  permitted (`batch-capable?`, `worker-invariant?`, `pool-safe?`, `m-parity`,
  `min-align`, `min-k`, `max-b`, `k-blk`, and the extended-layout marker);
- the qualification table contents;
- the body cells of registered structural forwarders.

**Reproduction** (`probe-c-persistent-state.fs`, real 0.8B, one process per
case, `TEST_STATE_ORDER=incremental`):

| Case | Mutation | `q35m-sig-matches?` | Pending continuation | Prefix reused | New tokens |
|---|---|---|---|---|---|
| `gap-batchcapable` | `contract-batch-capable` 1 → 0 | **true** | **accepted** | **9 of 16** | sequential (B=1) |
| `gap-qualify` | `contract-qualify-kernel` on an already-published unqualified raw token | **true** | **accepted** | **9 of 16** | batched (B=7) |
| `gap-forwarder` | forwarder body retargeted to an unqualified kernel | **true** | **accepted** | **9 of 16** | sequential (B=1) |

In all three cases the gate is **correct**: the incompatible kernel never
executes, and the fallback reason is `custom-op`. The defect is confined to
state reuse across an eligibility flip.

**Attribution.** `gap-qualify` and `gap-forwarder` are attributable to
mechanisms introduced by 009I.5A.3 — `contract-qualify-kernel` and
`contract-forwarder:` did not exist at `88b20f3`. `gap-batchcapable` is a
pre-existing record-field gap that predates 009I.5A.3.

**Impact.** For the incumbent 0.8B configuration the finding is numerically
benign: batched and sequential prefill are byte-identical (0 of 993,280 bytes
differ), and all ten state vectors in this assignment are byte-identical
(`f219bfb4…`). It is **not** benign in general. The whole point of D2 is that a
cached prefix must not be reused under different execution semantics, and the
entire Step 2 risk model is that a candidate's batched path may differ from its
sequential path. Under this gap a candidate could silently mix the two within
one sequence.

**Scope note.** The pinned D2 requirement is written about a tier change
(`TIER-FUSED2` → `TIER-ALT-BINARY64`), and that case passes. The finding is
against D2's stated intent and against the explicit section 5 review question,
not against D2's literal pass criterion.

**Disposition: defect — bounded correction required, not implemented here.**
The recommended correction is in
[integration-readiness.md](integration-readiness.md).

## Observations that are not defects

- **Qualification table capacity.** Production uses 27 of 48 entries; the
  forwarder table uses 0 of 8. Both fail closed by throwing when exhausted. Four
  R002 candidate configurations across three families and three ABI roles would
  need 36 additional entries, exceeding the table. This is a Step-2 planning
  constraint, not a Step-1 contract defect.
- **Diagnostic buffer bounds.** `contract-gate-diagnostic$` appends into a fixed
  64-byte buffer with no bounds check. The longest current diagnostic is 56
  bytes, so there is no overflow today.
- **Slice partition completeness.** `pool-plan-contract-slice` validates that
  each range lies inside `[0,M)`, but does not verify that the ranges together
  partition `[0,M)` exactly. Coverage is a partitioner-correctness property, not
  a contract precondition, and is outside the pinned C1/C2 scope.
- **Historical limitations.** The intermittent worker mismatch and the
  wider-module native SIGILL risk remain unresolved. They are pre-existing and
  are not attributable to the contract architecture; they were not reopened.
