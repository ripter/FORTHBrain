# 009I.5A.4 — Final targeted contract-safety verification

**Disposition B — specific additional correction or validation required.**
The four contract-safety defects corrected by 009I.5A.3 (B2, C1, C2, C5) are
independently verified sound. All 27 applicable pinned R002.C acceptance
requirements pass on their pinned criteria and the six deferrals (E1–E5, F7)
remain correct. One new, reproducible defect was found during the
persistent-state review that section 5 of the assignment explicitly requested:
**`q35m-sig` does not cover three execution-policy mutations that flip batch
eligibility**, two of which are introduced by the new 009I.5A.3 qualification
and forwarding mechanisms. That defect does not let an incompatible kernel
execute and does not change any incumbent output byte, but it does allow a
cached prefix computed under one execution policy to be reused under the other.

R002.C Step 1 is therefore **not yet cleared for Step 2 production kernel
integration**. The qualified strict-parity R002 BF16/FP16 candidates may
**not** yet proceed to a separate production integration assignment; they may
proceed only after the bounded correction in
[integration-readiness.md](integration-readiness.md) is applied and re-verified.
No unqualified R002 kernel and no numerical-contract change is authorized.

## What was independently reproduced

Three independent probes were written for this assignment; none reuses the
009I.5A.3 fixtures.

- **Probe A** (`probes/probe-a-slices-qualification.fs`, model-free): 46
  assertions, 0 failures. Drives the real production dispatch entry points
  (`pool-gemm-q8_0`, `pool-gemm-f16`, `pool-gemm-bf16`, and the B=1 GEMV path
  through `pool-gemm-q8_0`) with sentinel kernels on all three families.
- **Probe B** (`probes/probe-b-production-path.fs`, Qwen3.5-0.8B): exercises
  `fb-generate-tokens` at effective batch 8, writes seven complete 993,280-byte
  logit vectors, and covers B1, B2 and every C5 boundary.
- **Probe C** (`probes/probe-c-persistent-state.fs`, Qwen3.5-0.8B): ten
  separate processes across five state cases and two replay orders.

The native build was regenerated independently from the committed
`src/arm64/generate*.fs` sources. All eleven Forth-authored libraries reproduce
the archived 009I.5A.3 assembly **and** dylib SHA-256 digests exactly
(`evidence/native-build/native-build-manifest.json`).

## The four corrected requirements

| ID | Original 009I.5A.2 defect | Independent reproduction | Result |
|---|---|---|---|
| B2 | Q8_0 raw and FP16 GEMV fell back but reported `<none>`; a later successful family check cleared the global failure code. | All nine family × missing-token combinations through the public engine; plus two simultaneous-defect cases and two pre-gate cases. | **Sound.** Every case identifies the exact family and field; the first relevant failure is never overwritten. |
| C1 | M=66 with two 33-row slices entered both GEMV workers through B=1. | Odd whole M, odd GEMM worker slices, odd B=1 worker slices, on all three families, plus a worker-count sweep nw=1..4. | **Sound.** Refused before any kernel runs; even controls execute with exact disjoint complete coverage. |
| C2 | Direct GEMV accepted `W+2` when Y was aligned; aligned Q8 starts `(0,32)`/`(32,34)` were refused because `(r0 count)` was stored reversed. | Misaligned base W, misaligned worker start with an aligned base, aligned starts with unequal counts, unaligned Y, on all three families. | **Sound.** The actual worker address is validated; `(0,32)`/`(32,34)` is admitted. |
| C5 | A published FUSED2 GEMV paired with the explicit ALT-ROWLOOP raw/inline GEMMs stayed at B=8 and invoked the rowloop path 186 times. | Mixed publication, raw-only, inline-only, hidden GEMV, republished-as-FUSED2, opaque pooled wrapper, unqualified concrete token, and the model-free qualification boundaries. | **Sound.** Every mixed or unqualified configuration falls back before the incompatible kernel executes. |

Binding diagnostics, worker dispatch restrictions and numerical qualification
are each documented in
[targeted-finding-dispositions.md](targeted-finding-dispositions.md).

## Numerical evidence

All comparisons are complete 993,280-byte logit vectors, not token agreement.

| Comparison | Byte positions differing |
|---|---|
| incumbent prefill vs qualified equivalent replacement prefill | 0 |
| incumbent prefill vs forced-sequential (B=1) prefill | 0 |
| incumbent prefill vs opaque-wrapper fallback prefill | 0 |
| incumbent decode vs qualified equivalent decode | 0 |
| incumbent prefill vs consistently qualified rowloop prefill | 731,384 (248,319 of 248,320 float lanes) |

The rowloop tier genuinely differs from FUSED2, and the profiled rowloop
configuration matches its own sequential replay. Details:
[independent-production-path-validation.json](independent-production-path-validation.json).

## The new finding

`q35m-sig` records the record addresses, tier fields, profile value, pool
kernels and the raw/inline GEMM dispatch tokens, but not the record fields or
tables that decide whether batching is permitted at all. Three mutations flip
eligibility while leaving `q35m-sig-matches?` true:

| Mutation | Reachable via | Observed |
|---|---|---|
| `contract-batch-capable` 1 → 0 | `contract-publish-props` (documented API) | signature matches; pending continuation accepted; **9 prefix tokens reused**; new tokens sequential |
| `contract-qualify-kernel` on an already-published unqualified raw token | `contract-qualify-kernel` (public API, **new in 009I.5A.3**) | signature matches; pending continuation accepted; **9 prefix tokens reused**; new tokens batched |
| Forwarder body retargeted to an unqualified kernel | raw `>body !` (Forth-level, **new mechanism in 009I.5A.3**) | signature matches; pending continuation accepted; **9 prefix tokens reused**; new tokens sequential |

Reproduction: `probes/probe-c-persistent-state.fs` with
`TEST_STATE_CASE=gap-batchcapable`, `gap-qualify`, `gap-forwarder` and
`TEST_STATE_ORDER=incremental`. Raw logs: `evidence/logs/probe-c.log`.

The gate itself is correct in all three cases — the incompatible kernel never
executes. The defect is confined to state reuse. For the incumbent 0.8B
configuration it is numerically benign, because batched and sequential prefill
are byte-identical (verified above). It is **not** benign in general: it is
exactly the assumption Step 2 must not make, because a candidate whose batched
path differs from its sequential path would silently mix the two within one
sequence. The bounded correction is in
[integration-readiness.md](integration-readiness.md).

## Persistent state

The two required cases are verified. An unchanged compatible configuration
retains incremental reuse (`reused=8`, `new=8`, effective batch 8). An
incompatible binding change invalidates the cached state, refuses the pending
continuation, reuses zero prefix tokens, records `state-invalidated`, falls back
to `custom-op` at effective batch 1, and never enters the incompatible kernel.
Fresh replay under the changed configuration is byte-identical to the
incremental replay in all ten runs. The existing D2 and D4 corrections are
preserved. Details:
[persistent-state-verification.json](persistent-state-verification.json).

## Regression, performance and archive integrity

The archived 280/280 result is verified: discovery count 280, execution count
280, zero failures, errors and skips, `TERM=xterm-256color`, arm64 Gforth 1.0.2,
Python 3.14.8, exit status 0, and the current tree independently discovers
exactly 280 tests. All 16 archived logit vectors — including the real committed
27B decode step — are present and their SHA-256 digests match the recorded
values. The bounded timing comparison reproduces exactly from the archived raw
samples: 177.8115 ms baseline versus 180.1485 ms current (+1.314%). The full
broad suite was not rerun and no hardware benchmark campaign was initiated.
Details: [regression-evidence-review.md](regression-evidence-review.md).

Archive integrity is verified by raw bytes: 1,701 historical tracked experiment
files with zero mismatches, an empty production diff since the starting commit,
the R002 worktree unchanged at `0fc0338` across 1,747 files, and both untracked
recovery drafts byte-identical. Details:
[archive-integrity.json](archive-integrity.json).

## Remaining limitations

- The historical intermittent worker mismatch and the wider-module native
  SIGILL risk remain unresolved. They are pre-existing and are **not**
  attributable to the contract architecture; they were not reopened.
- The qualification table is at 27 of 48 entries and the forwarder table at 0
  of 8. Both fail closed when exhausted, but the qualification headroom is a
  Step-2 planning constraint, not a Step-1 defect.
- `contract-gate-diagnostic$` appends into a fixed 64-byte buffer without a
  bounds check. The longest current diagnostic is 56 bytes, so there is no
  overflow today; this is recorded as a latent robustness observation.
- Probe A cannot assert `depth 0=` because Gforth 1.0.2 leaves a data-stack
  residue on some multi-operand boolean expressions. This reproduces with no
  production code loaded, so it is a probe artifact, not a production finding.

## Workspace

- Start: `935991d14fec85c8b77e1c5b832792aeedf224b2` on `main`. Previous
  independent verification: `88b20f33f2fa65d8780525b34970f82ec92d4d1f`.
  R002 research worktree read-only at
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- MiniMax-M4 (`minimax/minimax-m4`) performed this assignment. It is not a
  Claude or Anthropic model and is eligible under `AGENTS.md`. No Claude or
  Anthropic model, subagent, or local advisor was used.
- Investigation ran from approximately 13:58 UTC to 14:55 UTC on 2026-12-07,
  about 57 minutes of active work. This exceeded the 15–25 minute target
  because the three independent probes had to be developed and debugged rather
  than reused.
- No production code was modified. No R002 experimental kernel was integrated.
  Step 2 was not begun. No numerical profile was introduced and the contract
  mechanism was not redesigned.
- Temporary artifacts live under `build/tmp/009i5a4/`. The disposable scratch
  scripts and the uncompressed captures can be removed; the promoted evidence
  in `experiments/009i5a4-final-contract-verification/` is sufficient to
  reproduce every result.
