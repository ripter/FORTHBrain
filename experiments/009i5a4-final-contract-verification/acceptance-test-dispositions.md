# Pinned R002.C acceptance — final dispositions, all 33 IDs

Specification: R002 `0fc033800f7dcf74cbbf6a8e943dd3211779e384`,
`experiments/r002c-hardware-research-corrections/production-integration-acceptance-tests.md`.
E1–E5 and F7 belong to Steps 2–5.

**Result: 27 applicable requirements satisfied, 0 applicable failures,
6 deferred.**

The `Evidence` column distinguishes requirements independently reproduced
during 009I.5A.4 (`REPRODUCED`) from requirements accepted on existing
archived evidence (`ARCHIVED`). "REPRODUCED" means this assignment ran its own
probe against the current HEAD and observed the pass criterion directly.

| ID | Disposition | Evidence | Basis |
|---|---|---|---|
| A1 | Pass | REPRODUCED | Probe B: incumbent 0.8B through `fb-generate-tokens` at effective batch 8, fallback `none`, `q35m-ops-batch-compatible?` true, 8 workers. ARCHIVED for 27B at 10 workers (10/10 worker counts, batch 8, no fallback). |
| A2 | Pass | REPRODUCED (0.8B) / ARCHIVED (27B) | Probe B: incumbent prefill and a real decode step are reproducible and byte-identical to the qualified equivalent. ARCHIVED: all 16 vectors verified present with matching SHA-256, including the real committed 27B forced decode step `c37fc55d…`. |
| A3 | Pass | REPRODUCED | Probe A: on all three families the raw GEMM token executes for M > 64 (M=66, 68) and only the raw token runs; the live pool sentinel is the kernel actually dispatched. |
| A4 | Pass | REPRODUCED | Probe A: M=64 and M=8 take the inline token only (`inline-seen = 1`, `raw-seen = 0`); M=66 and M=68 take the raw token only. The tokens are never conflated. |
| B1 | Pass | REPRODUCED | Probe B: a custom `op-matvec-q8_0` with no published record yields effective batch 1, fallback `custom-op`, 744 actual calls, and output byte-identical to the forced-sequential reference. |
| B2 | Pass | REPRODUCED | Probe B: all nine family × missing-token cases identify the exact family and field; two simultaneous-defect cases preserve the first relevant failure; two pre-gate cases report their own reason. |
| B3 | Pass | REPRODUCED | Probe A: `TIER-EXPERIMENTAL` records are refused; qualification of a `TIER-EXPERIMENTAL` tier throws; `contract-profile!` refuses to select an experimental profile. |
| B4 | Pass | REPRODUCED | Probe A: a record whose diagnostic name is `gemv-bf16-f32-forth-fused2` but whose tier is `TIER-ALT-ROWLOOP` is refused with no profile; the name is never consulted. |
| B5 | Pass | REPRODUCED | Probe A: a consistently qualified rowloop trio is refused without a profile, admitted with the explicit `TIER-ALT-ROWLOOP` profile, and refused again when the profile is cleared. Probe B: the profiled rowloop configuration runs at batch 8 and matches its own sequential replay. |
| C1 | Pass | REPRODUCED | Probe A: odd whole M, odd GEMM worker slices and odd B=1 worker slices refused before execution on all three families; even controls pass with exact coverage and no stack delta; worker-count sweep nw=1..4. |
| C2 | Pass | REPRODUCED | Probe A: actual W versus Y, misaligned base, misaligned worker start with an aligned base, aligned starts with unequal counts, unaligned Y, and recorded worker addresses equal to `base + r0*rb`, on all three families. |
| C3 | Pass | REPRODUCED | Probe A: Q8_0 with `min-k=256` and `k-blk=8` refuses K=224 and K=288 with zero kernel invocations on both GEMM and B=1 GEMV, and admits K=256 on both. |
| C4 | Pass | REPRODUCED | Probe A: with `max-b=1`, B=2 is refused at the pooled GEMM with zero kernel invocations and B=1 is admitted with exact coverage. |
| C5 | Pass | REPRODUCED | Probe A (model-free qualification boundaries) and Probe B (production): mixed publication, raw-only, inline-only, hidden GEMV, republished-as-FUSED2, opaque pooled wrapper and unqualified concrete token all refuse before the incompatible kernel executes; registered equivalent replacement keeps batch 8 with 0 differing logit bytes. |
| D1 | Pass | ARCHIVED | Hook-active runs recorded effective batch 1 and fallback `hook-active` with byte-identical prefill and decode vectors before and after. |
| D2 | Pass on the pinned criterion; see F-1 | REPRODUCED | Probe C: an incompatible binding change invalidates the cached state, refuses the pending continuation, reuses zero prefix tokens, records `state-invalidated`, and never enters the incompatible kernel; a fresh process under the changed binding is byte-identical. Unchanged compatible configurations retain 8-token reuse. **Three eligibility-determining mutations are not covered by `q35m-sig`; see finding F-1.** |
| D3 | Pass | REPRODUCED | Probe A: a record with `pool-safe? = false` is refused at the dispatch boundary on both the pooled GEMM and the B=1 GEMV, with zero kernel invocations. |
| D4 | Pass | REPRODUCED | Probe A: a record with `worker-invariant? = false` is refused at the dispatch boundary on both the pooled GEMM and the B=1 GEMV, with zero kernel invocations. |
| D5 | Pass | ARCHIVED | Portable-only execution at one worker retains effective batch 8 with no fallback; portable batch 8 and serial batch 1 are byte-identical across the complete prefill and decode outputs (0 of 993,280 bytes differ). |
| D6 | Pass | ARCHIVED | Independent portable and Apple package load, code identities preserved, native single/pooled selection and portable restoration eligible; model-free assertions plus public engine control. |
| E1 | Deferred | — | Requires production BF16/FP16 `f2_pw_ldnp` drop-in validation. |
| E2 | Deferred | — | Requires every shipped candidate's real effective-batch evidence. |
| E3 | Deferred | — | Requires Q8_0 candidate decode attribution. |
| E4 | Deferred | — | Requires per-binding isolation of shipped combinations. |
| E5 | Deferred | — | Requires per-layer, multi-prompt full numerical evidence for candidates. |
| F1 | Pass | ARCHIVED | Pinned canary normal PASS/0 and both fault injections FAIL/1 in an isolated snapshot. |
| F2 | Pass | ARCHIVED | Pinned runner accepted 4/4 actual statuses and refused both injected status/exit discrepancies. |
| F3 | Pass | ARCHIVED | 9/9 isolated pinned comparisons emitted both actual binding names. |
| F4 | Pass | ARCHIVED | 9/9 emitted effective workers and batch, pool-active and pool worker count independently. |
| F5 | Pass | ARCHIVED | 9/9 verified initialized buffers, `blocks_bad=0`, before timing. |
| F6 | Pass | VERIFIED | Archived discovery count 280, execution count 280, 280 passes, zero failures, errors and skips, exit status 0, `TERM=xterm-256color`, arm64 Gforth 1.0.2, Python 3.14.8. The current tree independently discovers exactly 280 tests. Native build provenance reproduced byte-for-byte. |
| F7 | Deferred | — | Requires regression coverage per shipped candidate configuration. |
| F8 | Pass | VERIFIED | 1,701 historical tracked experiment files with zero mismatches; empty production diff since the starting commit; R002 worktree unchanged at `0fc0338` across 1,747 files; both recovery drafts byte-identical and still untracked. |

## Requirements independently reproduced during this assignment

A1 (0.8B), A2 (0.8B), A3, A4, B1, B2, B3, B4, B5, C1, C2, C3, C4, C5, D2
(pinned criterion), D3, D4 — 17 requirements.

## Requirements accepted on existing archived evidence

A1 (27B), A2 (27B), D1, D5, D6, F1, F2, F3, F4, F5 — 10 requirement
observations.

## Requirements verified by re-checking archived evidence

F6, F8 — 2 requirements.

## Deferred

E1, E2, E3, E4, E5, F7 — 6 requirements. None of them is required to fix the
four defects corrected by 009I.5A.3, and none is required to fix finding F-1.
No future R002 candidate is required to satisfy Step 1.

## Overall

27 applicable requirements satisfied, 0 applicable failures, 6 deferred. The
pinned specification is met. Finding F-1 is a defect against D2's stated intent
and against the section 5 review question, not against any pinned pass
criterion; it is recorded in
[targeted-finding-dispositions.md](targeted-finding-dispositions.md) and is the
reason the overall assessment is B rather than A.
