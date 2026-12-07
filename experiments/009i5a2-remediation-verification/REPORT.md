# 009I.5A.2 — Remediation verification and regression diagnosis

**Disposition C — do not authorize R002.C Step 2.** The regression source
was a missing `ALLOT` in the contract diagnostic buffer introduced by
009I.5A.1. After the one-word correction, all 277 discovered tests passed
with zero failures, errors, or skips. The corrected state signature prevents
stale raw-GEMM reuse. Four acceptance requirements still fail: B2 diagnostics,
C1 parity, C2 alignment, and C5 mixed numerical tier rejection.

## A. Contract architecture correctness

- Current Q8_0 raw-token mutation invalidates the signature, blocks a
  pending continuation, and replays zero reused prefix tokens at effective
  batch 8 under the changed binding. All 993,280 logit bytes match an
  independent fresh replay. The pristine review checkout still reused eight
  stale tokens and differed in 888,804 bytes. An unchanged eight-token
  continuation retained reuse, and restoring the incumbent retained complete
  prefix reuse. Inline GEMM, numerical tier, and profile-value mutations
  were also tested.
- The real gate retained B=8 with a registered equivalent forwarding pair
  and invoked its GEMM 93 times with byte-identical logits. A raw/inline
  rowloop pair installed under an incumbent FUSED2 GEMV also retained B=8;
  live GEMV matching and the raw/inline state signature do not qualify the
  kernel tier. Shape canaries exposed incorrect actual GEMV arguments and
  two specific defects in worker-slice validation.
- C3, C4 and D4 passed their targeted controls. A1–A4 incumbent evidence
  includes public production entry points on the local 0.8B and 27B models
  and all three GEMM dispatch families. Both native runs used effective
  batch 8; 0.8B prefill and seven-step decode matched the archived bytes,
  and 27B prefill and a real forced decode step matched the prior independent
  digests. The 0.8B serial portable reference reproduced its own historical
  bytes and the prior numerical delta to native. The 27B serial control was
  bounded and produced no complete vector. See
  [incumbent parity](evidence/incumbent-parity.json),
  [acceptance dispositions](acceptance-test-verification.md) and
  [state replay](stale-state-reproduction.json).

## B. Regression environment and production readiness

The archived 276/276 passing source and pristine review commit are the same
outside experiments. The pristine source loaded with a clean stack even with
fresh Gforth libcc artifacts and independently generated native libraries.
The starting remediation produced `64` immediately after `64 CHARS`, without
loading a native library. The `ALLOT` correction made three unchanged
previously failing tests pass, and the new standalone load-stack regression
passed on both Gforth engines. See the [stack diagnosis](stack-balance-diagnosis.md),
[environment comparison](environment-comparison.json) and
[broad regression results](regression-results.json).

The one full discovery after stabilization ran for 1,734.462 seconds
(28m 54s) on the M3 Max with arm64 Gforth 1.0.2, Python 3.14.8,
`TERM=xterm-256color`, private checkout-local native and libcc outputs, and
the local models and pinned references. F6 passes for this incumbent. The
two earlier failed full runs remain in the remediation archive.

The corrected pool fixture now allocates all 8,840 Q8_0 weight bytes. The
retry, minimal worker exception, partition and model reuse controls passed.
The historical intermittent mismatch and wider-module SIGILL risk are still
open; see [worker stability](worker-stability-assessment.md).

## Workspace

- Canonical start: `5649f7424eb9e31dcf14cf6427969964968159b4`.
  Independent historical checkout: `af1c6c70165a80312356f5cbc7fa217f1ee10c10`.
  Investigation began at 02:00 UTC; broad validation ended at 02:36 UTC on
  2026-12-07.
- OpenAI GPT-6.2 Sol (`openai/gpt-6.2-sol`) is eligible under `AGENTS.md`.
  No Claude/Anthropic model, subagent, or local advisor was used.
- Checked all 1,465 historical experiment files and all 1,747 tracked
  R002 files by raw bytes. Both standalone recovery drafts are unchanged
  and untracked. R002 remains at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
  The exact digests and Git status checks are in
  [archive-integrity.json](archive-integrity.json).
- The detached `009i5a2-baseline` worktree was retired after preserving its
  evidence. The canonical checkout and R002 remain active. Disposable
  snapshots, generated libraries and caches were removed. The raw vectors
  remain in `build/tmp/009i5a2/captures/` for optional byte audit. Derived
  model fixtures remain in `build/tmp/009i5a2/retained-test-fixtures/`.
  Neither directory is needed for the evidence or for Step 1 follow-up.
- The production change and durable test are summarized in
  [correction-summary.md](correction-summary.md). The bounded next
  verification is in [integration readiness](r002-integration-readiness.md).
