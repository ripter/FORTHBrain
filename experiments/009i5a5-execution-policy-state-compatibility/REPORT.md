# 009I.5A.5 — Numerical configuration and cached-state consistency

F-1 is corrected in Qwen's existing state signature. A change to an active
contract's capability, qualification, or forwarding target now makes the
cached prefix incompatible. The normal incremental entry point replays the
prompt under the final policy; the already-sampled pending token from the
old logits is refused. Unchanged active settings keep incremental reuse.

## Numerical results

- **0.8B:** All six final-policy comparisons used independently launched
  incremental and fresh runs and matched all 993,280 logit bytes per
  comparison. The three F-1 reproductions changed from accepting the
  pending continuation and reusing nine tokens to refusing it and replaying
  all 16 tokens. A newly qualified equivalent implementation replayed at
  batch eight. The unchanged policy still reused nine tokens after
  explicitly continuing from the eight-token seed.
- **Numerically distinct control:** The old forwarded FUSED2→rowloop GEMV
  transition mixed the cached FUSED2 prefix with rowloop execution and
  changed 704,965 bytes versus the correct fresh rowloop result. The fixed
  run matched the fresh result exactly. A separate public continuation
  probe recomputed the prompt, emitted a fixed non-EOG token and committed it
  through `fb-continue` under the new policy: both orders committed 17
  tokens and produced byte-identical decode logits.
- **Bounded 27B:** On Qwen3.8-27B-UD-Q8_K_XL, clearing Q8_0 batch capability
  invalidated the eight-token prefix and refused its pending token. Full
  16-token sequential replay and independent fresh execution matched every
  byte.

[Finding disposition](finding-f1-disposition.md) ·
[Before/after observations](before-after-reproductions.json) ·
[State and continuation](persistent-state-validation.json)

## Regression and incumbent parity

Nine focused acceptance tests passed. The independent review's original
worker-slice/qualification probe and production-path probe passed, including
binding diagnostic precedence, frozen plans, cleanup, and selection of
registered kernels. All seven original production-path capture vectors
matched the 009I.5A.4 archive byte-for-byte.

One broad discovery run found, executed and passed **282 of 282** tests in
1,773.499 seconds, with zero failures, errors or skips. This is the previous
280-test baseline plus two durable numerical policy regressions. The
[configured environment and complete output](regression-results.json) are
archived alongside both preflight attempts that exited nonzero.

All ten incumbent prefill/decode vectors were byte-identical between the
starting and corrected snapshots: native, activation-intervened,
portable-batched, and portable-sequential 0.8B plus bounded native 27B.
Native 27B used a 32-token prompt and one committed decode step. The
intervention kept its `hook-active` fallback; the other runs kept their prior
effective batch and fallback. Five vectors also matched the available 009I.5A.3
archive captures. See [numerical-parity-results.json](numerical-parity-results.json)
and the [raw logit manifest](evidence/logit-manifest.json).

The separate 0.8B timing sanity check used native batch eight and eight
workers in before/after/after/before order. For the same prompt and seven
committed decode steps, warm median total time was **176.128 ms before**
and **176.958 ms after** (+0.47%). This measures the whole inference path,
including state checks. The raw startup and warm samples are
[archived](evidence/timing.json).

[Focused results](focused-regression-results.json) ·
[Broad discovery](regression-results.json) ·
[Integration readiness](integration-readiness.md)

## Implementation and archival scope

- Starting canonical commit: `e9aaaf82c0d0412b2c89298d2a08f58a0c374930`.
- Model: OpenAI GPT-6.2 Sol (`openai/gpt-6.2-sol`); no delegated model work.
- Host: Apple ARM64 with Gforth 1.0.2. The assembly and dylibs regenerated
  separately for the two snapshots matched by raw bytes. Each used its own
  runtime caches and reference inputs were staged only for the candidate.
- Historical archive verification covered 1,731 files. The 1,747 tracked
  files of read-only R002 matched its pinned commit
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`. Both recovery drafts remained
  byte-identical and untracked. See [archive integrity](archive-integrity.json).
- The historical intermittent worker mismatch and wider-module native
  SIGILL limitation remain separate. R002.C Step 2 remains a separate
  assignment.
- The canonical checkout stays active and the read-only R002 worktree is
  retained in place. Reproduction-critical captures are in this archive;
  no assignment scratch is needed after completion.

[Execution policy and supported interfaces](execution-policy-identity.md) ·
[Reproduction instructions](probes/README.md)
