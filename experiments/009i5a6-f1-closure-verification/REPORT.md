# 009I.5A.6 — Final F-1 closure verification

**Assessment A — F-1 closed; Step 1 verified and ready for qualified Step 2
integration.**

The three numerical configuration changes documented in F-1 no longer reproduce
on the current canonical HEAD. Incompatible cached neural state is invalidated,
incompatible pending continuation is refused, no incompatible prefix is reused,
and the recomputed outputs match independent fresh execution byte-for-byte under
the same numerical configuration. Unchanged configurations retain incremental
reuse and qualified equivalent replacements retain batching. The archived
009I.5A.5 evidence — six 0.8B replay cases, one bounded 27B replay case, ten
byte-identical incumbent captures, 282/282 broad regression, the bounded
performance comparison and historical archive integrity — is independently
verified from raw bytes.

No production code was modified by this assignment. The previously verified
B2, C1, C2 and C5 requirements were not reopened, the broad suite was not
rerun, and R002.C Step 2 was not begun.

## Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `72f8e527acdeeacea206bd468df096c7c14a8c7f` | `72f8e527acdeeacea206bd468df096c7c14a8c7f` |
| Previous independent review | `e9aaaf82c0d0412b2c89298d2a08f58a0c374930` | present |
| R002 research worktree | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean |
| Working tree | only the two untracked recovery drafts | only the two untracked recovery drafts |

The production diff between the previous review commit and HEAD touches exactly
five paths: `src/qwen35-model.fs`, `docs/backends.md`,
`tests/contract-signature-009i5a5.fs`, `tests/contract-state-009i5a5.fs` and
`tests/test_009i5a_acceptance.py`. No other production source changed.

The correction is confined to Qwen's existing state signature in
`src/qwen35-model.fs`. `q35m-sig-matches?` now compares a single writer's output
for the saved and live signatures. The writer records four scalar cells
(mapping identity, load generation, worker-partition compatibility, profile
value), 34 operation-token/resolved-target pairs, and 25 cells per kernel
family — the declared tier, alignment, batch-capable, worker-invariant,
M-parity, min-K, max-B, pool-safe, extended-layout and K-granularity fields, the
published op bindings and pool descriptor, and for each of the three ABI roles
(`CONTRACT-GEMV`, `CONTRACT-RAW`, `CONTRACT-INLINE`) the published token, its
resolved forwarding target and that target's resolved qualification. The
allocation `4 + 34*2 + 3*25 = 147` cells matches the writer exactly; the
model-free signature test asserts this directly.

## How the three F-1 cases were reproduced

Two independent runs were used, both against the current HEAD.

**1. The archived 009I.5A.4 probe C, unmodified.** This is the original
independent reproduction tool. Its three F-1 cases carry positive assertions
for the pre-correction behaviour, so a failure is the expected evidence that the
defect is gone. On HEAD:

| Case (incremental order) | Exit | First failed assertion |
|---|---|---|
| `unchanged` (control) | 0 | — completed |
| `incompatible` (control) | 0 | — completed |
| `gap-batchcapable` | 1 | `GAP batch-capable: signature still matches` |
| `gap-qualify` | 1 | `GAP qualify: signature still matches` |
| `gap-forwarder` | 1 | `GAP forwarder: signature still matches` |

All five fresh-order runs complete. The archived probe fails at the first F-1
assertion in every one of the three cases and at nothing else; both controls
still pass. Logs: `evidence/logs/archived-probe-c-*.log`.

**2. An assignment-local adaptation with corrected expectations**
(`probes/probe-c-corrected.fs`). It reuses the archived probe's prompt, sentinel
kernels and production entry points, inverts the F-1 expectations, registers a
dormant qualification in the `unchanged` final policy so that "unchanged
retains reuse" is tested against a real non-active configuration write, and adds
the `forwarded-gemv` case using the fixture published by 009I.5A.5. Twelve runs
(six cases × two orders) all complete. The adaptation is documented in
`probes/README.md`; no archived file was modified.

## Disposition of the three F-1 reproduction cases

| F-1 mutation | Signature | Cache | Pending continuation | Reused | New | Replay reason | Batch | Logits vs fresh |
|---|---|---|---|---:|---:|---|---:|---:|
| `contract-batch-capable` 1 → 0 | mismatch | invalid | refused (`-2081`) | 0 | 16 | `state-invalidated` | 1 | 0 differing bytes |
| `contract-qualify-kernel` on the already-published unqualified raw token | mismatch | invalid | refused (`-2081`) | 0 | 16 | `state-invalidated` | 8 | 0 differing bytes |
| Forwarder body retargeted to an unqualified kernel | mismatch | invalid | refused (`-2081`) | 0 | 16 | `state-invalidated` | 1 | 0 differing bytes |

All three cases are **closed**. The gate behaviour is unchanged from 009I.5A.4
— the same eligibility transitions occur — but the cached state now follows the
gate instead of contradicting it.

## Numerical consistency

Every comparison is a complete 993,280-byte logit vector, not token agreement.

| Comparison | Differing bytes |
|---|---:|
| Live HEAD, incremental vs fresh — all six 0.8B cases | 0 each |
| Live HEAD fresh vs archived 009I.5A.5 corrected fresh — all six cases | 0 each |
| Archived 009I.5A.5, corrected incremental vs corrected fresh — all six cases | 0 each |
| Archived 009I.5A.5, before fresh vs after fresh — all six cases | 0 each |
| Archived 009I.5A.5 bounded 27B `gap-batchcapable`, incremental vs fresh | 0 |
| Archived 009I.5A.5 public continuation control, incremental vs fresh | 0 |

All twelve live captures on HEAD are byte-identical to archived 009I.5A.5
vectors; the digests and the identity mapping are recorded in
`f1-closure-results.json` under `live_capture_digests`.

## FUSED2-to-rowloop comparison

The numerically non-benign control for the F-1 class was reviewed and
reproduced.

- The historical stale-baseline continuation — a FUSED2 prefix mixed with
  rowloop execution — differs from its own fresh rowloop run in **704,965 of
  993,280 logit bytes**. This value was recomputed from the archived vectors and
  matches the reported figure exactly.
- The corrected replay on the current HEAD and its independent fresh process are
  **byte-identical** (0 differing bytes), and both match the archived corrected
  fresh vector.
- The rowloop configuration genuinely differs from the incumbent: the fresh
  rowloop vector differs from the fresh incumbent vector both live and in the
  archive. Without this control the F-1 class would be numerically untestable,
  because the incumbent's batched and sequential paths agree.

## Archived evidence verification

| Claim | Independent verification |
|---|---|
| Six 0.8B replay cases | All six archived corrected incremental/fresh pairs recomputed from the compressed vectors: 0 differing bytes each. All 60 manifest entries decompress to the recorded byte length and SHA-256. |
| One bounded 27B replay case | Archived `gap-batchcapable` incremental vs fresh: 0 differing bytes. Not rerun; the assignment scopes out further 27B testing. |
| Ten byte-identical incumbent numerical captures | All five configurations × prefill and decode, starting snapshot vs corrected snapshot: 0 differing bytes each, recomputed from the archived vectors. |
| 282/282 broad regression | Archived log SHA-256 matches its record; `Ran 282 tests in 1773.499s`, 282 `... ok`, zero failure/error lines, zero skips, summary `OK`; environment and discovery logs match their recorded digests; both added tests are present. The current tree independently discovers exactly **282** tests. The nine focused acceptance tests, including both new policy tests, were rerun on HEAD and pass. The full broad suite was not rerun. |
| Bounded performance comparison | Recomputed from the archived raw samples: warm median 176,128.0 µs baseline vs 176,957.5 µs candidate, ratio 1.0047096, i.e. **+0.47%**, matching the reported value; run order baseline/candidate/candidate/baseline; all four timing logs match their recorded digests. Not rerun; no hardware benchmark campaign was initiated. |
| Historical archive integrity | See below. |

## Historical archive integrity

Verified by raw bytes against pinned Git trees
(`archive-integrity.json`, script `probes/verify_integrity.py`):

- 1,731 tracked experiment files at the previous review commit — zero
  mismatches.
- 1,823 tracked experiment files at the starting HEAD, which includes the
  009I.5A.5 archive — zero mismatches.
- 98 tracked production files (`src/`, `forthbrain.fs`, `architectures/`,
  `backends/`, `tools/`, `docs/`) at the starting HEAD — zero mismatches.
- R002 worktree: 1,747 tracked files, HEAD `0fc0338`, clean status.
- Both recovery drafts byte-identical and still untracked.

The archived 009I.5A.5 integrity tool was also rerun unmodified and reports
`all_preserved: true`.

## Boundary observation: requested chunk size

One bounded, on-topic check was run outside the three documented F-1 mutations:
whether the requested prefill chunk size participates in the state signature. It
does not. Reducing the requested chunk size from 8 to 1 after a batch-8 prefix
leaves the signature matching, the cache valid and the pending continuation
acceptable; the nine-token prefix is reused and the seven new tokens then
execute sequentially (`batch=1`, `fallback=batch-size-1`). Probe:
`probes/chunk-size-boundary.fs`; log: `evidence/logs/chunk-size-boundary.log`.

This is the documented 009I.5A.5 interface boundary — "requested chunk size
retains its existing semantics within a batch-capable configuration" — and not
an F-1 mutation. It is numerically benign for the incumbent 0.8B configuration,
whose batched and sequential prefill are byte-identical, and for strict-parity
candidates, which by definition agree across both paths. It would matter only
for a future candidate whose batched path differs numerically from its
sequential path; that is recorded as a Step-2 planning constraint, not a Step-1
defect. It is reported here because it is the same shape as F-1 and a reader of
the readiness assessment should know it exists.

## Remaining limitations

- The historical intermittent worker mismatch and the wider-module native
  SIGILL limitation remain separately documented and unresolved. They were not
  reopened.
- The qualification table remains at 27 of 48 entries and the forwarder table
  at 0 of 8. Both fail closed when exhausted; the headroom is a Step-2 planning
  constraint.
- `contract-gate-diagnostic$` appends into a fixed 64-byte buffer without a
  bounds check. The longest current diagnostic is 56 bytes, so there is no
  overflow today; this remains a latent robustness observation carried forward
  from 009I.5A.4.
- The requested-chunk-size boundary described above.
- The 27B case and the full broad suite were verified from archived evidence
  rather than rerun, per assignment scope.

## Workspace, model and duration

- Canonical checkout `main`, start `72f8e527acdeeacea206bd468df096c7c14a8c7f`.
  Previous independent verification `e9aaaf82c0d0412b2c89298d2a08f58a0c374930`.
  R002 research worktree read-only at
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- Model: MiniMax-M4 (`minimax/minimax-m4`, provider `openrouter`). It is not a
  Claude or Anthropic model and is eligible under `AGENTS.md`. No Claude or
  Anthropic model, no delegated subagent and no local model advisor was used.
- Investigation ran from approximately 15:55 UTC to 16:25 UTC on 2026-12-07,
  about 30 minutes of active work including context recovery. This exceeds the
  10–15 minute target because the corrected-expectation adaptation had to be
  written, and because an order-dispatch defect in that adaptation was found and
  fixed before the results were accepted.
- Temporary artifacts live under `build/tmp/009i5a6/`. The disposable gforth
  cache, the raw live captures and the assembly script can be removed; the
  promoted evidence in this archive is sufficient to reproduce every result.
- No production code was modified. No R002 experimental kernel was integrated.
  Step 2 was not begun. No numerical profile was introduced and the contract
  architecture was not redesigned.

## Files

- `f1-closure-results.json` — machine-readable results.
- `integration-readiness.md` — readiness assessment.
- `archive-integrity.json` — raw-byte integrity record.
- `probes/` — reproduction tooling and instructions.
- `evidence/logs/` — 23 run logs and two summaries.
- `evidence/data/` — complete numerical comparison record.
