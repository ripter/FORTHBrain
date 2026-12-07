# 009I.5B — Strict-Parity BF16/FP16 Production Kernel Integration

**R002.C Step 2**: integrate the qualified strict-parity BF16 and FP16 GEMV
candidates (`r002-bf16-f2-pw-ldnp`, `r002-f16-f2-pw-ldnp`) through the
completed contract-aware kernel architecture. Production integration
assignment; no new hardware research campaign.

**Result: both authorized candidates are integrated — verbatim
implementations, independently qualified, published through the contract
mechanism, and selectable through explicit backend words with byte parity,
retained batching, retained incremental reuse and supported performance at
every measured production worker count. The FP16 outstanding performance
qualification is closed with supported gains. No new numerical contract, no
profile, no automatic tuning, no dispatch thresholds. F-1 closure preserved.**

## Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `a3a8820fad8ce7040a4cf3f3efc64515b399b4d7` | `a3a8820fad8ce7040a4cf3f3efc64515b399b4d7` |
| R002 research worktree | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean, read-only |
| Working tree | only the two untracked recovery drafts | only the two untracked recovery drafts (byte-identical) |
| Broad regression baseline | 282/282 passing | preserved; see regression-results.json |

## Candidates

| Candidate | Contract | Qualification (this assignment) | Disposition |
|---|---|---|---|
| `r002-bf16-f2-pw-ldnp` | FUSED2 (byte-identical to `gemv-bf16-f32-forth-fused2`) | canary 96/96 `bytes_differ=0`; adversarial 3.875 exact; worker-invariant nw=8/10 incl. odd M=1025; instruction-identical rebuild vs archived research dylibs | **Integrated** |
| `r002-f16-f2-pw-ldnp` | FUSED2 (byte-identical to `gemv-f16-f32-forth-fused2`) | same, plus the outstanding A/B qualification **closed** | **Integrated** |

## Implementation

Forth owns the implementation. The R002 generator
(`generate-r002-u16-gemv.fs`) is copied **byte-for-byte** into
`src/arm64/generate-r002-strict.fs`; production emit drivers
(`emit-r002-strict-{bf16,f16}.fs`) emit only the qualified `f2_pw_ldnp`
function per format into `libforth_r002_strict_{bf16,f16}.dylib` through the
existing `backends/apple-arm64/build.sh` generator infrastructure (no
mandatory external numerical library; the existing dylibs rebuild
byte-identically: `NO DRIFT`). The functions are instruction-identical to the
archived research builds (253 and 250 instructions, encoding-identical).
`src/r002-strict-native.fs` prewarms and qualifies both candidates
(CONTRACT-GEMV, TIER-FUSED2); `backends/apple-arm64/backend.fs` publishes the
records and the explicit selection words `forthbrain-use-r002-strict` and
`forthbrain-parallel-r002-strict ( nw -- )`. The production defaults
(`forthbrain-use-native` / `forthbrain-parallel-on`) and every other
operation family are untouched. The GEMM tokens of both records remain the
incumbent fused2 pair, so the GEMV/GEMM execution pair stays numerically
compatible and batched prefill is retained.

One plan note: R002.C's Step-2 record-field sketch said `max-b=1`; under the
009I.5A.1 dispatch-time enforcement that value would refuse every batched
GEMM and break E2. The candidates are GEMVs and only ever execute at B=1; the
records therefore keep the incumbent permissive GEMM semantics (`max-b=0`).
This is documented in `production-binding-validation.json`.

## Kernel-level performance (paired alternating A/B via the production bindings)

Incumbents: `gemv-bf16-f32-forth-fused2` and `gemv-f16-f32-forth-fused2`
(**the** production FP16 incumbent — not `fused4`, per R002C E3). All
comparisons byte-identical; support rule: min paired speedup > 1.0.

| Shape | nw | BF16 min/med/max | FP16 min/med/max |
|---|---:|---|---|
| 27b_attn_q (12288×5120) | 1 | 1.224 / 1.248 / 1.292 (19 rds) | 1.214 / 1.241 / 1.264 (19 rds) |
| 27b_attn_q | 8 | 1.081 / 1.131 / 1.164 | 1.079 / 1.148 / 1.207 |
| 27b_attn_q | 10 | 1.135 / 1.197 / 1.253 | — |
| 27b_output_slice (32768×5120) | 10 | 1.147 / 1.203 / 1.228 | 1.180 / 1.232 / 1.251 |
| 08b_attn_q (4096×1024) | 8 | 1.166 / 1.212 / 1.354 | 1.166 / 1.212 / 1.212 |
| 08b_attn_q | 1 | 1.188 / 1.197 / 1.197 | 1.166 / 1.191 / 1.204 |

Every configuration is supported beyond variability, including the production
27B decode worker count (nw=10) and the 0.8B worker count (nw=8). The BF16
nw=1 claim is re-measured at 1.224–1.292 (R002C: 1.221–1.293).

**FP16 outstanding qualification — closed.** The R002.C-required A/B gap
(27b_attn_q nw=1, 27b_output_slice nw=10, 08b_attn_q nw=8, against
`gemv-f16-f32-forth-fused2`) all pass with minima above 1.0, and the 8-worker
attn_q configuration (0.8B production) is additionally supported.

## Complete-model performance (production entry points, ABBA)

- **Qwen3.5-0.8B** (nw=8, w2, 7 committed decode tokens): warm prefill median
  ~79.4 ms (incumbent) vs ~79.2 ms (candidate); decode ~85.1 ms vs ~84.0 ms —
  small GEMV-share effect, direction consistent.
- **Qwen3.8-27B** (nw=10, w2, 8 committed decode tokens): prefill ~1.375 s
  both (batched prefill is GEMM-dominated; GEMM unchanged — parity expected);
  decode step wall ~250 ms with the candidate consistently faster by ~0.6–1%,
  consistent with the ~15% BF16 GEMV share of the nw=10 step (R002C E5
  reconciliation) and the ~20% kernel GEMV gain.

Kernel-level gains do not equal model-level gains; both are reported
separately and no physical ceiling is claimed.

## Numerical validation

- **Complete logit parity**: 0 differing bytes in every 993,280-byte vector
  comparison, both models (Qwen3.5-0.8B and Qwen3.8-27B), both prompts (w2,
  long32), prefill and decode (8 committed decode tokens on 27B). Sequential
  (requested b1) equals batched (b2/b4/b8/b16); partial final batches equal;
  incremental reuse equals fresh replay; selection-change replay equals fresh.
- **Batch-size matrix**: request b ∈ {1,2,4,8,16} × {candidate, incumbent} ×
  {fresh, incremental} — 22 captures, all pairwise byte-identical; plus a 27B
  long32 prefill+decode capture at requested b16 (eff_batch=16, fb=none)
  byte-identical to b8 and to the incumbent.
- **Adversarial binary64 control**: exact 3.875 at K=264, M=8; the deliberate
  `wrong.bf16.f32acc` control is still detected (8/8 rows) while candidates,
  incumbents and portable references all hit 0x40780000 exactly.
- **Workers**: serial-reference worker invariance, 0 differing bytes at
  nw=8 and nw=10 including the odd-M 27B shape (M=1025, K=5120).
- **Effective batch**: every candidate run records eff_batch=8, fb=none,
  sig=match (0.8B nw=8 and 27B nw=10; requested b8 and b16). Requested b1
  records the designed sequential fallback.

## Persistent state

Candidate selection from a clean start retains 9-token incremental reuse and
batching, identical to the incumbent (strict parity — the documented
chunk-size boundary is inert for these candidates). Mid-sequence selection
mismatches the signature, invalidates the cache, refuses the pending
continuation (−2081) and replays with `state-invalidated`, byte-identical to
a fresh candidate run. No signature, gate, hook or interface change.

## Acceptance

27/27 applicable Step-1 requirements preserved (009I.5A focused suite re-ran
9/9). Step-2 applicable requirements: E1, E2, E4, E5, F7 **pass**; E3
(Q8_0 attribution) remains deferred — no Q8_0 kernel is integrated and the
family is untouched. Remaining R002.C Step 3–5 work remains deferred by
design. See acceptance-test-dispositions.md.

## Regression

Focused suites during implementation: 009I.5B acceptance (4/4), 009I.5A
acceptance (9/9), SmolLM2/backend/model suites (25/25), plus the model-free
canary/adversarial/smoke/invocation probes — all clean. The final broad
discovery is reported in regression-results.json; the run log is preserved.

## Historical archive integrity

See archive-integrity.json: all historical tracked experiment files verified
byte-for-byte; the R002 research worktree untouched at `0fc0338`; both
untracked recovery drafts byte-identical and still untracked.

## Remaining limitations

- The historical intermittent worker mismatch and the wider-module native
  SIGILL limitation remain separately documented and unresolved; they were
  not reopened. One invocation-probe run exhibited the intermittent worker
  flake (fewer slice invocations counted than workers); the evidence is
  preserved exactly as received alongside the clean run.
- The measured host shows better multi-worker kernel gains than the loaded
  R002C campaign; both raw datasets are preserved; the support rule is
  applied to this campaign's own paired samples.
- K>8192 (non-prewidened fallback) and the exceptional-value regime remain
  covered by the R002C records rather than by new measurements; no rounding
  or conversion path changes.
- `contract-gate-diagnostic$` fixed 64-byte buffer is unchanged (Step-1
  carry-forward observation).

## Workspace, model and duration

- Canonical checkout `main`, start
  `a3a8820fad8ce7040a4cf3f3efc64515b399b4d7`; integration commit
  `262c278892be4e4449411f232777450190a63e8c`; final HEAD recorded at
  assignment completion in the completion report. R002 worktree read-only at
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- Model: DeepSeek V4 Flash Latest (`openrouter/~deepseek/deepseek-v4-flash-latest`).
  It is not a Claude or Anthropic model and is eligible under AGENTS.md. No
  Claude or Anthropic model, no delegated subagent and no local model advisor
  was used.
- Duration: active work from approximately 11:05 UTC to 14:40 UTC on
  2026-12-07 (plus the broad regression run), including harness
  instrumentation and the forced restart of the broad run after an
  accidental termination.
- During the final broad regression it was found that three abandoned
  `gforth-fast` processes were still running and consuming full CPUs: two
  leftover AB-benchmark processes from this assignment's early instrumentation
  (killed by PID) and one `probe-c-persistent-state.fs` runaway from a
  previous session that had accumulated 233 CPU-minutes (killed by PID). The
  regression was restarted once on a clean machine and completed without
  contention.
- Temporary artifacts under `build/tmp/009i5b/`; the disposable gforth cache,
  raw duplicates and the interrupted regression output can be removed; the
  promoted evidence in this archive is sufficient to reproduce every result.

## Files

- `REPORT.md` · `candidate-dispositions.md` · `numerical-contract-validation.md`
- `candidate-qualification-results.json` · `production-binding-validation.json`
- `complete-model-numerical-parity.json` · `batch-size-parity-results.json`
- `persistent-state-validation.json` · `kernel-performance-results.json`
- `model-performance-results.json` · `acceptance-test-dispositions.md`
- `regression-results.json` · `integration-and-rollback.md` · `archive-integrity.json`
- `tools/` (five tools plus the 27B runner) · `probes/` (six probes + README)
- `evidence/captures/` (58 logit-variant captures and gate probes) ·
  `evidence/logs/` (all raw tool outputs)