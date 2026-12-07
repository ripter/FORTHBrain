# 009I.5B.R — Integration readiness

Overall assessment of the completed R002.C Step 2 production integration of the
strict-parity BF16 and FP16 fused2 pre-widened LDNP kernels, based on the
independent verification in this archive.

## Assessment

**B — Specific correction or validation required.**

No numerical defect and no production integration defect was found. The
integrated implementations are the qualified research candidates, the numerical
contract holds, production selection and batching behave as documented, and the
archived regression evidence is sound.

The **B** rating is driven by one material evidence defect (**N-1**) in the
archived numerical record, plus three non-blocking documentation findings
(**D-1**, **D-2**, **D-3**) and one non-blocking methodological finding
(**P-1**). None of these requires a code change, a re-measurement campaign, or
reopening any previously closed item.

## Requirement-by-requirement

| Area | Verdict | Basis |
|---|---|---|
| Implementations correspond to the qualified research candidates | **Verified** | generator byte-identical (`99ccb42b…`); only the qualified symbol exported; 253/250 instructions and all encodings identical to the archived research dylibs |
| Strict fused2 accumulation-tree compatibility | **Verified** | 96/96 canary edge cases per candidate, 0 differing bytes vs the production fused2 incumbents (independent re-run) |
| Binary64 accumulation | **Verified** | 37/37 `fmla` are `fmla.2d`; zero binary32 accumulate instructions present; adversarial fixture exact 3.875 / `0x40780000` |
| Correct rounding and numerical contracts | **Verified** | exactly one binary32 narrowing per output row (`fcvtn v0.2s,v0.2d` for 2 rows; `fcvt s0,d0` for the 1-row tail and the K>8192 fallback) |
| ABI and register preservation | **Verified** | `x19..x22` and `d8..d15` saved/restored; libcc ABI `(W x y M K)` identical to fused2 |
| Shape, alignment and tail restrictions | **Verified** | record fields all permissive (`m-parity`, `min-k`, `k-blk`, `min-align`, `max-b` = 0); odd M=1025 and K ∈ {0,1,7,8,9,15,16,17,33,513,5120,8200} byte-identical to the incumbent |
| Worker partition compatibility | **Verified** | 0 differing bytes vs a serial reference at nw=8 and nw=10, including odd M=1025 |
| Actual registered implementation selection | **Verified** | `probes/009i5br-binding-report.fs` prints the resolved token names in every state |
| Correct incumbent fallback for unsupported configurations | **Verified** | `probes/custom-fallback.fs` under the candidate configuration: gate refusal, `fb=custom-op`, `eff_batch=1`, 1,209 sequential calls — identical to the archived result |
| Instruction-identical research and production builds | **Verified** | independent `objdump` comparison; also verified for a fresh rebuild |
| Adversarial and canary fixtures | **Verified** | both re-run; 198 canary cases and 7 adversarial cases pass; both self-test injection modes exit non-zero |
| Deliberately incorrect FP32 control remains detectable | **Verified** | `wrong.bf16.f32acc` mismatches on all 8 rows |
| No greedy-token substitution | **Verified** | every comparison in this review is a complete byte-for-byte logit-vector comparison |
| Existing production defaults unchanged | **Verified** | `forthbrain-use-native` / `forthbrain-parallel-on` restore the fused2 incumbents in both bindings and records |
| `forthbrain-use-r002-strict` selects the intended candidates | **Verified** | `op-matvec-bf16/f16` bound directly to the candidates |
| `forthbrain-parallel-r002-strict` selects the intended pooled candidates | **Verified** | pool slots hold the candidates; records republished with `TIER-FUSED2` |
| GEMM implementations remain correctly paired | **Verified** | `gemm-{bf16,f16}-f32-raw` and `gemm-*-forth-neon` unchanged in every state |
| Production prefill retains effective batching | **Verified** | candidate b8 → `eff_batch=8, fb=none, sig=match`; b1 → designed sequential fallback |
| Custom-operation fallback functional | **Verified** | 1,209 calls, identical to archive |
| Candidate/incumbent selection reversible | **Verified** | full round trip in the binding report |
| `max-b=1` restriction interpretation | **Verified as correct** | `src/kernel-contract.fs:446` confirms `max-b=0` means no B restriction; `max-b=1` would refuse every batched GEMM. Final records accurately describe the supported domain |
| Bounded Qwen3.5-0.8B production-path reproduction | **Verified** | 4 captures through production entry points, batch gate not bypassed, 0 differing logit bytes |
| Actual candidate invocation | **Verified** | independent model-level probe: candidate slot dispatched during real batched production prefill (`f16_seen=1`, `f16_calls>=8`), logit vector byte-identical to the plain candidate run |
| Complete relevant logit parity | **Verified** | 8 independent 0.8B captures collapse to 2 distinct hashes (prefill/decode) and match the archive byte-for-byte |
| Parity across incumbent/candidate, sequential/batched, supported batch sizes, partial final batches, incremental, fresh, mid-conversation selection changes | **Verified** | 6 independent state captures (including a 7-token partial final batch) all byte-identical to each other and to the archive; archived 22-capture batch matrix reviewed |
| Representative selection-change replay reproduced | **Verified** | `cand/incremental`: signature mismatch, cache invalid, pending continuation refused (`-2081`), full replay `state-invalidated`, byte-identical to fresh |
| Representative unchanged-policy incremental reuse reproduced | **Verified** | `unchanged/incremental`: signature match, cache valid, 9 reused / 7 new, no replay, `eff_batch=7`, byte-identical to fresh |
| F-1 closure preserved | **Verified** | not reopened; no signature, gate, hook or interface change in the integration |
| 11 paired kernel comparisons | **Verified** | all 11 JSON entries cross-validated field-by-field against their indexed raw logs |
| Correct production incumbents in the comparisons | **Verified** | `gemv-{bf16,f16}-f32-forth-fused2`, not `fused4` |
| Correct speed-ratio calculations | **Verified** | per-round paired ratios; min/med/max of those ratios |
| Recorded variability | **Verified** | the unfavourable `ab-1.out` 11-round repeat (min 0.986) is preserved and explained |
| Complete numerical parity during comparison | **Verified** | `bytes_differ = 0` in all 11 archived and all 4 independent comparisons |
| FP16 outstanding qualification closure | **Verified** | all five required configurations pass with minima above 1.0 against the correct incumbent |
| Independent alternating A/B of representative BF16 and FP16 shapes | **Performed** | 4 comparisons, 7 rounds, `bytes_differ = 0`; see Finding P-1 |
| Complete-model timing evidence | **Verified** | kernel-level gains correctly distinguished from model-level gains, with the GEMV-share reconciliation and no bandwidth-ceiling claim |
| Broad regression result | **Verified** | 286 discovered / 286 ran / 286 passed / 0 failures, errors, skips / exit 0; log content matches |
| Archived numerical captures, including 27B decode steps | **Partially verified — see Finding N-1** | 27B w2 decode is genuine (918,256 differing bytes, 8 committed tokens); 27B long32 decode is a duplicate of the prefill vector (0 decode forward steps) |
| Intermittent invocation-probe failure | **Verified as historical** | preserved; classified as the historical worker-slice mismatch, not a new integration defect |
| Wider-module SIGILL limitation | **Not reopened** | remains unresolved, per the assignment |
| Process/workspace observations | **Reviewed** | no stray `gforth` processes during this review; see the recommendation below |

## Findings requiring correction

### N-1 — material: the archived 27B long32 decode evidence is vacuous

All six archived `27b-long32-*` captures share one SHA-256
(`b7611136…`), i.e. the "decode" captures are byte-identical duplicates of the
prefill captures.

Independently confirmed by `probes/009i5br-27b-decode-audit.fs` on
Qwen3.8-27B-UD-Q8_K_XL (nw=10, candidate selected):

```
long32: generated_tokens=1  stop_reason=EOG  generated_ids=248046
         prefill_vs_post_decode_bytes_differ=0
         decode_forward_steps=0  (first sampled token was EOG; arch-step never ran)
w2:     generated_tokens=8  stop_reason=MAX  generated_ids=9419 0 2500 628 353 1438 488 3242
         prefill_vs_post_decode_bytes_differ=918256
         decode_forward_steps>=1
```

Mechanism: `src/generate-cached.fs` `(cgen-decode-loop)` is entered with
`have-logits? = true`, so iteration 0 samples from the prefill logits without
running `arch-step`. For the 27B long32 fixture the first greedy token (248046)
satisfies `tok-eog?`, so the loop leaves before any decode forward pass and
`cgen-logits-buf` still holds the prefill logits.

Statements requiring correction:

1. `complete-model-numerical-parity.json` — `"decode_long32_8_committed_tokens"`
   and the note "production prefill plus eight actual committed decode steps per
   capture (the decode path is exercised on real layers)".
2. `REPORT.md` — "prefill and decode (8 committed decode tokens on 27B)".
3. `tools/run_27b_bounded.py` docstring — "at least one actual committed decode
   step (8 generated tokens)".

**The 27B decode-path parity conclusion survives**, evidenced by the 27B w2
fixture (918,256 differing logit bytes, 8 committed tokens, ≥7 decode forward
steps) and by the 0.8B w2 and long32 fixtures (both decode captures differ from
their prefill captures). The 27B complete-model timing used w2 and is unaffected.

No re-measurement is required — only the three statements need correcting.

### P-1 — non-blocking: the `min > 1.0` support rule is noise-dominated for the small shape

This review's independent 7-round sample of c10 (FP16 08b_attn_q nw=8) yields
`paired_speedup_min = 0.992` — below the archive's own support rule — with a
median of 1.191 against the archived 1.212, on a host that was not quiet
(`[redacted desktop monitor]` ~19.6% CPU, `[redacted unrelated desktop app]` ~8.3% CPU). The archive already
preserves the same phenomenon for c01 (`ab-1.out`, 11 rounds, min 0.986).

Recommendation: for the two `08b_attn_q` comparisons, report the median paired
speedup and the round count alongside the minimum, and state the
host-quiescence precondition, rather than treating `min > 1.0` as a scale-free
criterion. The archived quiet-host 11-round data (min 1.166) remains the better
evidence for the small shape.

### D-1 — non-blocking: the archived integrity record understates the production surface

`archive-integrity.json` documents 3 modified production files but omits the
**7 newly added** production/test files, because
`probes/verify_integrity.py` iterates only files that already existed at the
starting commit and its production prefix list excludes `tests/`. No integrity
violation exists — all 7 added files are legitimate integration deliverables —
but the archived record does not prove their provenance. This review's
`probes/009i5br-verify-integrity.py` covers the full surface (3 modified + 7
added, 0 removed).

### D-2 — non-blocking: the whole-file dylib hash is not a stable reproducibility handle

Re-emitting and re-linking produces an identical `.s`, a byte-identical
`__TEXT,__text` section and identical instruction encodings, but a different
whole-file SHA-256 because the linker stamps a fresh `LC_UUID` per link. The
"NO DRIFT" claim should be stated in terms of the emitted assembly, the code
section and the instruction encodings.

### D-3 — non-blocking: the required working directory is not documented

`probes/README.md` does not state the working directory the probes require. Its
explicit commands (`gforth tools/009i5b-ab-bench.fs`,
`gforth tools/009i5b-capture.fs`, `gforth tests/r002-strict-state-009i5b.fs`)
are repository-root-relative and correct, but the model-free probes
(`probes/smoke.fs`, `probes/invocation.fs`, `tools/009i5b-canary.fs`,
`tools/009i5b-adversarial.fs`) are listed by filename only, and the tool sources
use relative `require` paths (`require r002e-common.fs`,
`require ../../../src/arm64/bind-r002-strict.fs`) that invite a from-`tools/`
invocation.

That invocation fails: with `cwd = tools/`, `gforth 009i5b-adversarial.fs` aborts
at `src/arm64/bind-q4_0-q8_0.fs` with "Invalid memory address" inside libcc's
`compile-wrapper-function1`. The identical require sequence succeeds when the
entry script is given as a repository-root-relative or absolute path, and
reproduces the archived result exactly. The archived `adversarial.out` warning
paths are repository-root-relative, confirming that was the original convention.
The working directory is the only variable between the failing and succeeding
invocations; the wider module chain loads correctly from the repository root with
the strict module active. The precise libcc failure mode (presumably a duplicate
`c-library` load from `require` path resolution) was not further diagnosed, as it
is unrelated to this integration.

Recommendation: state the working-directory requirement explicitly in
`probes/README.md`.

## Process-lifecycle recommendation

The 009I.5B report records three abandoned `gforth-fast` processes found during
the final broad regression — two leftover A/B benchmark processes from that
assignment's early instrumentation and one `probe-c-persistent-state.fs`
runaway that had accumulated 233 CPU-minutes — killed by PID, with the
regression restarted once on a clean machine. No stray `gforth` processes were
present at the start or end of this review.

**Recommended small durable improvement (not implemented by this review, per the
assignment's scope):** have the benchmark/capture drivers record their own PID
to a file under `build/tmp/<assignment-id>/pids/` at start and remove it on
normal exit, so that a timed-out or interrupted session leaves a machine-readable
list of its own inference processes. This is a few lines in the existing runner
scripts, requires no new subsystem, and turns the current manual
`ps | grep gforth` discovery into a deterministic cleanup step. It should not
kill anything it did not start, and it must not touch unrelated user processes.

## Recommended next actions

1. Correct the three statements listed under **N-1** (documentation only).
2. Apply the **P-1** reporting adjustment to the two `08b_attn_q` comparisons.
3. Extend the integrity verifier per **D-1** (this review's verifier can be
   adopted as-is).
4. Adjust the **D-2** NO-DRIFT wording and the **D-3** invocation note in
   `probes/README.md`.
5. Optionally adopt the process-lifecycle improvement above.

None of these blocks R002.C Step 3. No production code change is required, and
no previously closed item needs reopening.

## Scope boundaries respected

- No production code was modified.
- The contract architecture was not redesigned.
- The hardware research campaign was not repeated (4 of 11 comparisons re-run at
  7 rounds; the 27B long32 audit was a single bounded run justified by a
  concrete discrepancy).
- R002.C Step 3 was not begun; GEMM tiling was not integrated.
- No new numerical profile was introduced.
- No experimental Q8_0 kernel was integrated.
- No unrelated architecture review was conducted.
- The previously verified F-1 closure was preserved.
- The general native stability investigation and the wider-module SIGILL
  limitation were not reopened.
- All historical tracked experiment archives were preserved byte-for-byte
  (1,861/1,861 verified).
- The R002 research checkout was preserved unchanged at `0fc0338`, clean.
- Both untracked recovery drafts were preserved byte-identical and untracked.
- No Claude or Anthropic model, subagent or local model advisor was used.
