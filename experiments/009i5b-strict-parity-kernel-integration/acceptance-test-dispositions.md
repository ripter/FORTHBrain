# 009I.5B — Acceptance-test dispositions

Specification: the pinned 33-requirement R002.C acceptance set
(`production-integration-acceptance-tests.md`), as dispositioned by 009I.5A.4
(27 verified Step-1 requirements, 6 deferred to Steps 2–5).

## Step-1 requirements: preserved (not reopened)

All 27 verified Step-1 requirements (A1–A4, B1–B5, C1–C5, D1–D6, F1–F6 part,
F8) remain satisfied. The assignments production diff does not weaken the
gate, the dispatch preconditions, the signature, the hooks, the worker
safety, or the fail-closed behavior; the focused 009I.5A acceptance suite
re-ran clean on the final tree (9/9).

## Step-2 requirements: dispositions

| ID | Disposition | Evidence |
|---|---|---|
| E1 — `f2_pw_ldnp` is a true `FUSED2` drop-in | **Pass** | 96/96 canary edge cases with 0 differing bytes vs the production fused2 incumbents; complete 993,280-byte logit vectors byte-identical to the incumbent on prefill **and** decode for 0.8B and 27B, w2 and long32 (`complete-model-numerical-parity.json`) |
| E2 — Batched prefill remains active with candidates bound | **Pass** | `eff_batch=8`, `fb=none`, `q35m-sig match` in every candidate run: 0.8B (nw=8) and 27B (nw=10), w2 and long32, requested b8 and b16; b1 requested falls back to sequential as designed |
| E3 — Q8_0 evidence attributed to the right path | **Deferred (unaffected)** | No Q8_0 kernel is integrated in this assignment; the Q8_0 family is untouched, so prefill Q8_0 evidence cannot be misattributed here |
| E4 — Each contract change is isolated | **Pass** | The only production-visible change is the two GEMV bindings (`op-matvec-bf16`/`op-matvec-f16` and the two pool slots). GEMM tokens and every other family are byte-identical records; the candidate-vs-incumbent comparison therefore isolates exactly one binding per family, with 0 differing logit bytes |
| E5 — Numerical evidence is not greedy tokens | **Pass** | All comparisons are complete-logit byte comparisons (993,280-byte vectors), not token agreement; both prompts on both models, prefill and decode, plus the adversarial and canary fixtures |
| F7 — Kernel-specific regression coverage exists | **Pass** | `tests/test_009i5b_acceptance.py` (durable, discoverable): model-free binding/gate checks, the canary against production incumbents, the adversarial binary64 control, and the end-to-end 0-byte logit identity matrix (candidate/incumbent x batch 1,2,4,8,16 x fresh/incremental plus the selection-change replay). `tests/r002-strict-state-009i5b.fs` is the driver both the suite and the archive use |

## Step 1 requirements re-verified on the final tree

A1 (batch eligibility, real models): re-observed in every capture run
(eff_batch 8, no fallback). A2 (numerical identity): re-observed with the
incumbent captures byte-identical to the candidate captures. B1 (custom-op
fallback): re-run with the **candidate** configuration selected — an
undeclared custom `op-matvec-q8_0` still yields the gate refusal, `fb=custom-op`,
`eff_batch=1`, and 1,209 actual calls through the sequential path
(`probes/custom-fallback.fs`). D1 (hooks force sequential): untouched code
path, covered by the re-run 009I.5A suite. D2 (signature invalidation):
exercised with the candidate as the changed binding
(`persistent-state-validation.json`). D5 (portable execution): no portable
code changed; the portable path is covered by the broad regression. F1/F2
(tool exit discipline): the adapted canary keeps the same fail-closed exit
semantics, verified with both injection modes.

## Remaining deferred requirements (later steps)

- E3 (fully) — Q8_0 candidate decode attribution, when/if a Q8_0 change ever
  proceeds (R002.C Step 5).
- R002.C Step 3 GEMM tiling acceptance — explicitly out of scope for this
  assignment (see REPORT.md).

## Conclusion

27/27 applicable Step-1 requirements preserved; 6/6 Step-2-applicable
requirements (E1, E2, E4, E5, F7) pass; E3 remains deferred as it is
inapplicable without a Q8_0 integration.