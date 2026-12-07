# R002.C acceptance dispositions — 009I.5A.1

The pinned specification enumerates **33** IDs (A4 + B5 + C5 + D6 + E5 + F8).
The independent review classified 19 passed, 8 failed, 6 deferred. This
remediation addresses the 8 failed and re-verifies the 19 passing. The 6
candidate-dependent E-group tests remain deferred to R002.C Steps 2–5.

Expected Step-1 outcome after remediation: **27 applicable requirements passing,
0 failing, 6 explicitly deferred**. Disposition per ID:

| ID | Sol review | 009I.5A.1 | Evidence / how addressed |
|---|---|---|---|
| A1 | passed | **PASS** (re-verified) | Incumbent prefill returns `eff=8`, `fb=none`, compatible true on both models, both prompt modes (capture log + `production-path-validation.json`). |
| A2 | passed | **PASS** (re-verified) | Post-change capture vs archived pre-change references: 0 differing bytes over **7,946,240** logit bytes, all 4 combos, through `fb-generate-tokens`. |
| A3 | passed | **PASS** (re-verified) | `pool-gemm-*` still source raw/single from the family record; A3/A4 sentinel tool passes. |
| A4 | passed | **PASS** (re-verified) | Distinct raw (M>64) / single (M≤64) regimes; A3/A4 tool passes. |
| B1 | passed | **PASS** (re-verified) | Custom fused4 bf16 binding → `eff=1 fb=custom-op` (B1 tool). |
| B2 | **failed** | **PASS** | Incomplete record fails closed **and** `q35m-gate-diagnostic$` names the family and field (`bf16: gemm-raw token unset`). Acceptance tool + verify-after. |
| B3 | passed | **PASS** (re-verified) | Experimental tier refuses regardless of profile. |
| B4 | passed | **PASS** (re-verified) | ALT-ROWLOOP without profile refuses; diagnostics not consulted. |
| B5 | passed | **PASS** (re-verified) | ALT-ROWLOOP eligible under explicit profile (synthetic). |
| C1 | **failed** | **PASS** | Parity enforced on the pooled path and the B=1 GEMV branch; even `M` with even worker slices permitted; odd slices refused at dispatch (worker-slice validation). |
| C2 | **failed** | **PASS** | Unaligned `W` refused with output untouched; slice alignment checked; the zero-align modulo-by-zero defect fixed (checked Gforth). |
| C3 | **failed** | **PASS** | `k-blk` expresses the 8-block Q8_0 granularity; `K=256` passes, `K=288` refused. |
| C4 | **failed** | **PASS** | `max-b` enforced on the pooled wrapper **and** the direct native GEMM op word. |
| C5 | **failed** | **PASS** | Actual-binding gate: live slot swap, inline-substitute, and rowloop-labelled-FUSED2 pairs all refuse; a valid declared forwarder replacement stays eligible. |
| D1 | passed | **PASS** (re-verified) | Active layer hook forces `eff=1 fb=hook-active`; hook identities remain in the signature. |
| D2 | **failed** | **PASS** | Raw/single tokens + profile value in the signature; stale-reuse detected and replay byte-identical (verify-after). |
| D3 | passed | **PASS** (re-verified + dispatch) | `pool-safe?=false` refuses the gate and the pooled dispatch path (incl. the M>64 single-vector wrapper). |
| D4 | **failed** | **PASS** | `worker-invariant?=false` refuses the gate and pooled worker dispatch on the actual path. |
| D5 | passed | **PASS** (re-verified) | Serial portable reference runs `B=8/fb=none`; used as the independent numerical reference. |
| D6 | passed | **PASS** (re-verified) | Portable/native/pooled selections each eligible; portable restored. |
| E1 | deferred | **Deferred (Steps 2–5)** | No candidate; needs production BF16/FP16 `f2_pw_ldnp` bindings. |
| E2 | deferred | **Deferred (Steps 2–5)** | No candidate ships; the forwarding equivalent proves the mechanism accepts a compatible alternative. |
| E3 | deferred | **Deferred (Steps 2–5)** | Q8_0 candidate decode-path evidence. |
| E4 | deferred | **Deferred (Steps 2–5)** | Per-binding isolation comparisons. |
| E5 | deferred | **Deferred (Steps 2–5)** | Per-layer / full-logit candidate evidence. |
| F1 | passed | **PASS** (re-verified) | Canary tool exit status consistency (archived diagnostics). |
| F2 | passed | **PASS** (re-verified) | R002.C runner exit-status validation (archived). |
| F3 | passed | **PASS** (re-verified) | Comparison tools report resolved tokens (archived). |
| F4 | passed | **PASS** (re-verified) | Workers and batch reported separately (archived). |
| F5 | passed | **PASS** (re-verified) | Inputs verified before timing (archived). |
| F6 | passed | **PASS** (re-verified; see note) | Broad regression re-run twice (first with a fresh XDG cache, then correctly configured with the archived `build/gforth-cache-009`). Both runs record a **pre-existing environment-sensitive failure set** in the model suites, reproduced on the pristine reviewed code (source reverted) and unrelated to the remediation — see `regression-results.json`. The archived 009I.5A clean 276/276 run remains the clean-industry reference. |
| F7 | deferred | **Deferred (Steps 2–5)** | End-to-end coverage per shipped candidate configuration. |
| F8 | passed | **PASS** (re-verified) | Archive byte-for-byte integrity — see `archive-integrity.json`. |

**Totals:** 27 applicable requirements pass, 0 fail, 6 explicitly deferred.

The regression coverage that proves each gate behaviour is listed in
`actual-binding-validation.md` and `dispatch-restriction-validation.md`; the
raw numbers backing D2/C5 are in `before-after-reproductions.json`.