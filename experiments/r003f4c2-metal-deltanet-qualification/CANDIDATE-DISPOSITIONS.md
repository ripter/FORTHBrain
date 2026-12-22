# R003.F.4C.2 — Candidate Dispositions

Companion to `GUARD-ANALYSIS.md`. Dispositions are for **strict, exact** GPU
candidates only; no approximate or relaxed tier is introduced anywhere in this
assignment. "Qualified" never means "integrated": production integration is
R003.F.4C.3 work.

| Candidate | Arithmetic class | Disposition | Basis / limits |
|---|---|---|---|
| `ssm_delta_f32_exact` — **recovered R003.F.4C.1 fast path** (`s_k = 128`) | double-single + hardware f32, magnitude-only certificate | **REJECTED** (must not be integrated) | Two device-confirmed unsoundness defects: FTZ-destroyed subnormal residues (counterexample: 256/256 outputs wrong, all rows certified fast) and order-dependent signed zero (8 192 state elements wrong). Preserved unchanged in the R003.F.4C/R003.F.4C.1 archives as a failed candidate with its counterexample. |
| `ssm_delta_f32_exact` — **general path** (`s_k ≠ 128`, software binary64, one lane per row) | exact transcription of the incumbent | **QUALIFIED reference** | Campaign tail/`odd` cases (`s_k ∈ {6,7,127,129}`): `0` output and state differences against the native CPU reference; uses the R003.F.4B-certified integer `Sd` library, so the device FTZ behaviour cannot enter. Not used for `s_k = 128` by itself. |
| `ssm_delta_f32_exact` — **corrected R003.F.4C.2 kernel** (absolute FTZ floor, no exact zeros, non-zero accumulation, minimum exponent/budget) | same structure, corrected certificate | **QUALIFIED reference component** (strict, exact on its domain; exact fallback elsewhere) | Corrected kernel is bit-exact against the native CPU on the bounded campaign (`evidence/delta-campaign.json`), on the archived counterexample, and on the re-run R003.F.4C.1 suite. Limits: NaN-payload fidelity of the exact fallback is analysed empirically only; fast-path acceptance on real activations is unmeasured; production graph integration untested. |
| `rmsnorm_head_f32_exact` (`ssm_norm`, per-value-head rows of 128) | R003.F.4B three-stage certified cascade (DD fast path → exact `Sd` → exact left-to-right) | **NOT QUALIFIED IN THIS ASSIGNMENT** — blocked by session budget, not by a discovered defect | The reused R003.F.4B primitives are certified; the head geometry, row/stride handling and the incumbent per-head call contract are not yet verified on device, and this assignment's F1 device finding means the R003.F.4B double-single stage must be re-examined for the same subnormal-residue exposure before any head-norm claim. See `HEAD-NORMALIZATION.md`. |
| R003.F.4C.1 Conv1D + supporting strict kernels (sigmoid, gate/decay, decay-from-g, conv1d+silu+commit_hist, L2 norm) | strict/exact | **RETAINED as previously qualified** (not re-qualified here) | R003.F.4C.1 qualification (`46/46 × 3`) is prior evidence; this assignment did not re-audit their guards. Note that any of them that use double-single hardware arithmetic inherits the F1 exposure and must be reviewed under that light. |
| `rmsnorm_f32_2pass_fast` / `_s3` (R003.F.4C "Section 13" experiment) | double-single fast path | **REJECTED / exploratory** (unchanged from R003.F.4C.1) | Same code family as the rejected fast path; new evidence (F1) strengthens rather than weakens this rejection. |
| Fast-path 2-pass / reordered-reduction variants proposed in `DELTANET-FEASIBILITY.md §5` | double-single | **NOT PURSUED** | The summation-order difference is not the limiting factor: the corrected reduction order would still meet FTZ. Any future fast path must adopt the absolute-floor guard and the zero exclusions, and should be validated with the same counterexample. |

## Integration candidate for R003.F.4C.3

The only DeltaNet candidate carried forward is the **corrected**
`ssm_delta_f32_exact` from this experiment
(`metal/r003f4c2-kernels.metal`, assembled into `metal/kernels.metal`), with the
`probe_ftz` kernel recommended as a start-up device self-test. Its qualified
domain, fall-back conditions and remaining verification obligations are listed
in `R003F4C3-HANDOFF.md`.

## Preserved failures

* Recovered fast path — rejected, with `evidence/counterexample-*`.
* Intermediate corrected kernel that still admitted exact zeros — rejected,
  with `evidence/signed-zero-*.log`.
* `rmsnorm_f32_2pass_*` — rejected (prior).
