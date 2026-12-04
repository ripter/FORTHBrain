# Investigation Log — Experiment R001

## 2026-12-03 — Setup & Prior Evidence Review
- Verified main repository HEAD at `b5e57b5c5318a06d4f6043dc75f5ee3031042860` with pre-existing untracked drafts `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` untouched.
- Created isolated branch `research/numerical-fidelity-r001` and worktree `/Users/<user>/dev/FORTHBrain-r001`.
- Built all Forth native ARM64 libraries and pinned llama.cpp (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) libraries and capture tools in `/Users/<user>/dev/FORTHBrain-r001/build/`.
- Independently verified both Reference Brain SHA-256 digests:
  - `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`: `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`
  - `Qwen3.8-27B-UD-Q8_K_XL.gguf`: `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- Recorded 788-file historical archive integrity baseline (`0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`).
- Inspected pinned llama.cpp CPU source (`ops.cpp`, `vec.h`, `vec.cpp`, `simd-mappings.h`, `arch/arm/quants.c`, `arch/arm/repack.cpp`, `src/models/qwen35.cpp`, `src/models/models.h`) and identified key execution-contract differences relative to FORTHBrain:
  1. **RMSNorm (`ops.cpp:4115-4137`)**: computes `x[i]*x[i]` in FP32 before widening to `double`, rounds `mean = sum/n` to FP32, computes `scale = 1.0f/sqrtf(mean + eps)` in FP32, then multiplies `(x[i] * scale) * w[i]` in FP32. FORTHBrain's `rms-norm-f32-ggml` still computes `x[i]^2`, `mean+eps`, and `inv_rms` in binary64!
  2. **L2 Norm (`models.h:17`)**: `ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n))` — two separate FP32 ops (`rms_norm` with `eps/n`, then scale by `1.0f/sqrtf(n)`).
  3. **Gated DeltaNet (`ops.cpp:11121-11188`)**: FP32 `expf(g)`, FP32 `ggml_vec_scale_f32`, 16-way NEON FP32 FMA `ggml_vec_dot_f32` (`4 x float32x4_t` accumulators with `vfmaq_f32` and binary-tree + `vaddvq_f32` reduction), FP32 `(v - sum) * beta`, NEON FP32 FMA `ggml_vec_mad_f32`, and FP32 `sum * (1.0f/sqrtf(S_v))`.
  4. **SiLU / SwiGLU (`vec.h:1190-1221`, `vec.cpp:459-540`)**: ARM64 NEON `ggml_v_silu` uses a polynomial approximation `ggml_v_expf` (up to ~1.95 ULP error in `expf`) in FP32!
  5. **SSM Conv (`ops.cpp:9897-9907`)**: FP32 sequential accumulation (`sumf += s * c`), stored to FP32 BEFORE separate `ggml_silu` node.
  6. **Q8_0 activation quantizer (`arch/arm/quants.c:41-77`)**: divides `x` by unrounded `d_f32 = amax / 127.0f` while storing `fp16(d_f32)`.
  7. **Q8_0 GEMV (`arch/arm/repack.cpp:1950`)**: FP32 FMA accumulation per block (`vfmaq_f32(acc, float(idot), float(d_a)*float(d_b))`).
  8. **BF16 GEMV (`vec.cpp:257-261`)**: converts FP32 activation to BF16 once, then scalar loop accumulating `(double)(bf16_to_f32(x) * bf16_to_f32(y))`.
- Documented pre-evaluation methodology, hypotheses, and research plan before running R001.1 evaluations.

## 2026-12-03 — Milestone R001.1 Complete (Independent Mathematical Ground Truth)
- Implemented `r001_1_oracle/ggml_ops_harness.c` (standalone pinned-GGML CPU harness covering `rmsnorm`, `quant_q8_0`, `gemv_q8_0` unrepacked + `q8_0_4x8` repacked, `gemv_bf16`, `deltanet`, `gated_norm`, `swiglu`, `dot_f32`), `r001_1_oracle/forth_ops_harness.fs`, and `r001_1_oracle/math_oracle.py` (pure Python `Fraction` + 60-digit `Decimal` oracle).
- Ran full 9-suite evaluation across synthetic stress vectors and real captured 27B activations/weights (`r001_1_results.json`).
- Confirmed H1 completely: FORTHBrain's default binary64 kernels are strictly closer to exact mathematical ground truth than pinned GGML on every single tested operation family (1.96x–43,300x lower RMSE).
- Discovered that:
  - `rms-norm-f32-ggml` is still not bit-identical to pinned GGML (`145/5120` diffs on L30 t5 `attn_norm`, `95/128` diffs on `ssm_norm`) due to binary64 `x^2` and `inv_rms`.
  - Pinned GGML's ARM64 NEON `ggml_v_silu` uses a polynomial `ggml_v_expf` approximation (`max_ulp=3` in SwiGLU, `max_ulp=4` in gated norm).
  - On BOTH Stage-D trigger blocks (`blk 17` in L30 t4 and `blk 81` in L62 t7), the 60-digit exact mathematical oracle yields `fp16(d) = 0x1d4f` and `0x277d`, proving FORTHBrain's precision-preserving side of the midpoint is mathematically closer to ground truth than GGML's (`0x1d50` and `0x277c`).
- Updated `r001_1_oracle/summary.md`, `findings.md`, `claim-verification-matrix.md`, and `CHECKPOINT.md`. Ready to commit Milestone R001.1 and begin R001.2.

## 2026-12-03 — Milestone R001.2 Complete (DeltaNet Execution Contracts & Stage-D Resolution)
- Committed R001.1 at `194d281095dbca8494f5d0fcc082886f7a361b91`.
- Performed controlled single-stage substitutions on actual 27B Layer 30 token 4 (`blk 17`) and Layer 62 token 7 (`blk 81`):
  - Confirmed substituting GGML `o_GG` into FORTHBrain `q35r-gate-out` flips both trigger blocks bit-identically to GGML.
  - Implemented `dot-f32-ggml-neon16` and `ssm-delta-f32-ggml` in pure portable Forth (`src/qwen35-recurrent.fs`), verified **0/786,432 state diffs and 0/6,144 output diffs** vs pinned GGML on Layer 62 token 7, and **47/48 heads bit-exact** on Layer 30 token 4 (head 24 differs by 1 ULP due to macOS `libm` `expf`).
  - Discovered that replacing `op-ssm-delta` alone does NOT resolve Stage D because upstream 1-ULP differences in `ssm-conv` (unfused FP32 + NEON polynomial `ggml_v_silu`), `ssm-l2` (`ggml_scale(ggml_rms_norm)`), `ssm-sigmoid/gate` (FP32), and `rms-norm-f32-ggml` (binary64 `x^2` and `inv_rms`) also shift the trigger blocks across the same binary16 midpoints.
- Implemented selectable portable Forth `rms-norm-f32-ggml-exact`, `ggml-v-expf`, `silu-f32-ggml`, `silu-mul-f32-ggml` (`src/nn-ops.fs`), `ssm-conv-f32-ggml`, `ssm-l2-f32-ggml`, `ssm-sigmoid-f32-ggml`, `ssm-gate-f32-ggml` (`src/qwen35-recurrent.fs`), and `q35m-use-reference-compatible` (`src/qwen35-model.fs`), preserving all binary64 defaults and historical `rms-norm-f32-ggml`.
- Re-evaluated actual 27B Stage-C and Stage-D workloads across Layers `0, 3, 30, 31, 62, 63`: **48 of 48 token-layer outputs are 100% bit-identical (`0.000e+00`) to pinned `llama-capture-qwen35`**, **24/24 conv_silu outputs bit-identical**, and recurrent states agree within `5.96e-8` (`<= 5e-3`). Stage D passes under unchanged acceptance bounds.
- Verified state invalidation, replay, hooks (`R001_2_STATE_FAILS=0`), and 22/22 focused tests (`test_r001_2_deltanet_contracts.py`, `test_qwen_recurrent_009f.py`, `test_qwen_ssm_009h1.py`). Ready to commit Milestone R001.2 and begin R001.3.

## 2026-12-03 — Milestone R001.3 Complete (Quantization Sensitivity)
- Committed R001.2 at `d7100f658b4af02abb1116873987c7ed2bc9c749`.
- Executed controlled quantization-sensitivity analysis (`r001_3_quant_sensitivity/analyze_quant_sensitivity.py`, results in `r001_3_results.json`) across real 27B and 0.8B activations and weights.
- Proved the exact `|Δd/d|·||q_blk||_2` RMS ratio between scale-only and single-lane flips (empirical `0.115–0.183` vs theoretical `0.122–0.184`), measured binary16 midpoint and half-integer flip rates under `1e-7..1e-4` perturbations, documented `>100x` `ssm_norm` amplification across all 48/48 heads of Layers 30 and 62, and independently quantified 0.8B token-9 block-21 (`max_abs = 5.233e-4` on `blk.0.attn_qkv` with 0 lane changes).
- Refuted H3 (`exact_stored_scale` Q8_0 quantizer): coupling `qs` to `fp16(d)` degrades perturbation stability by up to `7.4x` without consistent Regime-A gain; `mse_optimal_scale` yields only `1%–3%` Regime-A gain at ~30x compute cost. Standard Q8_0 activation quantization is kept unchanged. Ready to commit Milestone R001.3 and begin R001.4 (F03).

## 2026-12-03 — Milestone R001.4 Complete (F03 Causal Resolution)
- Committed R001.3 at `fecbb17d82ef654bd026af354d520c40692cafeb`.
- Identified `GGML_TYPE_F16` matvec contract on ARM64 (`ggml_vec_dot_f16_f32` in `vec.cpp:426-450`: 64-element chunks with 16-lane striped FP32 FMA summed in binary64) and implemented selectable portable Forth `dot-f16-f32-ggml` / `gemv-f16-f32-ggml` in `src/f16.fs` (verified `0/1,024` diffs on 0.8B `blk.0.ssm_out`), wired into `q35m-use-reference-compatible`.
- Evaluated the exact 0.8B 19-position F03 workload (`r001_4_f03/evaluate_f03.py`, `r001_4_results.json`):
  - Pure portable Forth `q35m-use-reference-compatible` achieved **bit-identical position 0 across all 24 layers and all 248,320 logits (`0.000000e+00`)**, `<= 3.81e-6` on positions 1–3, and reduced peak `max_abs` from `0.8201` to `0.5106` (only pos 10 barely over `0.5`).
  - Traced the first divergences on `t1` (`L21`, `1.19e-7`) and `t2` (`L1`, `1.49e-8`) directly to Apple macOS `libm` `expf` being 1 ULP inaccurate vs 60-digit exact math (`L1 t2 h5`, `L21 t1 h15`).
  - Controlled diagnostic substituting host `libm` `expf`/`log1pf` (kept strictly outside `src/`) made **positions 0–9 (10/19, 2.48M logits) 100% bit-identical** and **passed ALL unchanged F03 criteria** (`Top-1 19/19`, `Top-5 19/19`, `max_abs 0.2673 <= 0.5`, `max_rel 0.0111 <= 0.03`, `min_cos 0.999814 >= 0.9995`).
- Ready to commit Milestone R001.4 and begin Milestone R001.5 (Complete-Model 27B Numerical Fidelity!).

## 2026-12-03 — Milestone R001.5 Complete (Complete-Model Qwen3.8-27B Fidelity & Gate E PASS)
- Committed R001.4 at `c7d935fbfdf57d1b6d030ad68c24d08ccd2c405f`.
- Traced 64-layer single-token (`760` pos 0) execution on Qwen3.8-27B against a fresh 64-layer pinned `llama-capture-qwen35` capture: Layers `0..10` were 100% bit-identical (`0.000e+00`), and Layer 11 (full attention) first diverged (`3.052e-4`) due to binary64 `q35-sigmoid-mul` in `src/qwen35-block.fs`.
- Factored `op-sigmoid-mul` (`sigmoid-mul-f32` default, `sigmoid-mul-f32-ggml` selectable in `src/nn-ops.fs`), wired into `q35-sig` (10 cells), `q35m-sig` (22 cells), and `q35m-use-reference-compatible`.
- Re-ran complete 64-layer Qwen3.8-27B (`r001_5_27b_fidelity/evaluate_27b.py --with-3tok`, results in `r001_5_results.json`):
  - Single token `760` pos 0 under `C_r001_reference_compatible`: **100% bit-identical (`0.000000e+00`, 0 byte diffs) on final hidden (5,120 floats) AND ALL 248,320 logits** -> **Frozen Gate E PASSES (`0.000 <= 0.04/0.05`)** and **009I.2B.3A TV budget PASSES (`0.000 <= 0.000625`)**!
  - Bounded 3-token `[760, 3841, 13477]`: pos 0 bit-exact, pos 1–2 `max_abs 0.1169 / 0.1335`, exact top-5 order 3/3 across all three configurations (`A` precision-preserving fast `2.75 s/tok`, `B` 009I.2B.4 hybrid `2.75 s/tok`, `C` reference-compatible `45.56 s/tok`).
  - Verified public 27B guard still active (`GUARD_EXC=-2081 SELECTED=none`). Ready to commit Milestone R001.5 and proceed to Milestone R001.6 (Behavioral Significance).

## 2026-12-03 — Milestone R001.6 Complete (Behavioral Significance)
- Committed R001.5 at `0e177d9db20956f5ff673634edfc2b826754c81a`.
- Predeclared 5-prompt suite (`prompt_suite.json`) and evaluated all 5 prompts on Qwen3.5-0.8B (`llama.cpp`, `precision-preserving`, `reference-compatible`) plus bounded 3-prompt objective suite on Qwen3.8-27B (`llama.cpp`, `precision-preserving fast`, `009I.2B.4 native hybrid`) (`r001_6_results.json`).
- Confirmed H6: 100% exact greedy token-ID match and identical objective scores on 4/4 chat prompts (0.8B) and 3/3 objective prompts (27B: `"Paris"`, `"1591"`, `s[::-1]`), with branching only on the low-margin 45-token open-ended continuation (`p5`, 0.8B). Ready to commit R001.6, then run final broad unittest discovery and archive integrity verification before finalizing `REPORT.md`.

## 2026-12-04 — Final Regression Verification & Archive Completion
- Committed R001.6 at `c6265efa1be19533a419c84d3395228319094070`.
- Verified historical archive integrity (`archive-integrity.json`): **788/788** pre-existing files under `experiments/` match starting commit `b5e57b5c5318a06d4f6043dc75f5ee3031042860` byte-for-byte (`0` mismatches, `0` missing, `git diff --exit-code` = `0`, digest `0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`).
- Executed broad unittest discovery (`python3 -m unittest discover -s tests -p 'test_*.py' -v`) in isolated worktree (with read-only symlinks in ignored `build/` for `models/` and `scratch-009g3/`): **217 tests in `1,435.775 s` — `OK (skipped=1)`**, with the single skipped test (`test_11_q8_gemv_matches_pinned_ggml`) subsequently verified passing (`12/12 OK` in `65.701 s`) after building `build/libggml_q8_gemv_driver.dylib`. Total verified: **217/217 passing, 0 failures, 0 errors**.
- Finalized `REPORT.md` and `CHECKPOINT.md`. Main engineering tree (`/Users/<user>/dev/FORTHBrain`) remains untouched with untracked recovery drafts preserved. Branch `research/numerical-fidelity-r001` is unmerged and unpushed per policy.
