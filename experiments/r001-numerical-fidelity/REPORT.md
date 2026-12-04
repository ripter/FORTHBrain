# Experiment R001 — Numerical Fidelity, Precision and Reference Compatibility

- **Starting commit:** `b5e57b5c5318a06d4f6043dc75f5ee3031042860`
- **Research branch / worktree:** `research/numerical-fidelity-r001` (`/Users/<user>/dev/FORTHBrain-r001`; main engineering tree untouched and untracked recovery drafts preserved)
- **Final commit:** recorded in the final completion message (this archive commit)
- **Model assistant used:** Gemini 4 Neon (`openrouter`, `google/gemini-4-neon`); no Claude or Anthropic model or subagent was used
- **Small Reference Brain:** `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
- **Primary Target Brain:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Independent execution reference:** CPU-only `llama.cpp` revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (1 thread, `n_batch=1`, F32 K/V, flash attention disabled)
- **Platform:** Apple M3 Max (16 CPU, 128 GiB RAM), macOS 27.2.1 (arm64), Gforth 1.0.2 arm64, Python 3.14.8, NumPy 2.5.3
- **Development duration:** approximately 2 hours 40 minutes (`2026-12-03T23:15Z`–`2026-12-04T01:55Z`, including full 0.8B/27B evaluations and broad regression suite)

---

## Executive Summary

Experiment R001 investigated FORTHBrain's numerical fidelity, floating-point accuracy, quantization sensitivity, and compatibility with pinned CPU `llama.cpp` across all six research milestones (**R001.1–R001.6**). The central scientific conclusions are:

1. **FORTHBrain's default precision-preserving binary64 kernels are mathematically superior to pinned GGML on every tested operation family (`R001.1`).** Against an independent exact rational (`Fraction`) and 60-digit `Decimal` (~200-bit) oracle on synthetic and real Qwen3.8-27B inputs, FORTHBrain's defaults (`rms-norm-f32`, `bf16-act-preserve`, `gemv-q8_0-q8_0-scalar`, `ssm-delta-f32`, `silu-mul-f32`, `dot-f32`) achieve **`1.96x–43,300x` lower local RMSE** than pinned GGML (`fe14cad5`). Even on the two historical Stage-D trigger blocks (`blk 17` Layer 30 token 4 and `blk 81` Layer 62 token 7), the 60-digit exact oracle lands on **FORTHBrain's** side of the binary16 midpoint (`0x1d4f` and `0x277d`), not GGML's (`0x1d50` and `0x277c`).
2. **Stage C and Stage D are resolved with 48/48 bit-identical outputs (`0.000e+00`) in pure portable Forth (`R001.2`).** Controlled causal substitutions corrected 009I.2A.2's single-op attribution: replacing `op-ssm-delta` alone does not clear Stage D because upstream 1-ULP differences in `ssm-conv` (unfused FP32 + ARM64 NEON polynomial `ggml_v_silu`), `ssm-l2`, `ssm-sigmoid/gate`, and non-exact `rms-norm-f32-ggml` also cross the same binary16 midpoints. Implementing selectable portable Forth GGML-matched contracts (`q35m-use-reference-compatible`) makes **48 of 48 token-layer outputs across 27B Layers `0, 3, 30, 31, 62, 63` 100% bit-identical (`0.000e+00`)** to pinned `llama-capture-qwen35`, passing every unchanged Stage-C and Stage-D bound.
3. **Quantization-boundary flips are an expected mathematical consequence of comparing distinct valid contracts, not a FORTHBrain defect (`R001.3`).** Controlled single-block substitutions verified the analytical scaling law `RMSE_scale / RMSE_lane ≈ |Δd/d| · ||q_blk||_2` (`0.115–0.183` empirical vs `0.122–0.184` theoretical), confirmed `>100x` `ssm_norm` amplification across all 48/48 heads of Layers 30 and 62 (median `900x` / `517x`), and **refuted H3 (`exact_stored_scale` Q8_0 quantizer)** as a valuable negative result: coupling `qs` to `fp16(d)` degrades `1e-6` perturbation stability up to `7.4x` by converting scale-only flips into extra int8 lane flips.
4. **F03 (0.8B 19-position discrepancy) is completely explained and causally closed (`R001.4`).** Adding portable `gemv-f16-f32-ggml` (`src/f16.fs`, matching ARM64 `ggml_vec_dot_f16_f32` 64-element chunked 16-lane FP32 FMA) makes **position 0 across all 24 layers and 248,320 logits 100% bit-identical (`0.000000e+00`)** to `llama_cap19` and reduces peak `max_abs` from `0.8201` to `0.5106`. Layer-by-layer tracing and 60-digit Decimal verification prove the remaining `0.0106` overshoot at position 10 originates from **Apple macOS `libm` `expf` being 1 ULP wrong** vs exact IEEE rounding (`L1 t2 h5`, `L21 t1 h15`). A diagnostic-only substitution of host `libm` `expf` (kept strictly outside `src/`) makes **positions 0–9 (10/19, 2.48M logits) 100% bit-identical** and **19/19 PASS every unchanged F03 criterion** (`max_abs 0.2673 <= 0.5`, `max_rel 0.0111 <= 0.03`, `min_cos 0.999814 >= 0.9995`, `Top-1 19/19`, `Top-5 19/19`).
5. **Complete 64-layer Qwen3.8-27B single-token execution achieves 100% bit-identity (`0.000000e+00`) and passes Frozen Gate E (`R001.5`).** Adding selectable `op-sigmoid-mul` (`sigmoid-mul-f32-ggml`, closing a Layer-11 `3.05e-4` divergence) makes **all 64 layers, all 5,120 final hidden floats, and all 248,320 full-vocabulary logits 100% bit-identical (`0.000000e+00`)** to pinned `llama.cpp` on token `760` pos 0, passing both **Frozen Gate E** (`worst_rel = 0.0000 <= 0.04/0.05`) and the prospective **009I.2B.3A TV budget** (`TV = 0.0000 <= 0.000625`). Multi-token `[760, 3841, 13477]` matches exact top-5 order 3/3 across all configurations while confirming H5 at `pos >= 1` (`max_abs 0.117–0.134`). The public 27B experimental guard remains active (`GUARD_EXC=-2081`).
6. **Behavioral impact is concentrated solely at low-margin decision points (`R001.6`).** On a predeclared 5-prompt suite (0.8B) and 3-prompt objective suite (27B), precision-preserving, reference-compatible, and pinned `llama.cpp` produced **100% identical greedy token IDs and objective scores** on 4/4 chat prompts (0.8B) and 3/3 objective prompts (27B: `"Paris"`, `"1591"`, `s[::-1]`), branching only on the 45-token open-ended technical continuation (`p5`, 0.8B).

---

## Direct Answers to the Final Research Questions (Section 16)

### 1. Which existing FORTHBrain numerical implementations are mathematically more accurate than pinned reference operations?
**Every single evaluated precision-preserving FORTHBrain kernel** (full evidence in `r001_1_oracle/r001_1_results.json` and `r001_1_oracle/summary.md`):
- **`bf16-act-preserve` (`gemv-bf16-f32` / `fused2`)**: `1.33e-8` RMSE (`0 ULP`, `100%` exact RNE) vs `5.76e-4` RMSE (`43,300x` worse) for pinned GGML `ggml_mul_mat(BF16)` on 27B `blk.3.attn_q`.
- **`gemv-q8_0-q8_0-scalar` (Regime B)**: `3.45e-9` RMSE (`0 ULP`, `100%` exact RNE) vs `3.70e-8` RMSE (`246 ULP`, `14.1%` exact RNE, `10.7x` worse) for pinned GGML repacked `q8_0_4x8`.
- **`rms-norm-f32`**: `100%` exact RNE (`0 ULP`) on 27B `attn_norm` (`n=5120`), and `2.84x` lower RMSE (`1.28e-8` vs `3.62e-8`) on small-norm `ssm_norm` (`n=128`).
- **`ssm-delta-f32` / `ssm-delta-f32-native`**: `2.35x` lower output RMSE than pinned GGML `ggml_gated_delta_net` on both real 27B Layer 30 token 4 (`1.27e-11` vs `2.99e-11`) and Layer 62 token 7 (`7.85e-11` vs `1.85e-10`).
- **`silu-mul-f32` & binary64 gated norm**: `100%` exact RNE (`0 ULP`) on SwiGLU vs `51.2%` (`3 ULP`, `1.96x` worse RMSE) for GGML's ARM64 NEON polynomial `ggml_v_expf`; `2.20x` lower RMSE on gated recurrent normalization.
- **`dot-f32`**: `0 ULP` exact RNE on `n=5120` Gaussian and `n=128` catastrophic cancellation vs `53 ULP` (`5.03e-5`) and `11 ULP` for GGML's 16-way NEON FP32 FMA `ggml_vec_dot_f32`.

### 2. Which differences are caused by activation quantization versus arithmetic rounding?
- **BF16 projections**: Activation truncation (`F32 -> BF16`) contributes `rmse 5.76e-4` (`max_abs 1.68e-3` on first 128 rows of `blk.3.attn_q`), which is **`43,300x` larger** than binary64 arithmetic rounding (`1.33e-8`).
- **Q8_0 projections**: Activation quantization (`F32 -> Q8_0`) contributes `rmse 1.173e-3` (`norm_l2 0.854%` on `blk.30.ssm_out`), which is **`30,000x–340,000x` larger** than block accumulation rounding (`3.45e-9` binary64 vs `3.70e-8` FP32 FMA).
- **Cross-implementation divergence amplification**: Tiny `1e-10–1e-6` arithmetic rounding differences only become macroscopic (`1e-3–1e-1`) when amplified by normalization (`162x–999x` in `ssm_norm`) across discrete Q8_0 quantization boundaries (binary16 scale midpoints and int8 half-integers), which happen at rate `~2000σ` per block (`R001.3`).

### 3. Can the remaining Stage-D discrepancies be resolved?
**Yes — resolved completely under unchanged acceptance criteria (`2e-3` abs, `1e-3` rel, `0.9999` cos).** Under portable `q35m-use-reference-compatible`, all 6 actual 27B layers (`0, 3, 30, 31, 62, 63`, 8 scored tokens each) achieve **`0.000e+00` max_abs (48/48 bit-identical outputs)**, `24/24` bit-identical `conv_silu` outputs, and recurrent state within `5.96e-8` (`<= 5e-3`).

### 4. Can F03 be resolved?
**Causally resolved and strictly bounded; pure portable Forth clears 18/19 positions (`pos 0` 24-layer bit-identical, peak `0.5106` at pos 10), while a diagnostic-only host `libm expf` substitution achieves 10/19 bit-identical positions and 19/19 PASS on all unchanged F03 criteria (`max_abs 0.2673 <= 0.5`, `max_rel 0.0111 <= 0.03`, `min_cos 0.999814 >= 0.9995`, `Top-1 19/19`, `Top-5 19/19`).** The sole remaining `0.0106` overshoot in pure portable Forth is proven to stem from Apple macOS `libm` `expf` being 1 ULP *less accurate* than FORTHBrain's IEEE correctly-rounded `fexp >f32`. No C `libm` shim is added to `src/`.

### 5. Can the original complete-model numerical gates be satisfied?
- **Single-token (`760`, pos 0) Frozen Gate E: YES — PASSED with `0.000000e+00` error (100% byte-identical on all 5,120 final hidden floats and all 248,320 full-vocabulary logits across 64 layers) under `C_r001_reference_compatible`.** The prospective 009I.2B.3A TV budget (`<= 0.000625`) also passes (`TV = 0.000000`).
- **Multi-token (`pos >= 1`): NO under Frozen Gate E's worst-elementwise-relative criterion**, because at `pos >= 1` host `libm` `expf` 1-ULP discrepancies across 2,304 recurrent heads and binary64 multi-token RoPE/attention trigger discrete Q8_0 flips across 64 layers (`max_abs 0.117–0.134`, `worst_rel 141–1,620` on near-zero logits, while top-5 order matches 3/3 and `normL2` stays `0.0055–0.0059`). This independently confirms the 009I.2B.3A metric-review conclusion that `max_abs + normalized L2 + TV/KL/margins` are the sound multi-token metrics, while worst-elementwise-relative is only appropriate when bit-exactness is maintained.

### 6. What numerical configurations should FORTHBrain expose to users?
Three explicit, state-validated profiles (details in `integration-recommendations.md`):
1. **`precision-preserving` (default)**: Binary64 math + `bf16-act-preserve` + fast native kernels where available — mathematically closest to exact ground truth and fastest (`2.75 s/token` on 27B).
2. **`reference-compatible` (`q35m-use-reference-compatible`, opt-in)**: Portable GGML-matched execution contract — bit-identical to pinned `llama.cpp` across 27B Stage C/D (48/48) and 64-layer single-token logits (Frozen Gate E PASS).
3. **`fast-hybrid` (opt-in)**: Native ARM64 kernels + `bf16-act-reference` + `rms-norm-f32-ggml-exact` (`2.75 s/token` on 27B, matching 009I.2B.4 throughput with reduced BF16 activation delta).

### 7. What are the performance consequences of those configurations?
- **Isolated DeltaNet (`8` tokens, 27B `48x128x128`)**: `76.7 ms` (`ssm-delta-f32`) vs `101 ms` (`ssm-delta-f32-ggml`, `1.31x` portable cost).
- **Isolated SSM Conv (`8` tokens, 27B `10240 ch`)**: `2.8 ms` (`ssm-conv-f32`) vs `10.9 ms` (`ssm-conv-f32-ggml`, `3.9x` portable cost, `+1 ms/token`).
- **Portable 27B block (`8` tokens)**: `~5.15 s` (baseline) vs `~6.07 s` (full reference-compatible, `1.18x`).
- **Complete 64-layer 27B step (`1` token)**: **`2.75 s/token`** (`A_precision_preserving_fast` and `B_009i2b4_native_hybrid`) vs **`45.56 s/token`** (`C_r001_reference_compatible`, `16.5x` slower solely due to portable scalar `gemv-q8_0-q8_0-ggml` vs native `gemv-q8_0-q8_0-forth-fused2`).

### 8. Is there evidence that numerical differences materially affect model behavior?
On the bounded predeclared suite (`R001.6`), **no material difference was observed on high-margin or objective tasks**: 4/4 0.8B chat/objective prompts and 3/3 27B objective prompts (`Paris`, `1591`, `s[::-1]`) produced **100% token-for-token identical greedy outputs and identical objective accuracy** across precision-preserving, reference-compatible, and pinned `llama.cpp`. Branching occurred only on a low-margin open-ended technical continuation (`p5`, 0.8B), where all three modes produced coherent continuations. Larger statistically powered benchmarks remain future work (`R002`).

### 9. Which changes should be integrated into the main engineering branch?
- **Integrate:** All selectable portable reference-compatible operations (`src/nn-ops.fs`, `src/f16.fs`, `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/qwen35-model.fs`), `op-silu-mul` / `op-sigmoid-mul` dispatch wiring, expanded state-validity signatures (`q35-sig`, `q35r-sig`, `q35m-sig`), `q35m-use-reference-compatible`, and the new test suite (`tests/r001-2-state-validity.fs`, `tests/test_r001_2_deltanet_contracts.py`).
- **Do NOT integrate:** No C `libm` `expf` shim, no `exact_stored_scale` / `mse_optimal_scale` Q8_0 quantizer, no in-place modification of `rms-norm-f32-ggml`, and no removal of the public 27B experimental guard.

### 10. Which claims remain unresolved or require additional evidence?
See `remaining-questions.md`: multi-token FP32 RoPE/attention impact vs host `libm` `expf`, native ARM64 NEON acceleration for `gemv-q8_0-q8_0-ggml`, long-context (`512–4096` token) recurrent state drift, statistically powered behavioral benchmarks, and non-`qwen35` / K-quant formats.

---

## Implemented Operations & State-Validity Coverage

| File | New Selectable Portable Words | Deferred Boundary | Default Preserved | State Signature |
|---|---|---|---|---|
| `src/nn-ops.fs` | `rms-norm-f32-ggml-exact`, `ggml-v-expf`, `silu-f32-ggml`, `silu-mul-f32-ggml`, `sigmoid-mul-f32`, `sigmoid-mul-f32-ggml` | `op-rmsnorm`, `op-silu-mul`, `op-sigmoid-mul` | `rms-norm-f32`, `silu-mul-f32`, `sigmoid-mul-f32` | `q35-sig`, `q35r-sig`, `q35m-sig` |
| `src/f16.fs` | `dot-f16-chunk-ggml`, `dot-f16-f32-ggml`, `gemv-f16-f32-ggml` | `op-dot-f16`, `op-matvec-f16` | `dot-f16-f32`, `gemv-f16-f32` | `q35-sig`, `q35r-sig`, `q35m-sig` |
| `src/qwen35-recurrent.fs` | `dot-f32-ggml-neon16`, `ssm-delta-f32-ggml`, `ssm-conv-f32-ggml`, `ssm-l2-f32-ggml`, `ssm-sigmoid-f32-ggml`, `ssm-gate-f32-ggml` | `op-ssm-delta`, `op-ssm-conv`, `op-ssm-l2`, `op-ssm-sigmoid`, `op-ssm-gate` | `ssm-delta-f32`, `ssm-conv-f32`, `ssm-l2-f32`, `ssm-sigmoid-f32`, `ssm-gate-f32` | `q35r-sig` (15 cells), `q35m-sig` (22 cells) |
| `src/qwen35-block.fs` | Dispatches FFN through `op-silu-mul` and attention gating through `op-sigmoid-mul` | `op-silu-mul`, `op-sigmoid-mul` | Bit-identical default | `q35-sig` (10 cells) |
| `src/qwen35-model.fs` | `q35m-use-*-ggml`, `q35m-use-*-portable`, `q35m-use-reference-compatible` | All above | Portable binary64 default | `q35m-sig` (22 cells) |

---

## Regression & Archive Integrity

- **Historical archive integrity (`archive-integrity.json`):** All **788** tracked pre-existing files under `experiments/` match starting commit `b5e57b5c5318a06d4f6043dc75f5ee3031042860` byte-for-byte (`0` mismatches, `0` missing, `git diff --exit-code` = `0`, combined SHA-256 `0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`).
- **Public 27B guard:** Verified active (`GUARD_EXC=-2081 SELECTED=none`).
- **Focused suites:** `test_r001_2_deltanet_contracts.py` (4/4), `test_qwen_recurrent_009f.py` (11/11), `test_qwen_ssm_009h1.py` (8/8), `test_qwen_full_attention_009e.py` (12/12 including `test_11_q8_gemv_matches_pinned_ggml` after building `libggml_q8_gemv_driver.dylib`) — all passing.
- **Broad unittest discovery (`python3 -m unittest discover -s tests -p 'test_*.py' -v`):** **217 tests run in `1,435.775 s` — `OK` (`216` passed, `1` skipped `test_11_q8_gemv_matches_pinned_ggml` prior to building `libggml_q8_gemv_driver.dylib`, `0` failures, `0` errors)**; focused `test_qwen_full_attention_009e.py` then verified `test_11` passing (`12/12` in `65.701 s`), giving **217/217 verified passing** (213 pre-existing baseline + 4 new R001 tests).

---

## Archive Index

- [research-plan.md](research-plan.md)
- [CHECKPOINT.md](CHECKPOINT.md)
- [environment.json](environment.json)
- [hypotheses.md](hypotheses.md)
- [investigation-log.md](investigation-log.md)
- [findings.md](findings.md)
- [claim-verification-matrix.md](claim-verification-matrix.md)
- [remaining-questions.md](remaining-questions.md)
- [integration-recommendations.md](integration-recommendations.md)
- [next-research-experiment.md](next-research-experiment.md)
- [archive-integrity.json](archive-integrity.json)
- [r001_1_oracle/](r001_1_oracle/) — Independent Fraction/60-digit Decimal oracle, pinned GGML & Forth harnesses, `r001_1_results.json`, `summary.md`
- [r001_2_deltanet/](r001_2_deltanet/) — Stage-C/D verification, isolated DeltaNet comparison, `r001_2_results.json`, `summary.md`
- [r001_3_quant_sensitivity/](r001_3_quant_sensitivity/) — Controlled scale/lane substitutions, flip-rate audit, H3 refutation, `r001_3_results.json`, `summary.md`
- [r001_4_f03/](r001_4_f03/) — 0.8B 19-position F03 evaluation and `libm expf` causal proof, `r001_4_results.json`, `summary.md`
- [r001_5_27b_fidelity/](r001_5_27b_fidelity/) — Complete 64-layer Qwen3.8-27B single-token & 3-token evaluation, `r001_5_results.json`, `summary.md`
- [r001_6_behavioral/](r001_6_behavioral/) — Predeclared 5-prompt (0.8B) & 3-prompt (27B) behavioral suite, `r001_6_results.json`, `summary.md`
