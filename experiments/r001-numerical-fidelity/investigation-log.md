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
