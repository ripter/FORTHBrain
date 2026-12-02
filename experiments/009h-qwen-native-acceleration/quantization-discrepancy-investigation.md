# Extended Numerical Discrepancy Investigation (Experiment 009H)

## Background

Experiment 009G.3 evaluated the 19-position teacher-forced chat sequence (`13` prompt tokens + `6` greedy continuation tokens: `248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271, 9419, 0, 2500, 628, 353, 1438`) against pinned `llama.cpp` (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`) and observed:

- Top-1 teacher-forced agreement: `19/19` exact.
- Relative logit error: `<= 0.0294` at all 19 positions (within `0.03`).
- Positions `0..4` met all `009G.2` bounds (`max_abs <= 0.257`, `cos >= 0.999946`).
- Extended positions breached `max_abs <= 0.5` at positions `6, 9, 10` (`max = 0.8201`) and `cosine >= 0.9995` at positions `6, 8, 10` (`min = 0.998079`).

Experiment 009H treated 009G.3's activation-quantization sensitivity explanation as a hypothesis to test directly rather than an assumed conclusion.

## Bounded Empirical Investigation

### 1. Native vs Portable vs Pinned GGML Activation Quantization on Identical Inputs

All `19`-token `cb_eval` FP32 activations entering Q8_0 projections across all 24 layers (`attn_norm-0..23`, `attn_post_norm-0..23`, and `ffn_swiglu-0..23`: **`2,568,192` real FP32 elements = `80,256` Q8_0 blocks**) were replayed identically through:

1. Portable Forth `quantize-f32>q8_0-scalar` (`src/quantize.fs`),
2. Native ARM64 NEON `quantize-f32>q8_0-forth-neon` (`src/arm64/generate-quantize.fs`),
3. Pinned GGML ARM64 `quantize_row_q8_0` (`ggml/src/ggml-cpu/arch/arm/quants.c`, invoked by `ggml_mul_mat`),
4. Pinned GGML generic `ggml_quantize_chunk(GGML_TYPE_Q8_0, ...)` (`f16q8-check q8`, which calls scalar `quantize_row_q8_0_ref`).

| Comparison across `80,256` real Q8_0 blocks (`2,568,192` elements) | `fp16(d)` Scale Differences | `int8 qs[0..31]` Byte Differences |
|---|---:|---:|
| Portable Forth vs Native ARM64 NEON | **0** | **0** |
| Native ARM64 NEON vs ARM64 GGML `quantize_row_q8_0` (`ggml_mul_mat`) | **0** | **0** |
| Portable Forth vs ARM64 GGML `quantize_row_q8_0` (`ggml_mul_mat`) | **0** | **0** |
| Any of the above vs generic `ggml_quantize_chunk` (`roundf`) | **0** | **1** (`blk=28051, lane=3`, `x*inv_d = -24.50000000`: IEEE round-to-even `-24` vs `roundf` `-25`) |

**Finding 1:** On identical FP32 inputs, portable Forth, native ARM64 NEON, and `llama.cpp`'s actual ARM64 `ggml_mul_mat` Q8_0 quantizer produce **100% bit-identical scales and quantized bytes (`0` differences across `2,568,192` elements)**. The quantizer itself is not a source of divergence when given identical inputs.

### 2. Earliest Differing Numerical Operation (Token 0, Layer 0)

Comparing every intermediate tensor inside Layer 0 at Token 0 (`248045`) against `llama.cpp`'s `cb_eval` captures:

| Layer 0 Sub-Operation | Tensor Width | Portable vs `llama.cpp` `max_abs` | Non-Identical Elements | Native (`v.2d`) vs `llama.cpp` `max_abs` | Non-Identical Elements |
|---|---:|---:|---:|---:|---:|
| `q35m-embedding` (`model.input_embed`) | 1024 | **0.0** | **0** | **0.0** | **0** |
| `rms-norm-f32` (`attn_norm-0`) | 1024 | `4.768e-7` | `445` | `4.768e-7` | `445` |
| `attn_qkv` (`Q8_0` GEMV) | 6144 | `1.907e-6` | `4304` | `2.861e-6` | `4789` |
| `attn_gate` (`FP16` GEMV) | 2048 | `4.768e-7` | `1496` | `4.768e-7` | `1496` |
| `ssm_conv1d` + SiLU | 6144 | `4.768e-7` | `4572` | `5.960e-7` | `4908` |
| `q35r-delta` (DeltaNet state step) | 2048 | `1.397e-9` | `1744` | `1.164e-9` | `1819` |
| `ssm_norm` * SiLU(`z`) | 2048 | `3.576e-7` | `1799` | `2.384e-7` | `1833` |
| `ssm_out` (`FP16` GEMV) | 1024 | `1.863e-8` | `879` | `1.863e-8` | `900` |
| `post_attention_norm` | 1024 | `9.537e-7` | `873` | `9.537e-7` | `891` |
| `ffn_swiglu` | 3584 | `2.384e-7` | `3054` | `2.384e-7` | `3191` |
| `l_out-0` (Layer 0 output) | 1024 | `5.960e-8` | `840` | `4.470e-8` | `878` |

**Finding 2:** The **very first non-zero numerical difference** occurs at `blk.0.attn_norm` (`RMSNorm`), before any matrix multiplication: FORTHBrain computes `(x[i] * inv_rms) * w[i]` on the binary64 FP stack and rounds once to binary32 at `sf!`, whereas `llama.cpp` executes `GGML_OP_RMS_NORM` and `GGML_OP_MUL` as two separate FP32 graph nodes (`float32(float32(x[i] * inv_rms_f32) * w[i])`), producing `1-ULP` (`<= 4.77e-7`) differences on `445/1024` lanes.

### 3. Accumulation Order Differences (Q8_0 and FP16 vs Pinned GGML)

- **Q8_0 GEMV:** Portable Forth sums all 32 `int8 * int8` products per block to a single exact integer, scales by `(double)d_w * (double)d_x`, and sums sequentially in binary64. Pinned GGML (`arch/arm/quants.c:ggml_vec_dot_q8_0_q8_0` for `nrc=1`, and `SMMLA` `vmmlaq_s32` for `nrc=2` batch prefill) and FORTHBrain's native `gemv-q8_0-q8_0-forth-fused2` both convert the 4 `sdot` int32 lanes per block to `float32x4_t` and accumulate across even/odd block pairs in FP32 (`sumv0`, `sumv1`), which makes `gemv-q8_0-q8_0-forth-fused2` **closer** to pinned GGML (`2.98e-8 .. 1.19e-7`) than portable Forth (`4.47e-8 .. 2.38e-7`) on identical quantized inputs.
- **FP16 GEMV:** Pinned GGML (`vec.cpp:ggml_vec_dot_f16_f32`) decodes 64-element chunks to a stack buffer `float tx[64]`, computes 64-element 4-vector FP32 FMA dots, and sums those chunk scalars into `double sumf`. Portable Forth and FORTHBrain's final native `v.2d` kernels accumulate every product in IEEE binary64 (`0.0` difference between native `v.2d` and portable Forth; `<= 1.91e-6` vs GGML).

### 4. Exact Earliest Differing Quantization Decision and Why Position 10 Spikes

Tracing every `attn_norm` Q8_0 quantization across all 19 tokens and 24 layers revealed the exact discrete trigger of the position-10 (`271`, `"\n\n"`) spike:

- At **Token 9 (`248068`, `<|think|>`), Layer 0, `blk.0.attn_norm`, Block 21, Element 672** (where the input embedding `embed[9]` is still **100% bit-identical**):
  - `llama.cpp` `attn_norm[672] = 0.6781758666` vs FORTHBrain `attn_norm[672] = 0.6781759262` (`|diff| = 5.96e-8` = **1 FP32 ULP** from `RMSNorm`!).
  - Element `672` is the block `amax` of Block 21, and `0.6781759 / 127` sits directly on a **binary16 (`fp16`) rounding midpoint**, flipping Block 21's stored `fp16` scale `d` by **1 binary16 ULP** at Layer 0!
  - That Layer-0 `fp16(d)` flip alters `blk.0.attn_qkv` at Token 9 by `~2e-4`, which enters Layer 0's **3-tap causal convolution history and `[128x128]` DeltaNet state**, causing **Token 10** (the immediately following token!) to start **Layer 0** already at `2.263e-4` difference (compared to `6.71e-8` at Token 4!).
  - Across Layers `1..23`, upstream FP32 differences flip `467` `int8` `qs` values in Layer 1 up to `~12,600` `int8` `qs` values in Layer 23 (across all 19 tokens). At Token 10, Full-Attention Layer 23 amplifies `L22`'s `4.43e-2` (portable) / `5.56e-2` (native) difference to `0.2047` (portable) / **`0.0955` (native — 2.14x smaller!)**.

### 5. Isolated Block Replay Proof

Replaying `llama.cpp`'s captured FP32 block inputs (`l_out-6`, `l_out-18`, `l_out-22`) directly through FORTHBrain's full-attention blocks across all 19 tokens (eliminating upstream accumulated drift):

| Replayed Block | Mode | All-19-Token `max_abs` | Position-10 `max_abs` |
|---:|---|---:|---:|
| Block 7 (`Q8_0`) | Portable / Native | `1.27e-5` / `1.27e-5` | `3.73e-8` / `4.47e-8` |
| Block 19 (`Q8_0`) | Portable / Native | `2.82e-3` / `2.82e-3` | `1.19e-7` / `1.19e-7` |
| Block 23 (`FP16` + `Q8_0`) | Portable / Native | `5.36e-3` / `5.36e-3` | **`1.79e-4` / `1.79e-4`** |

When fed identical upstream hidden states, Layer 23 at Position 10 agrees with `llama.cpp` to **`1.79e-4`**. This **conclusively confirms** that the late-position discrepancy is chaotic amplification of `1-ULP` upstream rounding differences crossing discrete `Q8_0` `fp16(d)` and `int8(qs)` quantization thresholds — not a block, RoPE, attention, or hybrid-state defect.

### 6. Impact of Native Execution on Complete-Model Agreement

| Configuration (19-token teacher-forced suite) | Top-1 | Max Rel (`<=0.03`) | Max Abs | Positions `> 0.5` | Min Cosine | Positions `< 0.9995` |
|---|---|---:|---:|---|---:|---|
| A. Portable | `19/19` | `0.0294` | `0.8201` | `[6, 9, 10]` | `0.998079` | `[6, 8, 10]` |
| B. Native `Q8_0` + Portable `FP16` | `19/19` | `0.0289` | **`0.7106`** | `[6, 7, 9, 10]` | **`0.998404`** | **`[6, 10]`** |
| C. Native `Q8_0` + Native `FP16` (1w) | `19/19` | `0.0289` | **`0.7106`** | `[6, 7, 9, 10]` | **`0.998404`** | **`[6, 10]`** |
| D. Native `Q8_0` + Native `FP16` (4w) | `19/19` | `0.0289` | **`0.7106`** | `[6, 7, 9, 10]` | **`0.998404`** | **`[6, 10]`** |

Native execution **reduces peak 19-position absolute logit error by 13.4%** (`0.8201 -> 0.7106`), **improves minimum cosine similarity** (`0.998079 -> 0.998404`, resolving position 8's cosine breach), preserves `19/19` top-1 agreement and `6/6` greedy generation agreement, and meets **every** `009G.2` 5-token bound (`max_abs <= 0.0418 <= 0.05`, `min_cos = 0.999564 >= 0.9995`). Because FORTHBrain intentionally uses single-rounding binary64 scalar/elementwise norms rather than emulating GGML's two-node intermediate FP32 roundings, `> 0.5` absolute error at chaotically sensitive late positions (`6, 7, 9, 10`) remains an inherent property of discrete Q8_0 activation quantization and is preserved explicitly without relaxing any acceptance bound.
