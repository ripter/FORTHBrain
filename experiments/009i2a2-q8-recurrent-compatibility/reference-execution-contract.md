# Pinned Reference Q8_0 Execution Contract

- **Reference:** `llama.cpp` revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
- **Build configuration:** `build/pinned-llama-build/CMakeCache.txt` (`GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_NATIVE=ON`, `HAVE_DOTPROD=1`, CPU 1 thread, `n_batch=1`).

## 1. Activation Quantization (`quantize_row_q8_0`)

Source: `build/pinned-ggml-source/ggml/src/ggml-cpu/arch/arm/quants.c:41-83`:

- Block size `QK8_0 = 32` elements (`34` bytes: `fp16 d` + `int8_t qs[32]`).
- `amax = max_{j=0..31} |x[j]|` in FP32.
- `d = amax / 127.0f` in FP32, stored as `GGML_CPU_FP32_TO_FP16(d)` (IEEE 754 binary16 round-to-nearest-even).
- `id = d ? 1.0f / d : 0.0f` in FP32.
- `qs[j] = vcvtnq_s32_f32(vmulq_n_f32(srcv[j], id))` (ARM64 round-to-nearest-even, clamped to `[-127, 127]`).

Comparison with FORTHBrain `quantize-f32>q8_0-scalar` (`src/quantize.fs:74-92`):
- **0 byte differences** across all tested actual 27B activations (`l30_t5_attn_norm`, `l30_t4_gated`, `l62_t7_gated`, `l62_t7_ffn_swiglu`).

## 2. Q8_0 x Q8_0 Matrix-Vector Multiplication

With `GGML_CPU_REPACK=ON` and `HAVE_DOTPROD=1`, `llama-capture-qwen35` repacks Q8_0 weights into `block_q8_0x4` and executes `ggml_gemv_q8_0_4x8_q8_0` (`build/pinned-ggml-source/ggml/src/ggml-cpu/arch/arm/repack.cpp:1829-1957`):

- Per block `b = 0..nb-1`:
  - Exact integer dot product `ret = sum_{j=0..31} w_qs[j] * x_qs[j]` via `vdotq_s32`.
  - Scale product in **FP32**: `scale = vcvt_f32_f16(ad) * vcvt_f32_f16(bd)`.
  - Accumulation in **FP32 FMA**: `acc = vfmaq_f32(acc, vcvtq_f32_s32(ret), scale)`.
- Non-repacked `ggml_vec_dot_q8_0_q8_0` (`arch/arm/quants.c:1355-1386`) instead uses two 4-lane FP32 accumulators (`sumv0`, `sumv1`) over 2-block pairs.

Comparison with FORTHBrain `gemv-q8_0-q8_0-scalar` (`src/quantize.fs:262-279`):
- FORTHBrain's default `dot-q8_0-q8_0` converts `sumi` and `d_w`, `d_x` to **binary64** and accumulates the entire row in **binary64**, rounding to binary32 once at row store (`y sf!`).
- On identical Q8_0 inputs, this produces a `~1e-6` (`2e-7` to `2.9e-6`) FP32 difference vs `ggml_gemv_q8_0_4x8_q8_0`.
