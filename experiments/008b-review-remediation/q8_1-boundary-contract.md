# Q8_1 Numerical Representability Contract (Experiment 008B Remediation)

## 1. Root Cause of the Experiment 008A Overflow Finding (F03)

A `block_q8_1` record occupies 36 bytes:
- `d`: IEEE binary16 scale (`offset 0..1`)
- `s`: IEEE binary16 weighted sum (`offset 2..3`)
- `qs[32]`: 32 signed 8-bit integers in `[-127, 127]` (`offset 4..35`)

Following GGML's `quantize_row_q8_1` arithmetic:
1. `amax = max_{j=0..31} |x_j|`
2. `d_f32 = float32(amax / 127.0f)`
3. `inv_d = (d_f32 != 0.0f) ? float32(1.0f / d_f32) : 0.0f`
4. `qs[j] = clamp(round_to_nearest_even(float32(x_j * inv_d)), -127, 127)`
5. `qsum = sum_{j=0..31} qs[j]` (exact integer in `[-4064, +4064]`)
6. `s_f32 = float32(d_f32 * float32(qsum))`
7. Stored headers: `d = fp16(d_f32)`, `s = fp16(s_f32)`

### Why finite `2048.0` produced `NaN`

For a 32-element finite vector filled with `2048.0`:
- `amax = 2048.0`, `d_f32 = 2048.0 / 127.0 ≈ 16.125984`, `fp16(d_f32) = 0x4c08 (16.125)` — **finite**.
- Every `qs[j] = 127`, so `qsum = 32 * 127 = 4064`.
- `s_f32 = (2048.0 / 127.0) * 4064.0 = 65536.0`.
- The largest finite IEEE binary16 value is `65504.0` (`0x7bff`), and round-to-nearest-even overflows to `+Inf` (`0x7c00`) starting at `|s_f32| >= 65520.0`.
- Thus `fp16(s_f32)` became `+Inf` (`0x7c00`).
- In `dot-q4_1-q8_1` (portable and native), the per-block term is `(d_w * d_x) * sum(q4_j * q8_j) + (m_w * s_x)`. When `m_w = 0.0` and `s_x = +Inf`, IEEE arithmetic evaluates `0.0 * (+Inf) = NaN`, poisoning the dot product.

### Why portable and native diverged on `NaN`

For `[NaN, 1.0, 1.0, ..., 1.0]`:
- Portable Forth `quantize-f32>q8_1-scalar` previously used Gforth's `fmax`, which follows `maxNum` semantics (`fmax(0.0, NaN) = 0.0`), silently hiding the `NaN` and producing `d = 0x2008 (8200), s = 0x4fc0 (20416)`.
- Native ARM64 NEON `quantize_f32_q8_1_forth_neon` uses IEEE-propagating `FMAX`/`FMAXV`, propagating `NaN` into `d = 0x7e00 (32256)` and `s = 0x7e00 (32256)`.

---

## 2. Precise Numerical Contract

### Representable Domain (Accepted — Exact GGML Stored-`s` Arithmetic Preserved)

An FP32 input buffer `src[0..n-1]` (with `n % 32 == 0`; `n == 0` is a valid no-op) is **representable** in `Q8_1` if and only if, for every 32-element block:
1. Every element `x_j` is finite IEEE binary32 (`(bits(x_j) & 0x7f800000) != 0x7f800000`).
2. The derived binary16 scale `hd = fp16(d_f32)` is finite (`(hd & 0x7c00) != 0x7c00`, i.e., `d_f32 < 65520.0`, approximately `amax < 8,321,040.0`).
3. The derived binary16 weighted sum `hs = fp16(s_f32)` is finite (`(hs & 0x7c00) != 0x7c00`, i.e., `|d_f32 * qsum| < 65520.0`).

- **Sufficient sign-independent per-element bound:** `|x_j| <= 2047.0` guarantees `|s_f32| <= 65504.0 < 65520.0` for all possible sign patterns (for uniform `x_j = v`, `|v| = 2047.0` yields `|s| = 65504.0 = 0x7bff/0xfbff`, `|v| = 2047.4` rounds to `65504.0` and is accepted, while `|v| = 2047.5` yields `|s_f32| = 65520.0` which overflows binary16 and is rejected).
- **Mixed-sign blocks with larger elements** (e.g., `16 × +3000.0, 16 × -3000.0`, or `[8.3e6, -8.3e6, 0...]`) remain **accepted** whenever both `fp16(d)` and `fp16(s)` are finite, preserving exact GGML quantization with zero silent clamping or distortion.

### Non-Representable Domain (Explicit Fail-Fast Rejection — No Silent Clamping)

Both portable (`src/quantize.fs`) and native ARM64 NEON (`src/arm64/generate-quantize.fs`, `src/arm64/bind-quantize.fs`) enforce identical status codes and Forth exceptions:

| Status Code | Forth Constant | Forth Exception Constant | Condition |
|---:|---|---|---|
| `0` | `Q8_1-OK` | *(none)* | All blocks representable; output bytes match GGML `quantize_row_q8_1` bit-for-bit |
| `1` | `Q8_1-ERR-NONFINITE` | `EX-Q8_1-NONFINITE` | Any FP32 input element is `NaN` or `±Inf` |
| `2` | `Q8_1-ERR-D-OVERFLOW` | `EX-Q8_1-D-OVERFLOW` | All inputs finite, but derived `fp16(d)` overflows to `+Inf` |
| `3` | `Q8_1-ERR-S-OVERFLOW` | `EX-Q8_1-S-OVERFLOW` | All inputs finite and `fp16(d)` finite, but derived `fp16(s)` overflows to `±Inf` |

- **Interfaces:**
  - Non-throwing status words: `quantize-f32>q8_1-scalar-checked ( src dst n -- status )` and `quantize-f32>q8_1-forth-neon-checked ( src dst n -- status )`.
  - Throwing standard words (used by `op-quant-q8_1` and model layers): `quantize-f32>q8_1-scalar ( src dst n -- )` and `quantize-f32>q8_1-forth-neon ( src dst n -- )`, both calling `?q8_1-status`.
  - Native C ABI: `int quantize_f32_q8_1_forth_neon(const float *src, void *dst, size_t n)` returns `0, 1, 2, 3`. On a single-block failure, `dst` is left untouched; on multi-block failures, `dst` contents are unspecified.
- **Downstream Q4_1 × Q8_1 dot products (`dot-q4_1-q8_1`, `dot_q4_1_q8_1_forth_neon`):** Because every Q8_1 block produced by the quantizer has finite `d` and finite `s`, finite Q4_1 weights can no longer trigger `0 * Inf = NaN` from Q8_1 `s` overflow. Hand-constructed raw blocks with non-finite FP16 fields continue to follow standard IEEE 754 arithmetic.
- **Note on Q8_0:** `block_q8_0` has no stored `s` field (`fp16(d)` only, finite for `amax < 8,321,040.0`). Callers must supply finite FP32 inputs within FP16 scale range; existing `test_opt_007a.py` Q8_0 C ABI tests remain completely unchanged.

---

## 3. Performance Overhead on Normal Supported Inputs

Measured on Apple M3 Max (ARM64 macOS), `K = 1536` (48 blocks, SmolLM2 `ffn_down` dimension), 15 samples × 20,000 iterations each, identical `N(0, 1)` FP32 buffer:

| Implementation | Median Latency (`K = 1536`) | IQR | Delta vs Pre-Remediation |
|---|---:|---:|---:|
| Pre-remediation `quantize_f32_q8_1_forth_neon` | `650.17 ns` | — | baseline |
| **Remediated `quantize_f32_q8_1_forth_neon` (checked)** | **`657.41 ns`** | `3.53 ns` | **`+7.24 ns` (`+1.11%`)** |
| Independent `quantize_q8_1_c_neon` (unchecked) | `623.41 ns` | `18.67 ns` | — |
| Independent `ggml_quant_q8_1` (unchecked) | `623.44 ns` | `9.05 ns` | — |

In `SmolLM2-135M`, only 3 of the 30 layers use Q4_1 `ffn_down` (`blk.0`, `blk.1`, `blk.10`), so the end-to-end overhead per token is approximately `3 × 7.24 ns ≈ 22 ns` (`< 0.001%` of a ~3.5 ms decode step).
