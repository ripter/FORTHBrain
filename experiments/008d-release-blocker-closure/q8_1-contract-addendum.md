# Q8_1 Numerical Contract Addendum — Ultra-Tiny Reciprocal-Overflow Regime (Experiment 008D)

## 1. Reproduction & Exact Root Cause of the Experiment 008C `float32(1e-37)` Discrepancy (F03)

Experiment 008C identified that for a 32-element finite FP32 block filled with `1e-37`, Experiment 008B's portable and native Q8_1 quantizers returned status `0` and emitted `d = 0x0000, s = 0x0000, qs = +127`, whereas pinned ARM64 GGML (`quantize_row_q8_1`) emitted `d = 0x0000, s = 0x8000 (-0.0), qs = -1`.

Direct inspection of `src/quantize.fs`, `src/arm64/generate-quantize.fs`, and pinned GGML `ggml/src/ggml-cpu/arch/arm/quants.c:85–125` established the exact first numerical divergence:

1. **Scale underflow to subnormal FP32:** `amax = 1e-37`, so `d = amax / 127.0f = 7.8740157e-40` (non-zero **subnormal** IEEE binary32, `< FLT_MIN = 1.175494e-38`).
2. **FP32 reciprocal overflow:** `id = 1.0f / d` exceeds `FLT_MAX = 3.4028235e38` and overflows IEEE binary32 to **`+Inf`**. Exact binary search over IEEE binary32 bit patterns establishes the exact threshold:
   - `amax <= 0x02fe0003` (`3.732195236e-37`, `d <= 2^-128 = 0x00200000`): `1.0f / d == +Inf`.
   - `amax >= 0x02fe0004` (`3.732195461e-37`, `d >= 0x00200001`): `1.0f / d` is **strictly finite** (`<= 3.402822047e+38`).
3. **First divergence (conversion and clamping):**
   - `x[j] * (+Inf)` yields `+Inf` (for `+1e-37`), `-Inf` (for `-1e-37`), and **`NaN`** (for `0.0` in mixed blocks!).
   - ARM64 `fcvtns` (`vcvtnq_s32_f32`) converts `+Inf -> INT32_MAX (0x7fffffff)`, `-Inf -> INT32_MIN (0x80000000)`, `NaN -> 0`.
   - **Pinned GGML (`quants.c:116–121`) does NOT clamp `vi`:** casting `0x7fffffff` directly to `int8_t` truncates to `-1` (`0xff`), casting `0x80000000` truncates to `0`, and summing `32 × 0x7fffffff` wraps 32-bit signed addition to `-32`, causing `d * (-32)` to underflow to `fp16(-0.0) = 0x8000`.
   - **Pre-008D FORTHBrain** clamped `vi` to `[-127, 127]`, yielding `+127` / `-127`, while transiently evaluating `0.0 * (+Inf) = NaN` and relying on `f>s(NaN) == 0` in mixed blocks (`tiny_mixed_zero`).

### Impact Assessment

- **Encoded bytes vs decoded values:** In the entire reciprocal-overflow regime (`0 < amax <= 3.732195236e-37`), `amax` is >30 orders of magnitude below the smallest positive FP16 subnormal (`2^-24 ≈ 5.96e-8`), so BOTH `fp16(d)` and `fp16(s)` underflow to `±0.0`. Every decoded element `d * qs[j] = 0.0`, every stored-`s` term `m_w * s = ±0.0`, and every downstream Q4_1 × Q8_1 dot product with finite weights evaluates to **`0.0`** in both FORTHBrain and GGML.
- **Contract defect fixed:** Pre-008D FORTHBrain (1) overclaimed universal GGML byte equivalence across all accepted blocks, and (2) allowed intermediate `+Inf` and `0 * (+Inf) = NaN` inside the quantizer for `0 < amax <= 3.732195236e-37`.

---

## 2. Corrected Q8_1 Contract (Superseding the Universal Byte-Identity Wording of 008B)

Both portable (`src/quantize.fs:quantize-f32>q8_1-scalar-checked`) and native ARM64 NEON (`src/arm64/generate-quantize.fs`) enforce the exact same three-region contract:

| Region | Exact Input Condition (32-element FP32 block) | Status | Portable & Native Output | GGML ARM64 Byte Equivalence |
|---|---|---|---|---|
| **1. Exact GGML-compatible representable domain** | All `x_j` finite; (`amax == 0` OR `amax >= 0x02fe0004 = 3.732195461e-37`); both `fp16(d)` and `fp16(s)` finite | `0` (`Q8_1-OK`) | Exact GGML stored-`s` formula; zero `Inf`/`NaN` intermediates | **Bit-for-bit identical** (verified across `0x02fe0004`, FP16 subnormal `d` and `s` edges, mixed-scale blocks, `±2047`, cancelling `±3000`, and `K=1536` ordinary distributions) |
| **2. Ultra-tiny reciprocal-overflow underflow regime** | All `x_j` finite; `0 < amax <= 0x02fe0003 = 3.732195236e-37` (`1.0f / (amax / 127.0f) == +Inf`, while `fp16(d) == 0` and `fp16(s) == 0`) | `0` (`Q8_1-OK`) | `inv_d` set to `0.0f` -> **canonical zero block** (`d = 0x0000`, `s = 0x0000`, `qs[0..31] = 0`), zero `Inf`/`NaN` intermediates | **Intentionally narrowed:** decoded values (`0.0`) and downstream Q4_1 dot products (`0.0`) match GGML identically; raw bytes differ on positive inputs where GGML emits unclamped `qs = -1, s = 0x8000` |
| **3. Non-representable domain (rejected)** | Any `NaN`/`±Inf` (status `1`), finite `fp16(d)` overflow (status `2`), or finite `fp16(s)` overflow (status `3`, e.g., `±2047.5`, `±2048.0`) | `1`, `2`, `3` | Fail-fast status / Forth exception (`EX-Q8_1-*`); single-block failure leaves `dst` untouched | Intentionally rejects rather than emitting `+Inf`/`NaN` |

---

## 3. Implementation & Model Impact Summary

- **Minimal code change:**
  - `src/quantize.fs`: zeroes `inv_d` if `f32-round-tmp l@ $7f800000 =` (`+Inf`).
  - `src/arm64/generate-quantize.fs`: loads normal FP32 constant `s30 = 0x02fe0003` (`3.732195236e-37`) once before the loop and replaces `fcmp s17, #0.0; fdiv; fcsel ne` with `fcmp s16, s30; fdiv; fcsel gt` — zero extra instructions in the inner loop and zero subnormal FP compare stall (`621.17 ns` median at `K = 1536`, IQR `19.39 ns`).
- **Effect on bytes, decoded values, and model predictions:**
  - Encoded bytes change **only** in the ultra-tiny regime `0 < amax <= 3.732195236e-37` (canonical zero `d=0, s=0, qs=0` instead of `d=0, s=0, qs=±127` with transient `Inf`/`NaN`).
  - Decoded mathematical values (`0.0`) and downstream Q4_1 × Q8_1 dot products (`0.0`) are **unchanged**.
  - `SmolLM2-135M` predictions are **completely unchanged** (portable KV cache remains `0.0 max_abs` across all 30 layers and 49,152 logits vs Python; cached generation remains `56/56` vs uncached FORTHBrain and uncached `llama.cpp`).
