# R003.F.4B — Strict Residual Addition Kernel Design & Qualification

Raw qualification log (`MTL_DEBUG_LAYER=1`): [`evidence/qualify-residual.log`](evidence/qualify-residual.log)  
Kernel source: [`metal/r003f4b-kernels.metal`](metal/r003f4b-kernels.metal) (`sd_add_ieee`, `vec_add_f32_exact`)  
Qualification harness: [`forth/qualify-residual.fs`](forth/qualify-residual.fs)

---

## 1. Incumbent CPU Contract

Both portable Forth (`vec-add-f32`, `src/nn-ops.fs:208`) and Forth-authored ARM64 NEON (`vec-add-f32-forth-neon`, `src/arm64/generate-elementwise.fs:254`; pooled `pool-vec-add`) compute:

```
dst[i] = (float)((double)a[i] + (double)b[i])   for i = 0 .. n-1
```

Key contract properties:
- **Precision:** Widens each FP32 input to IEEE-754 binary64, adds in binary64, narrows once with round-to-nearest-even (RNE) to binary32.
- **Exceptional values:** Preserves subnormal inputs and subnormal cancellation outputs (no FTZ/DAZ), preserves IEEE-754 signed-zero rules (`(-0) + (-0) = -0`; all other zero sums and exact cancellations `x + (-x)` produce `+0`), handles `±Inf` and `Inf + (-Inf) = qNaN`, propagates quiet NaNs.
- **Aliasing:** Safe out-of-place and in-place (`dst == a`, `dst == b`, or `dst == a == b`). Partial overlapping byte ranges (`src != dst` with overlap) are rejected/disallowed by the caller.

---

## 2. Empirical Hardware Probe: Apple M3 Max Metal FP32 Addition

Before assuming hardware FP32 addition matches ARM64 `(float)((double)a + (double)b)`, we tested a raw hardware probe kernel (`vec_add_f32_hw_probe`, compiled with `compile_flags = 0`, `fastMathEnabled = NO`) on Apple M3 Max against `vec-add-f32-forth-neon` and `vec-add-f32`:

| Fixture | Elements | Hardware `a + b` Diffs | First Failure | Root Cause |
|---|---:|---:|---|---|
| `edge_cartesian` (32×32) | 1,024 | **156** | `0x00000000 + 0x00000001`: CPU `0x00000001`, GPU `0x00000000` | Apple GPU flushes FP32 subnormal inputs to zero (DAZ) |
| `cancel_stress` | 4,096 | **1,024** | `0x00800000 + 0x80800001`: CPU `0x80000001`, GPU `0x80000000` | Apple GPU flushes FP32 subnormal cancellation outputs to zero (FTZ) |

**Finding:** Raw Metal FP32 addition is **NOT** equivalent to ARM64 FP32/FP64 addition, even with fast math disabled. Subnormal inputs and subnormal cancellation results diverge bit-for-bit.

---

## 3. Production Design: `vec_add_f32_exact`

1. **Fast path (normal finite inputs → normal finite result):**
   - Check biased FP32 exponents `ae = (ab >> 23) & 0xff`, `be = (bb >> 23) & 0xff`.
   - If `0 < ae < 254` and `0 < be < 254`, evaluate hardware `r = a + b` and check result exponent `re = (rb >> 23) & 0xff`.
   - If `0 < re < 255`, store `rb` directly.
   - **Why exact:** By Boldo & Melquiond (2006), binary64 addition of two binary32 values followed by RNE narrowing to binary32 cannot double-round differently from single binary32 RNE addition when neither operands nor result are subnormal or overflowed.
2. **Exact slow path (subnormals, zeros, near-overflow `exp >= 254`, Inf, NaN, or zero/subnormal/Inf result):**
   - Converts `ab` and `bb` via exact integer `sd_from_f32_bits` to 53-bit software IEEE-754 binary64 `Sd`, adds with `sd_add_ieee` (exact IEEE-754 RNE signed-zero semantics: `(-0)+(-0)=-0`, all other zero sums and exact cancellations `x+(-x)=+0`), and narrows via `sd_to_f32_bits_signed`.
3. **Dispatch & resource integration:**
   - 1D grid, `128` threads/threadgroup, supports arbitrary `count` (including odd lengths and partial batches `B=1..32`), explicit `(buffer, offset)` pairs, in-place (`dst==a`, `dst==b`, `dst==a==b`) and out-of-place slots inside `gx-ctx` with automatic RAW/WAR/WAW barrier tracking.

---

## 4. Qualification Results (`MTL_DEBUG_LAYER=1`)

All 26 test suites passed with **0 bit differences** against both `vec-add-f32-forth-neon` and portable `vec-add-f32`, intact 64-byte leading and trailing output canaries, zero Metal validation errors, `live_bufs = 0`, `live_grps = 0`, and balanced Forth stacks:

| Fixture | Elements | Diffs | Standalone GPU Time |
|---|---:|---:|---:|
| `exact_edge_cartesian` (32×32: `±0`, subnormals, min/max normal, `±Inf`, `qNaN`/`sNaN`, ties) | 1,024 | **0** | 23 µs |
| `exact_cancel_stress` (exact cancel, subnormal cancel, exp-diff 25 & 53) | 4,096 | **0** | 16 µs |
| Odd dimensions (`1, 3, 7, 17, 31, 33, 127, 129, 1023, 5121`) | 1–5,121 | **0** | 9–16 µs |
| Qwen3.5-0.8B `B=1` / `B=32` (`d=1,024`) | 1,024 / 32,768 | **0 / 0** | 13 / 14 µs |
| Qwen3.8-27B `B=1` / `B=7` / `B=17` / `B=32` (`d=5,120`) | 5,120 – 163,840 | **0** | 14 / 14 / 16 / 20–22 µs |
| Stress (`1M` elements) | 1,048,576 | **0** | 62 µs |
| In-place aliasing (`dst==a`, `dst==b`, `dst==a==b`, `5120`, `163840`, `5121`) | 5,120 – 163,840 | **0** | — |
| Repeatability (`163,840` × 2 runs) | 163,840 | **0** | 19 / 20 µs |

**Verdict:** `vec_add_f32_exact` is **QUALIFIED** for production execution-graph integration. At `14–22 µs` standalone (and `< 3 µs` inside an already-open command buffer), residual additions are negligible compared to the `~230–250 µs` host synchronization round-trip they help eliminate.
