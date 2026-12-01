# Experiment 007A — Native Activation Quantization Contract (`FP32 → Q8_0` & `Q8_1`)

## 1. Profiling Justification

After optimizing `Q8_0 × Q8_0` (Stage 1) and `Q4_1 × Q8_1` (Stage 2), reprofiling the complete 30-layer model (`profiling-results.csv`, `Stage2_Q8+Q41_1T`) revealed that portable Forth activation quantization (`op-quant-q8_0`, `op-quant-q8_1`) consumed:
- **`16.76%` (`719.8 µs`)** of the entire `seq = 1` forward pass (`4.29 ms` profiled), exceeding the entire `460.9 µs` LM head!
- **`17.27%` (`5.69 ms`)** at `seq = 8` and **`13.35%` (`23.81 ms`)** at `seq = 32`.

This directly justified Stage 3: Forth-authored ARM64 NEON quantizers (`src/arm64/generate-quantize.fs` → `build/libforth_quantize.dylib`, bound via `src/arm64/bind-quantize.fs`).

## 2. Exact Bit-Identical Numerical Contract

Both `quantize-f32>q8_0-forth-neon ( src-f32 dst-q8_0 n -- )` and `quantize-f32>q8_1-forth-neon ( src-f32 dst-q8_1 n -- )` implement the exact Experiment 006 / ARM64 GGML contract:

1. **Vector length & alignment**: processes `nb = n / 32` blocks (`n` must be a multiple of `32`; `n = 0` is a safe no-op). Uses `ldur`/`stur` for safe arbitrary byte alignment (tested at `+1` byte destination offset).
2. **Absolute maximum reduction**: loads `8 × float32x4`, computes `fabs` and a binary `fmax` tree + `fmaxv` (identical to ARM64 GGML `quantize_row_q8_0`/`q8_1`).
3. **FP32 scale & reciprocal**: `d = fdiv(amax, 127.0f)`; `id = (d != 0.0f) ? fdiv(1.0f, d) : 0.0f` via `fcmp #0.0` + `fcsel`. Zero blocks emit `d = 0.0` (`0x0000`) and `32` zero bytes (and `s = 0.0` for `Q8_1`).
4. **FP16 scale conversion**: hardware IEEE binary32 → binary16 round-to-nearest-even (`fcvt h19, s17`).
5. **Round-half-to-even & signed clamping**: `fmul` by `id`, hardware round-half-to-even (`fcvtns`), explicit `smax`/`smin` clamp to `[-127, 127]`, and `xtn`/`xtn2` vector narrowing (`int32 → int16 → int8`) stored via two `stur q` instructions (zero scalar lane extraction!).
6. **`Q8_1` stored-`s` calculation**: sums all `32` clamped `int32` values via SIMD `add` tree + `addv`, converts `scvtf`, multiplies `fmul` by FP32 `d`, converts `fcvt` to FP16, and stores at offset `2`.
7. **Non-finite input policy**: `fmax` propagates `NaN` (matching `vmaxq_f32`); `fcvtns` + `smax`/`smin` guarantees bounded `int8` outputs in `[-127, 127]` with zero crashes or undefined behavior.

## 3. Verified Bit-Exact Agreement & Speedup

- **Bit-exactness (`correctness-results.json`)**: across `1,536` stress elements (zero block, all-negative, exact `.5` ties `±0.5, ±1.5, ±2.5, ±126.5`, FP16 subnormal scales, large values, random normal), BOTH `quantize-f32>q8_0-forth-neon` and `quantize-f32>q8_1-forth-neon` produce **100% bit-identical bytes** compared to:
  1. Portable Forth `quantize-f32>q8_0-scalar` / `quantize-f32>q8_1-scalar`,
  2. Independent C NEON `quantize_q8_0_c_neon` / `quantize_q8_1_c_neon`,
  3. Independent Python `quantize_f32_to_q8_0_py` / `quantize_f32_to_q8_1_py`, and
  4. Pinned ARM64 GGML `quantize_row_q8_0` / `quantize_row_q8_1`.
- **Speed (`summary-results.csv`)**: `89.5 ns` (`K=576`, `44.3×` faster than portable Forth `3,966 ns`), `238.9 ns` (`K=1536` `Q8_0`, `44.4×` faster), `291.4 ns` (`K=1536` `Q8_1`, `40.4×` faster) — dropping total model activation quantization from `720 µs` (`16.8%`) to **`17.2 µs` (`0.47%`)** at `seq = 1`!
