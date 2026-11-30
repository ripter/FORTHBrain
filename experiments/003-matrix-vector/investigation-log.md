# Experiment 003 — Investigation Log

Chronological record of design decisions, build catches, microarchitectural measurements, and counter-examples observed during Experiment 003.

## 1. Gforth Relative `include` vs `require` Resolution
- **Issue**: `src/gemv-q4_0-q8_0.fs` initially wrote `include src/q4_0-q8_0.fs`, which failed because Gforth resolves `include` relative to the including file's directory (`src/`).
- **Fix**: Changed to `require q4_0-q8_0.fs` and `require arm64/bind-q4_0-q8_0.fs`. Verified clean load under both `gforth` and `gforth-fast`.

## 2. ARM64 4-Row FP16 Scale Packing Without GPR-to-SIMD Crossing
- **Design choice (informed by Experiment 002 A/B test)**: In Experiment 002, packing 4 FP16 scales via `ldurh w` + `ins v.h[k], w` regressed throughput by 29%–41% on Apple M3 Max due to GPR-to-SIMD crossing and serial lane writes. Similarly, `ld1 {v28.h}[k], [xn]` only supports zero immediate displacement and creates a serial write dependency across lanes `0..3`.
- **Solution in `emit-fused4-block`**: Issue four independent FP/SIMD half-precision loads (`ldur h28/h29/h30/h24, [x6..x9, #wd]`), merge in a 2-level parallel SIMD tree (`zip1.4h`, `zip1.4h`, `zip1.2s`), convert all four with one `fcvtl v28.4s, v28.4h`, multiply by shared `fcvt(d_x)` with one `fmul v28.4s, v28.4s, v31.s[0]`, and accumulate all 4 rows with one `fmla.4s`.
- **Result**: Combined with 3-instruction `addp.4s` horizontal packing of the 4 rows' `int32` `sdot` sums and one `scvtf.4s`, this reduced per-row SIMD operations from ~11 to ~8 and memory loads from 5 to 2.75 per block, yielding `+17%–35%` speedup over single-row `forth-rowloop` on `K <= 4096` matrices and matching `c-fused4` at `99.1%–100.8%`.

## 3. Multi-Row Fusion Comparison: 1-Row vs. 2-Row vs. 4-Row
- **Measured on `4096 × 4096` warm**:
  - `forth-rowloop` (1-row): `388.3 µs` (`24.30 GB/s` weight BW)
  - `forth-fused2` (2-row): `372.0 µs` (`+4.4%` — shares `x` loads and `d_x` conversion, still executes 2 `scvtf` + 2 `fmul` + 2 `fmla`)
  - `forth-fused4` (4-row): `312.2 µs` (`+24.4%` — amortizes `x` loads 4× AND compresses `scvtf`/`fcvtl`/`fmul`/`fmla` into 1 vector op for all 4 rows!)
- **Measured on `131072 × 4096` rotating (`576.5 MiB`)**:
  - `forth-rowloop`: `12.454 ms`
  - `forth-fused2`: `12.028 ms` (`+3.5%`)
  - `forth-fused4`: `10.605 ms` (`+17.4%`)

## 4. Crucial Counter-Example: `4096 × 14336` Rotating Regression Under 4-Row Fusion
- **Observation**: At `14336 × 4096` (`31.50 MiB` weights, `row_stride = 2,304 B`), `forth-fused4` achieved `+23.6%` warm (`1.103 ms` vs `1.364 ms`) and `+21.6%` rotating (`1.120 ms` vs `1.362 ms`). At the transposed shape **`4096 × 14336`** (exact same `31.50 MiB` weights, **`row_stride = 8,064 B`**):
  - Warm (`31.5 MiB`): `forth-fused4` (`1.232 ms`) gained only `+10.0%` over `forth-rowloop` (`1.355 ms`).
  - **Rotating (`63.0 MiB`)**: BOTH `forth-fused4` (`1.454 ms`, IQR `40.6 µs`) and `c-fused4` (`1.447 ms`) were **~6.2% SLOWER** than single-row `forth-rowloop` (`1.363 ms`) and `ggml-mulmat-q8` (`1.390 ms`), while **`forth-fused2` (`1.319 ms`) was the fastest candidate** (`+3.3%` over `forth-rowloop`, `+5.4%` over `ggml-mulmat-q8`)!
- **Diagnosis (hypothesis consistent across both Forth and C)**: At `K = 14,336`, `row_stride = 8,064 B` is within 128 B of 8 KiB (half an Apple Silicon 16 KiB VM page and a near-power-of-two cache-set stride). Four simultaneous weight row pointers span `~32 KiB` (`2` VM pages) alongside a `15.2 KiB` activation stream `x`; when rotating beyond L2 (`63 MiB`), 4 concurrent wide-stride streams increase hardware prefetcher / cache-set / TLB contention compared to 1 or 2 streams.
- **Lesson**: Multi-row fusion degree (`2` vs `4`) depends on row stride `K * 18 / 32` when streaming beyond L2; a simple Forth dispatch threshold (e.g., selecting `fused2` for `K >= 8192` or `row_stride >= 4 KiB` vs `fused4` for smaller `K`) would be trivial to express in Forth without modifying any native code.

## 5. GGML `ggml_mul_mat` Execution Path and Overhead Breakdown
- **Verified**: On `n_threads = 1, ne11 = 1`, GGML skips both `tiled` and `llamafile_sgemm` and falls back to single-row `ggml_vec_dot_q4_0_q8_0(..., nrc=1)` in 16-row chunks.
- **Measured overhead decomposition**:
  - Graph creation + planning + work-buffer allocation (`ggml_gemv_plan_create/destroy`): **`~4.65–4.75 µs`** independent of matrix size.
  - Prebuilt `ggml_graph_compute` fixed per-call dispatch floor (seen at `1×32`..`15×224`): **`~3.3–3.4 µs`**.
  - Input activation quantization (`quantize_row_q8_0` NEON): **`0.148 ns/elem`** (`605.8 ns` for `K = 4096`; `2,119 ns` for `K = 14336`) — `<0.2%` of GEMV time at `4096 × 4096` and `<0.06%` at `14336 × 4096`.
