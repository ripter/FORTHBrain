# Experiment 002 Methodology — Q4_0 × Q8_0 Quantized Dot Product

## 1. Interface, Layout, and Precision Modes

All candidates operate on contiguous little-endian buffers matching GGML's verified block definitions (`block-format.md`):

- `x`: array of `nb = n / 32` packed `block_q4_0` structs (`18` bytes/block; `uint16_t d` FP16 at offset `0`, `uint8_t qs[16]` at offset `2`; low nibbles decode elements `0..15` as `(lo - 8)`, high nibbles decode elements `16..31` as `(hi - 8)`).
- `y`: array of `nb = n / 32` packed `block_q8_0` structs (`34` bytes/block; `uint16_t d` FP16 at offset `0`, `int8_t qs[32]` at offset `2`).
- Valid logical length constraint: `n >= 0` and `n % 32 == 0`. `n == 0` returns `+0.0`. No alignment beyond 1-byte addressability is required by scalar Forth or native NEON `ldur` loads (tested explicitly at offsets `+1, +2, +3, +6` bytes from 64-byte alignment).
- Invalid lengths (`n < 0`, `n % 32 != 0`) and malformed byte lengths are rejected before invoking native kernels.

Precision modes are kept strictly visible and separate:

| Candidate | Implementation | Integer block dot | Scale conversion | Accumulation |
|---|---|---|---|---|
| `gforth/dot-q4-q8`, `gforth-fast/dot-q4-q8` | Portable scalar Forth (`src/q4_0-q8_0.fs`) | Exact 64-bit Forth cell | Pure-Forth `f16>f` -> binary64 | IEEE binary64 |
| `gforth/dot-q4-q8-opt`, `gforth-fast/dot-q4-q8-opt` | Optimized ordinary Forth (`src/q4_0-q8_0.fs`) | Exact 64-bit Forth cell (16× unrolled) | Pure-Forth 65536-entry FP16->FP64 LUT | IEEE binary64 |
| `scalar-c-f64` | Scalar native C (`reference/q4_0-q8_0.c`) | Exact `int32_t` | Hardware `fcvt d, h` | IEEE binary64 |
| `scalar-c-f32` | Scalar native C (`reference/q4_0-q8_0.c`) | Exact `int32_t` | Hardware `fcvt s, h` | IEEE binary32 (no FMA) |
| `c-neon` | Optimized C NEON+SDOT (`reference/q4_0-q8_0.c`) | Exact `sdot.4s` (4× `int32`) | Hardware `fcvt s, h` | IEEE binary32 (`fmla.4s`, 4 accumulators) |
| `forth-neon` | Forth-authored ARM64 NEON+SDOT (`src/arm64/generate-q4_0-q8_0.fs`) | Exact `sdot.4s` (4× `int32`) | Hardware `fcvt s, h` | IEEE binary32 (`fmla.4s`, 4 accumulators) |
| `gforth*/dot-q4-q8-forth-native` | Gforth `libcc` ABI glue calling `libforth_q4q8.dylib` | Same as `forth-neon` | Same as `forth-neon` | IEEE binary32 (returned as Gforth float) |
| `ggml-cpu` | Pinned GGML `ggml_vec_dot_q4_0_q8_0` (`nrc=1`) | `sdot.4s` (2-blk loop) / `smull`+`smlal` (1-blk tail) | Hardware `fcvt s, h` | IEEE binary32 (`fmla.4s`, 2 accumulators + tail) |
| `ggml-generic` | Pinned GGML `ggml_vec_dot_q4_0_q8_0_generic` (`nrc=1`) | Auto-vectorized `smull.8h`+`saddl.4s` | Hardware `fcvt s, h` | IEEE binary32 |

## 2. Independent Oracle and Correctness Criteria

`tests/oracle_q4_0_q8_0.py` decodes raw Q4_0 and Q8_0 byte buffers directly in Python without invoking Forth or GGML decoders:

1. **Pure-Python FP16 decoder**: verified bit-for-bit against `struct.unpack("<e", ...)` across all `65,536` bit patterns; portable Forth `f16>f` and `f16-lut` are likewise verified bit-for-bit across all `65,536` bit patterns.
2. **Exact per-block integer dot check**: `block_idot_py` is verified against hand-computed exact integers, Forth `q4-q8-block-idot`, `q4-q8-block-idot-opt`, scalar C `block_idot_q4_0_q8_0_scalar`, and all scaled candidates at `d_x = d_y = 1.0`, including the `+32768` raw extrema (`q4=-8`, `q8=-128`) that would overflow signed 16-bit arithmetic.
3. **Dual-formulation reference cross-check**:
   - Formulation 1 (`dot_elemwise_fsum_py`): dequantize every element to binary64, multiply pairwise, sum with `math.fsum`.
   - Formulation 2 (`dot_block_fsum_py` and vectorized `dot_block_and_abs_np`): exact integer block dot `sumi_b`, multiply by `fp64(d_x) * fp64(d_y)`, sum with `math.fsum`.
4. **Predeclared finite-scale error bounds**:
   - Conditioning scale `S = max(sum_b |sumi_b * d_x * d_y|, sum_{i=0}^{n-1} |x_i * y_i|)`. Using the elementwise absolute sum `sum |x_i y_i|` (matching Experiment 001's conditioning scale) is required because SIMD kernels scale four `sdot` partial-sum lanes before summing across lanes; intra-block cancellation can make `|sumi_b|` small while individual lanes are large.
   - FP32-accumulating candidates (`u = 2^-24`, `k = max(8, 2*nb + 8)`):
     `bound_f32 = max(1e-35, min(4 * gamma_k, 1e-4) * S)` when `k*u < 0.5`, and `max(1e-35, 1e-4 * S)` when `k*u >= 0.5` (supplemental finite ceiling for very large `nb`, matching Experiment 001A).
   - FP64-accumulating candidates (`u64 = 2^-53`): `bound_f64 = max(1e-35, 16 * gamma_k(u64) * S)`.
   - The `1e-35` floor enforces tight relative accuracy even on FP16 subnormal scales (`2^-24 * 2^-24 = 2^-48 ~ 3.55e-15`).
5. **Quantization error separation**: `tests/test_q4_0_q8_0.py` records `|dot_quant_oracle - dot_fp32_original|` separately from `|dot_candidate - dot_quant_oracle|` in `quantization-error.json`.
6. **Non-finite scales (`NaN`, `±Inf`) and invalid lengths**: investigated separately in `correctness-results.json`.

## 3. Workloads, Full Buffer Validation, and Timing

- **Logical vector lengths (17 sizes)**:
  - All 11 Experiment 001 lengths: `32, 128, 512, 1024, 2048, 4096, 8192, 16384, 65536, 1048576, 16777216`.
  - Odd/unroll boundary lengths: `64` (`nb=2`), `96` (`nb=3`), `160` (`nb=5`), `224` (`nb=7`), `4128` (`nb=129`).
  - Large byte-matched streaming length: `67,108,864` (`nb=2,097,152`; `104.0 MiB` warm, `208.0 MiB` rotating).
- **Datasets**: deterministic `N(0, 1)` binary32 vectors (`np.random.default_rng(0xF047B002 + 17*n + buffers)`) quantized via pinned GGML `quantize_row_q4_0_ref` and `quantize_row_q8_0_ref` outside all timed regions. Exact SHA256 hashes of the concatenated Q4_0 and Q8_0 byte buffers are recorded in `raw-results.csv` and `benchmark-buffer-validation.json`.
- **Warm vs. rotating**:
  - `warm`: `buffers = 1`, working set = `52 * nb` bytes.
  - `rotating`: `buffers = max(2, min(4096, (64 MiB) // (52 * nb)))`, modulo buffer rotation inside the timed batch loop. Rotating sets below 64 MiB are not claimed to evict all cache levels.
- **Complete benchmark-buffer validation**: outside all timed regions, **every distinct `(x_j, y_j)` pair** across all 34 `(size, condition)` configurations (`52,362` distinct pairs × `6` native candidates = `314,172` native checks, plus `94` direct Gforth warm checks) is validated against the independent Python/NumPy oracle and archived in `benchmark-buffer-validation.json` and `benchmark-buffer-validation.csv.gz`.
- **Native timing**: `bench/timer-q4_0-q8_0.c` (`mach_absolute_time`, opaque function pointers, `volatile double observed`), per-candidate calibration targeting `>= 15 ms` per sample, warmup, and `15` interleaved randomized-order samples per `(size, condition)`.
- **Gforth timing**: persistent `gforth` and `gforth-fast` processes per `(size, word)`, `utime` batches targeting `~20 ms` per sample, `15` samples per configuration, with observable FP64 batch sum. `dot-q4-q8` and `dot-q4-q8-opt` are timed through `n = 1,048,576`; `dot-q4-q8-forth-native` (`libcc`) is timed across all 17 sizes through `n = 67,108,864`.
- **Metric definitions**:
  - `effective_input_gbs = (52 * nb) / median_ns` (actual quantized input bytes divided by median elapsed time; logical input throughput, not measured DRAM bus counters).
  - `effective_int8_gops = (2 * n) / median_ns` (logical 8-bit integer multiply and add operations per second; explicitly **not** FP32 FLOP/s).
  - Throughput ratios (`F/C`, `F/G`) = `reference_median_ns / candidate_median_ns`, reported only between matched FP32-mode candidates.
- **Compiler flags**:
  - Scalar C: `clang -O2 -fno-vectorize -fno-slp-vectorize -ffp-contract=off -arch arm64`
  - Optimized C NEON: `clang -O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64` (no `-ffast-math`)
  - Forth ARM64 assembly: `clang -c -arch arm64 -mcpu=native+dotprod`
  - Pinned GGML: Release CMake `-O3 -DNDEBUG -std=gnu11 -arch arm64 -U__ARM_FEATURE_SVE -U__ARM_FEATURE_SME -mcpu=native+dotprod+i8mm+nosve+nosme`
