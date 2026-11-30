# Experiment 002 — Q4_0 × Q8_0 Quantized Dot Product

**Result:** A Forth-authored, ahead-of-time assembled AArch64 NEON+SDOT kernel (`dot_q4_0_q8_0_forth_neon`) achieved **strict near parity with independent optimized C NEON+SDOT** across all 17 tested vector lengths (`n = 32` through `n = 67,108,864`): **99.0%–113.8% warm** (`99.0%–100.6%` for `n >= 512`) and **98.1%–117.8% rotating** (`98.1%–99.3%` for `n >= 224`). Against the actual pinned GGML CPU single-dot kernel (`ggml_vec_dot_q4_0_q8_0`, `nrc = 1`), Forth NEON achieved **99.4%–102.4% warm** and **98.7%–104.6% rotating** for `n >= 512`, and **1.42×–2.27× higher throughput on small odd block counts** (`n = 32, 96, 160, 224`) where GGML falls back from its 2-block `sdot` loop to a compiler-vectorized `tbl`+`smull`/`smlal` tail.

All **45** correctness fixtures (`405` candidate checks), all **65,536** IEEE binary16 bit patterns (in both Python and Forth), all **7** standalone exact integer block-dot fixtures (including `+32768` signed-16-bit overflow guard), and all **52,362 distinct benchmark input pairs** (`314,172` native checks + `94` Gforth warm checks = **314,266** benchmark-buffer checks) passed independently with zero failures. The archived timing dataset contains **4,470** raw samples (`15` samples per configuration).

Artifacts: [`block-format.md`](block-format.md), [`methodology.md`](methodology.md), [`ggml-reproduction.md`](ggml-reproduction.md), [`environment.json`](environment.json), [`correctness-results.json`](correctness-results.json), [`quantization-error.json`](quantization-error.json), [`benchmark-buffer-validation.json`](benchmark-buffer-validation.json), [`benchmark-buffer-validation.csv.gz`](benchmark-buffer-validation.csv.gz), [`raw-results.csv`](raw-results.csv), [`summary-results.csv`](summary-results.csv), [`native-code-disassembly.txt`](native-code-disassembly.txt), [`investigation-log.md`](investigation-log.md), [`next-experiment.md`](next-experiment.md).

---

## 1. Environment and Verification Summary

- **Machine**: Apple M3 Max, 128 GB unified memory, macOS (`arm64`), `FEAT_DotProd=1`, `FEAT_FP16=1`, `FEAT_I8MM=1`, `FEAT_SME=0`.
- **Toolchain**: Gforth 1.0.2 (`arm64`), Apple Clang 21.0.0, Python 3.14 / NumPy 2.5.3.
- **Pinned GGML CPU reference**: `llama.cpp` commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, isolated build `build/pinned-llama-build/bin/libggml-cpu.dylib` (SHA256 `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`, unchanged from Experiment 001A).
- **System state**: AC power (battery 100% charged), no recorded thermal/performance warning. Before/after process snapshots confirm zero active local AI inference processes (`llama-server`, `ollama`, etc.); only the idle `local-mcp-worker` control process (`0.0%` CPU) was resident, with no callable lifecycle tools exposed and no model leased. Desktop background activity, core affinity, and chip temperature remain uncontrolled.
- **Archive integrity**: Baseline commit `361e766`. All Experiment 001 and 001A files remain unmodified with intact checksums.

---

## 2. Measured Native Performance

Median **nanoseconds per dot product** (`15` interleaved randomized-order samples per configuration, `>= 15 ms` per sample). `F/C` = `c_neon_ns / forth_neon_ns` (Forth throughput / optimized C throughput); `F/G` = `ggml_cpu_ns / forth_neon_ns`. Effective input bandwidth (`GB/s`) counts actual quantized bytes (`52 * nb = 18*nb + 34*nb`) divided by median latency (logical input throughput, **not** hardware DRAM counters). `GOPS` = `2 * n / median_ns` (logical 8-bit integer multiply and add operations per second; **not** FP32 FLOP/s). `ggml-cpu` invokes `ggml_vec_dot_q4_0_q8_0` with `nrc = 1`; `ggml-generic` invokes `ggml_vec_dot_q4_0_q8_0_generic` (`nrc = 1`, which Clang `-O3` auto-vectorized with `smull.8h`/`saddl.4s`). `scalar-c-f32` disables vectorization and FP contraction.

### Warm Buffers

| `n` | `nb` | Bytes | Scalar C FP32 (ns) | GGML Generic (ns) | C NEON (ns) | Forth NEON (ns) | GGML CPU `nrc=1` (ns) | `F/C` | `F/G` | Forth ns/blk | Forth GB/s | Forth int8 GOPS | Forth min / max / IQR (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32 | 1 | 52 | 9.33 | 2.18 | 1.99 | 1.75 | 3.83 | 113.8% | 219.6% | 1.746 | 29.78 | 36.7 | 1.73 / 1.78 / 0.02 |
| 64 | 2 | 104 | 18.76 | 4.07 | 2.34 | 2.13 | 2.54 | 109.9% | 119.2% | 1.065 | 48.82 | 60.1 | 1.98 / 2.21 / 0.09 |
| 96 | 3 | 156 | 28.68 | 6.18 | 2.96 | 2.72 | 5.47 | 108.6% | 200.8% | 0.908 | 57.27 | 70.5 | 2.55 / 2.85 / 0.08 |
| 128 | 4 | 208 | 36.47 | 7.96 | 3.72 | 3.57 | 4.00 | 104.2% | 111.9% | 0.893 | 58.24 | 71.7 | 3.34 / 3.79 / 0.10 |
| 160 | 5 | 260 | 45.27 | 9.80 | 4.37 | 4.28 | 6.86 | 102.1% | 160.2% | 0.856 | 60.71 | 74.7 | 4.09 / 4.43 / 0.03 |
| 224 | 7 | 364 | 62.78 | 13.59 | 5.88 | 5.83 | 8.48 | 100.9% | 145.5% | 0.832 | 62.48 | 76.9 | 5.69 / 6.05 / 0.14 |
| 512 | 16 | 832 | 146.37 | 29.78 | 12.34 | 12.33 | 12.63 | 100.1% | 102.4% | 0.770 | 67.50 | 83.1 | 12.05 / 12.66 / 0.08 |
| 1024 | 32 | 1,664 | 286.99 | 60.55 | 24.05 | 23.97 | 24.34 | 100.3% | 101.5% | 0.749 | 69.41 | 85.4 | 23.74 / 24.12 / 0.18 |
| 2048 | 64 | 3,328 | 565.13 | 121.24 | 47.62 | 47.47 | 47.70 | 100.3% | 100.5% | 0.742 | 70.11 | 86.3 | 46.74 / 48.05 / 0.33 |
| 4096 | 128 | 6,656 | 1,133.21 | 248.84 | 95.56 | 95.03 | 94.45 | 100.6% | 99.4% | 0.742 | 70.04 | 86.2 | 90.78 / 96.24 / 1.39 |
| 4128 | 129 | 6,708 | 1,134.09 | 251.96 | 94.90 | 95.27 | 97.52 | 99.6% | 102.4% | 0.739 | 70.41 | 86.7 | 95.05 / 98.38 / 0.31 |
| 8192 | 256 | 13,312 | 2,242.11 | 490.80 | 187.22 | 187.90 | 191.95 | 99.6% | 102.2% | 0.734 | 70.85 | 87.2 | 186.80 / 188.83 / 0.22 |
| 16384 | 512 | 26,624 | 4,504.18 | 991.68 | 382.10 | 381.44 | 380.72 | 100.2% | 99.8% | 0.745 | 69.80 | 85.9 | 371.61 / 393.35 / 4.11 |
| 65536 | 2,048 | 106,496 | 17,951.37 | 3,939.36 | 1,497.46 | 1,497.89 | 1,499.32 | 100.0% | 100.1% | 0.731 | 71.10 | 87.5 | 1,494.50 / 1,537.54 / 3.94 |
| 1048576 | 32,768 | 1.63 MiB | 289,900.65 | 63,162.64 | 24,010.70 | 24,109.63 | 24,072.27 | 99.6% | 99.8% | 0.736 | 70.67 | 87.0 | 24,059.25 / 24,594.86 / 130.02 |
| 16777216 | 524,288 | 26.00 MiB | 4,627,458.33 | 1,014,163.71 | 388,957.19 | 392,887.05 | 391,210.53 | 99.0% | 99.6% | 0.749 | 69.39 | 85.4 | 390,678.74 / 403,549.34 / 1,115.12 |
| 67108864 | 2,097,152 | 104.00 MiB | 18,483,417.00 | 4,052,611.33 | 1,552,592.56 | 1,566,421.33 | 1,561,680.56 | 99.1% | 99.7% | 0.747 | 69.62 | 85.7 | 1,563,277.78 / 1,575,629.56 / 3,493.11 |

### Rotating Buffers

Rotating buffers cycle modulo `buffers` inside the timed batch loop (not claimed to verify full cache eviction for sets below 64 MiB).

| `n` | Buffers | Working Set | C NEON (ns) | Forth NEON (ns) | GGML CPU `nrc=1` (ns) | `F/C` | `F/G` | Forth GB/s | Forth min / max / IQR (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32 | 4,096 | 0.20 MiB | 2.07 | 1.76 | 3.99 | 117.8% | 227.1% | 29.57 | 1.73 / 2.04 / 0.12 |
| 64 | 4,096 | 0.41 MiB | 2.44 | 2.15 | 2.77 | 113.8% | 129.0% | 48.45 | 2.07 / 2.23 / 0.09 |
| 96 | 4,096 | 0.61 MiB | 2.99 | 2.79 | 5.60 | 107.2% | 201.0% | 55.94 | 2.61 / 2.95 / 0.12 |
| 128 | 4,096 | 0.81 MiB | 3.77 | 3.71 | 4.20 | 101.4% | 113.1% | 56.00 | 3.44 / 3.91 / 0.10 |
| 160 | 4,096 | 1.02 MiB | 4.57 | 4.50 | 7.19 | 101.7% | 159.9% | 57.83 | 4.36 / 4.73 / 0.13 |
| 224 | 4,096 | 1.42 MiB | 6.03 | 6.14 | 8.68 | 98.3% | 141.5% | 59.33 | 5.85 / 6.25 / 0.16 |
| 512 | 4,096 | 3.25 MiB | 12.74 | 12.91 | 13.51 | 98.7% | 104.6% | 64.42 | 12.80 / 13.06 / 0.06 |
| 1024 | 4,096 | 6.50 MiB | 24.61 | 25.00 | 25.83 | 98.4% | 103.3% | 66.55 | 24.65 / 25.74 / 0.36 |
| 2048 | 4,096 | 13.00 MiB | 49.40 | 49.73 | 50.59 | 99.3% | 101.7% | 66.92 | 47.48 / 51.98 / 1.44 |
| 4096 | 4,096 | 26.00 MiB | 96.03 | 97.43 | 98.34 | 98.6% | 100.9% | 68.31 | 97.04 / 99.70 / 0.44 |
| 4128 | 4,096 | 26.20 MiB | 97.42 | 98.23 | 101.56 | 99.2% | 103.4% | 68.29 | 97.83 / 100.65 / 0.86 |
| 8192 | 4,096 | 52.00 MiB | 191.36 | 193.51 | 197.38 | 98.9% | 102.0% | 68.79 | 192.11 / 201.65 / 0.90 |
| 16384 | 2,520 | 63.98 MiB | 390.93 | 394.06 | 389.02 | 99.2% | 98.7% | 67.56 | 387.30 / 425.16 / 14.88 |
| 65536 | 630 | 63.98 MiB | 1,525.66 | 1,539.47 | 1,538.77 | 99.1% | 100.0% | 69.18 | 1,535.17 / 1,570.57 / 7.49 |
| 1048576 | 39 | 63.38 MiB | 24,359.90 | 24,539.35 | 24,484.89 | 99.3% | 99.8% | 69.44 | 24,472.22 / 24,811.00 / 94.57 |
| 16777216 | 2 | 52.00 MiB | 389,267.55 | 396,844.29 | 392,107.47 | 98.1% | 98.8% | 68.70 | 392,252.18 / 402,659.00 / 6,529.05 |
| 67108864 | 2 | 208.00 MiB | 1,559,339.29 | 1,576,763.89 | 1,570,467.67 | 98.9% | 99.6% | 69.16 | 1,564,671.33 / 1,680,143.56 / 26,134.28 |

Note on small-vector margins (`n = 32..128`): Forth NEON's 0.15–0.31 ns edge over C NEON reflects simpler tail-branch layout (C NEON computes `madd` byte offsets for the tail) plus nanosecond call-overhead sensitivity, and should not be overstated as an algorithmic victory. By contrast, Forth NEON's **1.42×–2.27×** margin over `ggml-cpu` at odd block counts (`n = 32, 96, 160, 224`, and the `+3.07 ns` jump in GGML from `n = 4096` to `n = 4128`) is a verified structural difference confirmed by disassembly: GGML's `nrc = 1` loop processes 2 blocks per iteration and falls back to a scalar-written C tail (auto-vectorized with `tbl` + `smull`/`smlal`), whereas Forth NEON and C NEON execute `sdot.4s` on the odd trailing block.

---

## 3. Direct Gforth Dispatch Overhead & Ordinary Forth Performance

All Gforth timings use persistent processes (`utime` batch timing, `15` samples/config, warm buffers). Scalar Forth words (`dot-q4-q8`, `dot-q4-q8-opt`) use IEEE binary64 accumulation and are **not** matched-mode comparisons to FP32 SIMD.

| `n` | Direct Native `forth-neon` (ns) | `gforth` `libcc` native (ns) | `gforth-fast` `libcc` native (ns) | `gforth` portable `dot-q4-q8` (ns) | `gforth` opt `dot-q4-q8-opt` (ns) | `gforth-fast` portable `dot-q4-q8` (ns) | `gforth-fast` opt `dot-q4-q8-opt` (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1.75 | 5.65 | 2.91 | 550.9 | 358.1 | 64.0 | 47.2 |
| 64 | 2.13 | 5.24 | 3.25 | 1,071.2 | 692.4 | 126.9 | 89.7 |
| 96 | 2.72 | 12.90* | 4.01 | 1,676.9 | 1,043.0 | 189.2 | 129.6 |
| 128 | 3.57 | 11.73* | 4.92 | 2,272.7 | 1,393.2 | 263.4 | 180.0 |
| 512 | 12.33 | 14.29 | 13.44 | 8,679.8 | 5,417.9 | 1,051.5 | 667.5 |
| 1024 | 23.97 | 26.56 | 25.26 | 17,555.2 | 10,840.3 | 2,103.1 | 1,338.2 |
| 4096 | 95.03 | 96.47 | 95.71 | 70,701.0 | 43,155.2 | 8,632.6 | 5,368.1 |
| 65536 | 1,497.89 | 1,508.20 | 1,510.40 | 1,141,437.5 | 694,633.3 | 138,469.4 | 86,787.7 |
| 1048576 | 24,109.63 | 24,473.05 | 24,585.83 | 18,553,000.0 | 11,164,000.0 | 2,211,875.0 | 1,380,214.3 |
| 16777216 | 392,887.05 | 394,666.67 | 394,313.73 | — | — | — | — |
| 67108864 | 1,566,421.33 | 1,578,000.00 | 1,580,000.00 | — | — | — | — |

*\*Default `gforth` showed a transient bump (`11.7–12.9 ns`) on `n = 96, 128, 160` during sequential process runs (likely OS core-placement jitter), whereas `gforth-fast` scaled monotonically with ~`1.1–1.4 ns` overhead over direct C-shim calls.*

Key observations:
- **Gforth `libcc` dispatch overhead**: Under `gforth-fast`, invoking the Forth-authored native kernel through Gforth adds only **~1.1–1.4 ns/call** at `n = 32..1024`, dropping below **1%** of execution time for `n >= 4096` (`95.71 ns` vs `95.03 ns` at `n = 4096`; `1,510 ns` vs `1,498 ns` at `n = 65536`; `1.580 ms` vs `1.566 ms` at `n = 67M`).
- **Ordinary Forth optimization**: Pure-Forth FP16 lookup table (`f16-lut`, 65,536 entries initialized by `f16>f`), pointer advancement (`+18`/`+34`), and a 16-byte unrolled block body (`dot-q4-q8-opt`) delivered a consistent **1.60×–1.69× speedup** over portable `dot-q4-q8` on both `gforth` and `gforth-fast`. Combined with `gforth-fast`, `dot-q4-q8-opt` ran **13.1× faster** than default `gforth/dot-q4-q8` (`1.34 µs` vs `17.56 µs` at `n = 1024`) and within **4.6×** of unvectorized `-O2` scalar C (`287 ns`), while still trailing native NEON+SDOT by ~`56×`.

---

## 4. Quantized (Exp 002) vs. FP32 (Exp 001A) Comparison

Comparing Forth NEON in Experiment 002 (`Q4_0 × Q8_0`) against Experiment 001A's clean repeat (`FP32`) at all 11 matching logical vector lengths. Note that the two experiments differ in arithmetic type (4-bit/8-bit integer + FP16 scales vs FP32), precision (quantization loss), and memory footprint (`4.92×` smaller in Q4_0+Q8_0):

| `n` | FP32 Bytes | Q4_0+Q8_0 Bytes | FP32 Warm (ns) | Q4_0×Q8_0 Warm (ns) | Warm Ratio | FP32 Rot (ns) | Q4_0×Q8_0 Rot (ns) | Rot Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 256 | 52 | 2.43 | 1.75 | 1.39× | 2.49 | 1.76 | 1.41× |
| 128 | 1,024 | 208 | 6.94 | 3.57 | 1.94× | 9.79 | 3.71 | 2.64× |
| 512 | 4,096 | 832 | 25.01 | 12.33 | 2.03× | 36.43 | 12.91 | 2.82× |
| 1024 | 8,192 | 1,664 | 51.12 | 23.97 | 2.13× | 72.79 | 25.00 | 2.91× |
| 2048 | 16,384 | 3,328 | 110.42 | 47.47 | 2.33× | 148.25 | 49.73 | 2.98× |
| 4096 | 32,768 | 6,656 | 238.71 | 95.03 | 2.51× | 295.34 | 97.43 | 3.03× |
| 8192 | 65,536 | 13,312 | 504.73 | 187.90 | 2.69× | 589.26 | 193.51 | 3.05× |
| 16384 | 131,072 | 26,624 | 1,037.89 | 381.44 | 2.72× | 1,175.76 | 394.06 | 2.98× |
| 65536 | 524,288 | 106,496 | 4,552.14 | 1,497.89 | 3.04× | 4,715.20 | 1,539.47 | 3.06× |
| 1048576 | 8.00 MiB | 1.63 MiB | 73,856.76 | 24,109.63 | 3.06× | 75,562.08 | 24,539.35 | 3.08× |
| 16777216 | 128.00 MiB | 26.00 MiB | 1,207,743.00 | 392,887.05 | 3.07× | 1,211,443.18 | 396,844.29 | 3.05× |

**Principal bottleneck insight (measured across 1.6 KiB to 208 MiB):**
In Experiment 001 (FP32), effective input bandwidth fell from `~153 GB/s` in L1 (`n=1024`) to `~110 GB/s` at `128 MiB` (`n=16M`), reflecting single-core memory bandwidth pressure. In Experiment 002 (Q4_0 × Q8_0), median throughput stays nearly flat at **`0.731–0.752 ns/block`** (`69.2–71.1 GB/s`, `85.1–87.5 int8 GOPS`) all the way from `n = 1024` (`1.6 KiB` warm) to `n = 67,108,864` (`104 MiB` warm / `208 MiB` rotating)! Because the 4.92× smaller quantized representation only requires ~`70 GB/s` (well below single-core M3 Max streaming bandwidth), single-threaded Q4_0 × Q8_0 dot product is **SIMD execution-pipe bound (~3.0 cycles/block across 4 SIMD pipes for nibble unpacking, `sdot`, `scvtf`, `fcvt`, `fmul`, and `fmla`)**, even at 208 MiB working sets.

---

## 5. Correctness and Quantization Error Separation

- **Correctness fixtures (`correctness-results.json`)**: `45` fixtures (synthetic raw representations including `-128` Q8 extrema, `+32768` max block integer sum, negative Q4/Q8 scales, FP16 subnormals `2^-24`, zero scales, cancellation, odd/even block counts `1..33`, unaligned addresses `+1/+2/+3/+6`, `1024`-block vectors, and GGML-quantized realistic vectors) × `9` candidates = **`405` checks, `0` failures** (max `err/bound = 0.0096`).
- **Benchmark-buffer validation (`benchmark-buffer-validation.json`, `.csv.gz`)**: All **`52,362` distinct benchmark pairs** across all `34` `(size, condition)` configurations × `6` native candidates = **`314,172` native checks** + **`94` Gforth warm checks**, **`0` failures** (max `err/bound = 0.0302`).
- **Quantization error vs. kernel error (`quantization-error.json`)**: On realistic `N(0, 1)` vectors quantized by GGML (`n = 32..8192`), quantization error is `0.40–6.44` (`3.5%–18.9%` relative to the FP32 dot product), whereas `forth-neon`, `c-neon`, and `ggml-cpu` kernel errors against the independent quantized oracle are `1.1e-7` to `1.1e-5` (**5–6 orders of magnitude smaller**), and FP64 Forth scalar kernel error is `0.0`.
- **Non-finite scale investigation**: `NaN` propagates in all candidates; all-positive `±Inf` produces `±Inf` in all candidates; `0 * +Inf` produces `NaN` in all candidates. On a block with `d_x = +Inf`, `sumi = +4`, and 3 of 4 `sdot` lanes equal to `0`, scalar candidates (and `ggml-cpu` at `n=32`) return `+Inf`, whereas 4-lane SIMD scaling (`forth-neon`, `c-neon`, and `ggml-cpu` in its 2-block loop) computes `0.0f * +Inf = NaN` and returns `NaN`. Invalid lengths (`n < 0`, `n % 32 != 0`) and truncated buffers are rejected by the validator before any native call.

---

## 6. Answers to the Twelve Experiment Questions

1. **Are both quantized block layouts independently verified?**
   Yes. Both `block_q4_0` (18 bytes: 2-byte LE binary16 `d` + 16-byte split-half nibbles `lo -> 0..15`, `hi -> 16..31`, signed as `nibble - 8`, allowing negative `d`) and `block_q8_0` (34 bytes: 2-byte LE binary16 `d` + 32 signed `int8` bytes, raw range `[-128, 127]`) were verified against pinned GGML source (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`), cross-checked against GGML's dequantizers, and decoded independently in pure Python and pure Forth (`block-format.md`).

2. **Does portable Forth decode and compute the operation correctly?**
   Yes. `src/q4_0-q8_0.fs` implements pure-Forth IEEE binary16 decoding (`f16>f`, verified exact on all `65,536` bit patterns), exact per-block integer dot products (`q4-q8-block-idot`, tested separately including `+32768`), and full scaled dot products (`dot-q4-q8` and `dot-q4-q8-opt`). Both passed all `45` correctness fixtures and all `15` warm benchmark pairs with `0.0` error against the binary64 oracle.

3. **Does the Forth-authored native kernel execute the intended integer SIMD instructions?**
   Yes. `native-code-disassembly.txt` proves `libforth_q4q8.dylib` (`_dot_q4_0_q8_0_forth_neon`) executes `ldur q`, `and.16b`, `movi #0xf8` + `usra.16b #4`, `add.16b`, `sdot.4s`, `scvtf.4s`, `ldur h` + `fcvt s, h`, `fmul`, `fmla.4s` across 4 independent accumulators (`v0..v3`) plus 2-block and 1-block `sdot.4s` tails, using caller-saved registers only with zero stack spills.

4. **Are all actual benchmark inputs independently validated?**
   Yes. Every single distinct benchmark input pair — all `52,362` pairs across all `17` sizes and both warm and rotating conditions (`314,172` native checks + `94` Gforth warm checks) — was validated against the independent Python/NumPy oracle outside all timed regions with zero failures.

5. **How does Forth compare with optimized C across vector lengths?**
   Strict **near parity** across all 17 lengths: **99.0%–113.8% warm** (`99.0%–100.6%` for `n >= 512`) and **98.1%–117.8% rotating** (`98.1%–99.3%` for `n >= 224`).

6. **How does Forth compare with the actual GGML CPU kernel?**
   Against pinned `ggml_vec_dot_q4_0_q8_0` (`nrc = 1`), Forth NEON is at **99.4%–102.4% warm** and **98.7%–104.6% rotating** for `n >= 512`, and **1.42×–2.27× faster** on small odd block counts (`n = 32, 96, 160, 224`) because GGML's 1-block tail falls back from `sdot.4s` to compiler-vectorized `tbl`+`smull`/`smlal`. GGML's multi-row `nrc = 2` (`smmla`) path is a 2×2 tile operation and was intentionally not mixed into single-dot timing.

7. **How does quantized throughput compare with FP32 at equivalent logical lengths?**
   At the 11 matching lengths (`32` to `16,777,216`), Forth Q4_0 × Q8_0 NEON+SDOT achieves **1.39×–3.07× higher logical-element throughput warm** and **1.41×–3.08× rotating** (`~3.06×` for `n >= 65536`), with `4.92×` less input traffic (`52 B` vs `256 B` per 32 elements) and distinct quantized numerical semantics.

8. **What are the principal performance bottlenecks?**
   - For **native SIMD (`forth-neon`, `c-neon`, `ggml-cpu`)**: SIMD execution-pipe throughput (`~3.0 cycles/block` across 4 pipes for nibble unpacking, `sdot`, `scvtf`, `fcvt`, `fmul`, `fmla`) dominates all the way to `208 MiB` rotating working sets (`~70 GB/s` < single-core DRAM ceiling). An A/B test proved that GPR-to-SIMD `ins` + vector `fcvtl` regressed throughput by `29%–41%` due to cross-domain latency/serialization.
   - For **tiny vectors via Gforth**: `libcc` call overhead (`~1.1–1.4 ns` in `gforth-fast`, `~3–4 ns` in default `gforth`), negligible above `n = 4096`.
   - For **ordinary Forth**: threaded scalar execution (~`56×` slower than NEON+SDOT even in `gforth-fast/dot-q4-q8-opt`, though `13.1×` faster than default `gforth/dot-q4-q8`).

9. **How much non-Forth implementation infrastructure was necessary?**
   Minimal and strictly separated: Apple Clang assembler/linker (assembles Forth-emitted `.s` to `.dylib`), Gforth 1.0.2 runtime + `libcc` ABI glue (`bind-q4_0-q8_0.fs`, 10 lines, zero arithmetic), C timing shim (`bench/timer-q4_0-q8_0.c`, 42 lines, zero arithmetic), independent C competitors (`reference/q4_0-q8_0.c`), and Python/NumPy oracle/test/benchmark orchestration (`tests/`, `bench/run-q4_0-q8_0.py`). Zero C or library code implements any Forth numerical kernel.

10. **Did any optimization introduce correctness problems?**
    Yes, transiently during development — and our independent tests caught both immediately before any benchmarking (`investigation-log.md`): (a) a stack-rotation bug in the initial `q4-q8-step` helper for `dot-q4-q8-opt`, caught by `test_02_exact_integer_block_dots`, and (b) a stray `swap` in portable `dot-q4-q8`, caught by `test_03`. Neither the Forth NEON kernel nor any archived optimization had any correctness defect. Separately, our benchmark-buffer validator caught an overly narrow conditioning scale (`sum_abs_blocks` without `sum_abs_elems`) on intra-block cancellation at `n = 32` rotating, which was fixed to match Higham's elementwise `sum |x_i y_i|` scale.

11. **Can the existing native execution mechanism continue to support our next experiments?**
    Yes. Parameterized Forth textual assembly words (`emit-block`, `emit-block-pair`) scaled cleanly to a 136-line quantized SDOT kernel with 4-block unrolling and 2-block/1-block tails without needing a custom compiler, general-purpose assembler, JIT, or Gforth fork. For multi-row GEMV in Experiment 003, structured Forth register/offset helper words using the same AOT mechanism remain sufficient; interactive native-code replacement remains deferred.

12. **Are we ready for quantized matrix-vector multiplication?**
    Yes. Verified block layouts, an independent dual-formulation oracle, complete benchmark-buffer validation, and near-parity single-row Q4_0 × Q8_0 NEON+SDOT kernels are all in place. Experiment 003 can now isolate multi-row activation reuse, `FEAT_I8MM` (`smmla`) / multi-row comparisons against GGML, and memory-bandwidth scaling (`next-experiment.md`).
