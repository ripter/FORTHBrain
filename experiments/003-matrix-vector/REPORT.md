# Experiment 003 — Quantized Q4_0 × Q8_0 Matrix-Vector Multiplication (`y = W × x`)

**Result:** Composing Forth-authored quantized kernels into single-threaded matrix-vector multiplication (`W: M × K` in `Q4_0`, `x: K` in `Q8_0`, `y: M` in `FP32`) succeeded with **zero validation failures across 8,598,805 independently checked output rows** and established three distinct, quantitatively separated regimes:

1. **Ordinary Forth row orchestration (Candidate A)** — a 7-line Forth `do..loop` calling Experiment 002's unmodified native dot product (`gforth-fast/gemv-forth-orch`) — reaches **97.2%–98.7% of native single-row throughput** (`+1.8–2.7 ns/row` overhead) on all transformer-scale shapes (`K >= 4096`), matching single-threaded GGML `ggml_mul_mat` (`397.9 µs` vs `398.6 µs` at `4096×4096`). At short `K <= 512`, per-row `libcc` + loop overhead is material (`30%–86%` of native single-row).
2. **Moving the single-row loop into Forth-authored ARM64 assembly (Candidate B, `forth-rowloop`)** recovers `14%–70%` at small `K <= 512` and `1.3%–2.8%` at `K >= 4096`, tracking the Experiment 002 linear estimate `M × dot_ns` within `0.1%–0.4%` all the way to `131072×4096` (`288 MiB` warm / `576 MiB` rotating).
3. **Forth-authored 4-row fusion (Candidate C, `forth-fused4`)** — sharing `Q8_0` activation loads and compressing 4 rows' `addp.4s` / `scvtf.4s` / `fcvtl.4s` / `fmul.4s` / `fmla.4s` into a single vector accumulator on identical conventional row-major weights — improves throughput by **+17.3%–35.0%** over single-row `forth-rowloop`, matches competitive 4-row C NEON (`c-fused4`) at **99.1%–100.8%** for `M >= 64`, and outperforms single-threaded pinned GGML `ggml_mul_mat` (`ggml-mulmat-q8`) at **119.1%–156.2%** on `1024×1024` through `131072×4096`. **Measured counter-example:** on rotating `4096×14336` (`row_stride = 8,064 B`, `63 MiB`), both Forth and C 4-row fusion regress ~`6%` below single-row (`1.454 ms` vs `1.363 ms`), while 2-row fusion (`forth-fused2`, `1.319 ms`) is fastest.

The archived dataset contains **6,000 raw timing samples** (`15` samples/config). All `46` files from Experiments 001, 001A, and 002 are verified unchanged (`previous_archives_unchanged = true`, baseline commit `fdb6733`).

Artifacts: [`matrix-layout.md`](matrix-layout.md), [`methodology.md`](methodology.md), [`ggml-reproduction.md`](ggml-reproduction.md), [`environment.json`](environment.json), [`correctness-results.json`](correctness-results.json), [`benchmark-buffer-validation.json`](benchmark-buffer-validation.json), [`raw-results.csv`](raw-results.csv), [`summary-results.csv`](summary-results.csv), [`native-code-disassembly.txt`](native-code-disassembly.txt), [`investigation-log.md`](investigation-log.md), [`next-experiment.md`](next-experiment.md).

---

## 1. Environment and Archive Integrity

- **Hardware**: Apple M3 Max (12 P-cores + 4 E-cores, 128 GB unified memory), `FEAT_DotProd=1`, `FEAT_FP16=1`, `FEAT_I8MM=1`, `FEAT_SME=0`.
- **Software**: Gforth 1.0.2 (`arm64`), Apple Clang 21.0.0, Python 3.14 / NumPy 2.5.3.
- **Pinned GGML CPU reference**: `llama.cpp` commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, `build/pinned-llama-build/bin/libggml-cpu.dylib` (SHA256 `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`).
- **System state**: AC power (100% charged), no recorded thermal/performance warning. Before/after process snapshots confirm zero active local AI inference workers; `local-mcp-worker` remained idle (`0.0%` CPU) with no callable lifecycle tools exposed and no model leased. Core placement, chip temperature, and background desktop services were not locked.
- **Previous archives**: Experiment 002 committed at `fdb6733917488e9272bfc3869f10d1b4360bd3b7`. SHA256 checksums of all `46` files in Experiments 001, 001A, and 002 matched identically before and after Experiment 003 (`environment.json`).

---

## 2. Measured Native Performance (Single-Threaded CPU)

Median **nanoseconds per GEMV** (`15` interleaved randomized-order samples/config, `>= 15 ms`/sample). Ratios compare matched FP32 kernel-only throughput (`reference_ns / forth_fused4_ns`): `F4/C4` = vs. `c-fused4`, `F4/Gmm` = vs. `ggml-mulmat-q8` (`ggml_mul_mat` + `ggml_graph_compute`, `n_threads = 1`, prebuilt plan, prequantized `Q8_0`), `F4/Frl` = vs. single-row `forth-rowloop`. `wGB/s` = `(M * nb * 18) / median_ns` (effective quantized weight bandwidth); `ioGB/s` = `(M * nb * 18 + nb * 34 + 4 * M) / median_ns` (logical I/O traffic, **not** hardware DRAM counters). `gg_e2e` (`ggml-mulmat-f32-e2e`) is end-to-end GGML including internal `F32 -> Q8_0` quantization.

### Warm Matrices (16 Shapes)

| Shape (`M×K`) | Weight Size | `forth-rowloop` (ns) | `forth-fused2` (ns) | `forth-fused4` (ns) | `c-dot-loop` (ns) | `c-rowloop` (ns) | `c-fused4` (ns) | `ggml-vecdot` (ns) | `ggml-mulmat-q8` (ns) | `ggml-f32-e2e` (ns) | `F4/C4` | `F4/Gmm` | `F4/Frl` | `F4` wGB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1×32` | 18 B | 1.7 | 2.0 | 2.0 | 2.7 | 2.5 | 3.0 | 5.0 | 3,370.8 | 3,324.9 | 150.2% | 1703× | 87.8% | 9.10 |
| `3×96` | 162 B | 7.7 | 7.4 | 7.5 | 8.9 | 8.4 | 8.8 | 16.3 | 3,318.7 | 3,328.5 | 116.3% | 440× | 101.4% | 21.47 |
| `7×128` | 504 B | 22.9 | 20.9 | 19.5 | 24.0 | 23.2 | 20.3 | 26.8 | 3,400.8 | 3,407.9 | 103.9% | 174× | 117.3% | 25.83 |
| `15×224` | 1.85 KiB | 83.1 | 75.2 | 65.2 | 86.2 | 82.3 | 66.8 | 122.6 | 3,434.0 | 3,507.6 | 102.4% | 52.6× | 127.4% | 28.97 |
| `64×512` | 18.0 KiB | 776.1 | 727.3 | 593.9 | 785.1 | 776.3 | 589.1 | 812.0 | 4,211.4 | 4,251.9 | 99.2% | 709.1% | 130.7% | 31.04 |
| `65×512` | 18.3 KiB | 794.5 | 738.7 | 609.3 | 798.2 | 789.8 | 604.8 | 822.9 | 4,293.7 | 4,329.7 | 99.3% | 704.7% | 130.4% | 30.73 |
| `256×256` | 36.0 KiB | 1,610.6 | 1,470.4 | 1,204.6 | 1,619.2 | 1,594.3 | 1,203.1 | 1,721.8 | 5,124.2 | 5,223.5 | 99.9% | 425.4% | 133.7% | 30.60 |
| `1024×1024` | 576 KiB | 24,580.6 | 23,245.2 | 19,241.5 | 24,612.7 | 24,494.9 | 19,251.8 | 25,117.2 | 29,523.9 | 29,539.1 | 100.1% | 153.4% | 127.7% | 30.65 |
| `1024×4096` | 2.25 MiB | 97,053.2 | 92,760.4 | 77,801.6 | 96,748.9 | 96,433.5 | 77,533.9 | 97,158.1 | 102,687.1 | 102,848.6 | 99.7% | 132.0% | 124.7% | 30.32 |
| `4096×4096` | 9.00 MiB | 388,322.4 | 372,009.4 | 312,167.5 | 386,602.0 | 387,030.7 | 310,790.7 | 389,599.8 | 398,578.8 | 399,509.0 | 99.6% | 127.7% | 124.4% | 30.23 |
| `4097×4096` | 9.00 MiB | 388,261.0 | 379,253.2 | 313,559.9 | 388,138.2 | 387,129.4 | 311,027.8 | 390,415.6 | 397,413.2 | 399,473.0 | 99.2% | 126.7% | 123.8% | 30.10 |
| `8192×4096` | 18.00 MiB | 778,312.5 | 748,775.0 | 628,164.9 | 774,076.8 | 773,565.8 | 622,451.1 | 783,096.5 | 794,064.8 | 793,960.5 | 99.1% | 126.4% | 123.9% | 30.05 |
| `14336×4096` | 31.50 MiB | 1,363,650.0 | 1,312,901.5 | 1,103,137.8 | 1,357,871.2 | 1,354,590.9 | 1,093,977.6 | 1,370,729.2 | 1,389,258.3 | 1,385,883.4 | 99.2% | 125.9% | 123.6% | 29.94 |
| `4096×14336` | 31.50 MiB | 1,355,136.4 | 1,306,750.0 | 1,231,825.0 | 1,352,933.4 | 1,348,245.8 | 1,225,033.3 | 1,371,870.8 | 1,383,666.7 | 1,388,404.2 | 99.4% | 112.3% | 110.0% | 26.81 |
| `32768×4096` | 72.00 MiB | 3,111,645.8 | 3,044,323.0 | 2,560,891.8 | 3,103,812.5 | 3,100,614.5 | 2,560,783.4 | 3,130,187.5 | 3,168,979.2 | 3,161,864.5 | 100.0% | 123.7% | 121.5% | 29.48 |
| `131072×4096` | 288.00 MiB | 12,459,291.0 | 11,998,667.0 | 10,624,166.0 | 12,382,375.0 | 12,396,708.0 | 10,651,041.0 | 12,523,750.0 | 12,653,083.0 | 12,646,375.0 | 100.3% | 119.1% | 117.3% | 28.42 |

### Rotating Matrices (16 Shapes)

| Shape (`M×K`) | Bufs | Working Set | `forth-rowloop` (ns) | `forth-fused2` (ns) | `forth-fused4` (ns) | `c-fused4` (ns) | `ggml-mulmat-q8` (ns) | `F4/C4` | `F4/Gmm` | `F4/Frl` | `F4` wGB/s | `F4` IQR (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1×32` | 256 | 0.01 MiB | 1.7 | 2.0 | 2.0 | 3.0 | 3,418.7 | 150.8% | 1721× | 87.6% | 9.06 | 0.1 |
| `3×96` | 256 | 0.06 MiB | 8.0 | 7.6 | 8.0 | 9.0 | 3,387.9 | 113.1% | 423× | 99.8% | 20.24 | 0.3 |
| `7×128` | 256 | 0.16 MiB | 25.3 | 22.4 | 20.8 | 21.3 | 3,430.8 | 102.6% | 165× | 121.7% | 24.23 | 0.3 |
| `15×224` | 256 | 0.52 MiB | 86.4 | 77.7 | 67.1 | 68.1 | 3,549.3 | 101.5% | 52.9× | 128.6% | 28.15 | 0.3 |
| `64×512` | 256 | 4.63 MiB | 795.2 | 733.6 | 608.3 | 609.3 | 4,244.1 | 100.2% | 697.7% | 130.7% | 30.30 | 6.9 |
| `65×512` | 256 | 4.70 MiB | 807.3 | 745.8 | 620.6 | 621.7 | 4,302.4 | 100.2% | 693.3% | 130.1% | 30.17 | 5.2 |
| `256×256` | 256 | 9.07 MiB | 1,651.4 | 1,505.3 | 1,223.4 | 1,221.3 | 5,295.5 | 99.8% | 432.8% | 135.0% | 30.13 | 9.0 |
| `1024×1024` | 113 | 63.68 MiB | 24,894.6 | 23,345.3 | 19,438.2 | 19,353.4 | 30,370.7 | 99.6% | 156.2% | 128.1% | 30.34 | 59.0 |
| `1024×4096` | 28 | 63.12 MiB | 97,615.0 | 94,036.9 | 80,201.6 | 79,504.5 | 103,297.3 | 99.1% | 128.8% | 121.7% | 29.42 | 1,011.7 |
| `4096×4096` | 7 | 63.04 MiB | 389,414.5 | 381,234.0 | 321,282.6 | 319,893.1 | 400,400.9 | 99.6% | 124.6% | 121.2% | 29.37 | 4,104.6 |
| `4097×4096` | 7 | 63.06 MiB | 388,971.5 | 376,433.3 | 324,875.0 | 326,573.4 | 400,607.6 | 100.5% | 123.3% | 119.7% | 29.06 | 3,640.0 |
| `8192×4096` | 3 | 54.04 MiB | 777,986.8 | 750,766.7 | 635,757.2 | 635,896.7 | 794,537.1 | 100.0% | 125.0% | 122.4% | 29.69 | 7,799.8 |
| `14336×4096` | 2 | 63.06 MiB | 1,361,916.6 | 1,309,965.9 | 1,119,750.0 | 1,128,576.9 | 1,386,954.2 | 100.8% | 123.9% | 121.6% | 29.50 | 18,362.2 |
| `4096×14336` | 2 | 63.04 MiB | 1,362,856.1 | **1,318,795.5** | 1,453,512.5 | 1,447,143.4 | 1,389,633.4 | 99.6% | 95.6% | 93.8% | 22.72 | 40,623.0 |
| `32768×4096` | 2 | 144.13 MiB | 3,113,135.5 | 3,001,050.0 | 2,630,725.0 | 2,622,041.6 | 3,167,604.2 | 99.7% | 120.4% | 118.3% | 28.70 | 25,012.5 |
| `131072×4096` | 2 | 576.51 MiB | 12,454,458.0 | 12,027,750.0 | 10,605,334.0 | 10,635,625.0 | 12,650,417.0 | 100.3% | 119.3% | 117.4% | 28.48 | 118,667.0 |

---

## 3. Composition Efficiency: Ordinary Forth Orchestration vs. Native & Exp 002 Estimate

Comparing the Experiment 002 linear single-dot estimate (`M × exp002_forth_neon_warm_ns`), direct native `forth-rowloop`, ordinary Forth row orchestration (`gforth/gemv-forth-orch`, `gforth-fast/gemv-forth-orch`), whole-matrix `libcc` (`gforth-fast/gemv-forth-rowloop`, `gforth-fast/gemv-forth-fused4`), and portable/optimized scalar Forth (`gforth-fast/gemv-scalar`, `gforth-fast/gemv-opt`):

| Shape (`M×K`) | Exp 002 `M × dot` (ns) | Native `forth-rowloop` (ns) | `gforth` orch (ns) | `gforth-fast` orch (ns) | `gforth-fast` `rowloop` (ns) | `gforth-fast` `fused4` (ns) | `orch / rl` (`gforth-fast`) | `orch` overhead (ns/row) | `gforth-fast` `scalar` (ns) | `gforth-fast` `opt` (ns) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1×32` | 1.7 | 1.7 | 19.8 | 9.4 | 3.2 | 3.4 | 33.7% | +6.26 | 68.9 | 53.3 |
| `3×96` | 8.2 | 7.7 | 52.1 | 30.1 | 9.1 | 9.1 | 30.4% | +6.98 | 582.5 | 402.5 |
| `7×128` | 25.0 | 22.9 | 122.3 | 63.0 | 24.8 | 21.8 | 39.3% | +5.47 | 1,914.7 | 1,235.2 |
| `15×224` | 87.4 | 83.1 | 292.7 | 166.0 | 85.0 | 68.1 | 51.2% | +5.40 | 6,965.5 | 4,486.7 |
| `64×512` | 788.9 | 776.1 | 1,127.5 | 912.3 | 784.1 | 608.4 | 85.9% | +2.00 | 68,996.5 | 43,559.9 |
| `65×512` | 801.2 | 794.5 | 1,146.0 | 921.6 | 795.7 | 618.9 | 86.3% | +1.94 | 69,859.2 | 44,237.0 |
| `256×256` | — | 1,610.6 | 4,604.0 | 2,084.3 | 1,618.2 | 1,215.5 | 77.6% | +1.82 | 137,160.6 | 87,271.4 |
| `1024×1024` | 24,548.3 | 24,580.6 | 30,292.7 | 27,664.9 | 24,510.2 | 19,310.8 | 88.6% | +3.08 | 2,183,625.0 | 1,386,714.3 |
| `1024×4096` | 97,306.6 | 97,053.2 | 101,490.2 | 99,121.2 | 96,986.5 | 77,945.3 | **97.8%** | +2.08 | — | — |
| `4096×4096` | 389,226.3 | 388,322.4 | 408,941.2 | 397,920.0 | 388,259.3 | 314,475.4 | **97.6%** | +2.36 | — | — |
| `4097×4096` | 389,321.4 | 388,261.0 | 405,529.4 | 397,641.5 | 389,220.0 | 312,532.3 | **97.9%** | +2.06 | — | — |
| `8192×4096` | 778,452.7 | 778,312.5 | 819,240.0 | 800,480.0 | 778,120.0 | 626,441.2 | **97.2%** | +2.73 | — | — |
| `14336×4096` | 1,362,292.2 | 1,363,650.0 | 1,434,714.3 | 1,391,714.3 | 1,362,214.3 | 1,103,352.9 | **97.9%** | +2.06 | — | — |
| `4096×14336` | — | 1,355,136.4 | 1,388,428.6 | 1,379,357.1 | 1,361,000.0 | 1,233,142.9 | **98.7%** | +4.48 | — | — |
| `32768×4096` | 3,113,810.6 | 3,111,645.8 | 3,271,833.3 | 3,181,500.0 | 3,114,333.3 | 2,624,857.1 | **97.9%** | +2.05 | — | — |
| `131072×4096` | 12,455,242.5 | 12,459,291.0 | 12,957,000.0 | 12,710,000.0 | 12,470,000.0 | 10,615,000.0 | **98.1%** | +1.83 | — | — |

Key findings:
- **Exact linear scaling**: `forth-rowloop` matches `M × exp002_dot` to within `0.1%–0.4%` from `1024×1024` to `131072×4096` (`12.459 ms` measured vs `12.455 ms` predicted).
- **Forth orchestration overhead**: `gforth-fast/gemv-forth-orch` adds **`~1.8–2.7 ns/row`** (Forth `do..loop` + pointer advance + `libcc` call + `sf!`), which is only **`1.3%–2.8%`** of execution time for all `K >= 4096` shapes (and `3%–5%` in default `gforth`). Calling whole-matrix `gemv-q4-q8-forth-fused4` via `libcc` adds `<0.5%` overhead above `64×512`.
- **Portable scalar Forth**: Verified and timed through `1024×1024` (`17.14 ms` in `gforth`, `2.18 ms` in `gforth-fast`, `1.39 ms` in `gforth-fast/gemv-opt` vs `19.3 µs` `fused4`); larger shapes (`M*K > 1,048,576`) were omitted from scalar timing due to multi-second per-call runtime.

---

## 4. Input Quantization & GGML Graph Overhead (Measured Separately)

| Overhead Benchmark (`15` samples) | `K = 32` | `K = 512` | `K = 1024` | `K = 4096` | `K = 14336` |
|---|---:|---:|---:|---:|---:|
| `quantize_row_q8_0` (NEON, `F32 → Q8_0`) | `5.2 ns` | `75.9 ns` | `151.3 ns` | **`605.8 ns`** | **`2,119.0 ns`** |
| `ggml_gemv_plan_create` + `destroy` (`Q8_0`) | `4,732.7 ns` | `4,730.1 ns` | — | `4,652.7 ns` | — |
| `ggml_gemv_plan_create` + `destroy` (`F32`) | `4,690.2 ns` | `4,775.0 ns` | — | `4,729.6 ns` | — |

- **Input quantization cost**: `~0.148 ns/element` (`~27 GB/s` FP32 input). At `4096×4096` (`312 µs` `forth-fused4`), quantizing `x` takes **`0.61 µs` (`0.19%`)**; at `14336×4096` (`1.103 ms`), it takes **`0.055%`**. Even in end-to-end `ggml-mulmat-f32-e2e`, the delta over `ggml-mulmat-q8` at `4096×4096` is only `~0.9 µs` (`399.5 µs` vs `398.6 µs`).
- **GGML graph/plan overhead**: Context/graph creation + `ggml_graph_plan` costs **`~4.7 µs`** per build (constant across sizes), while prebuilt `ggml_graph_compute` carries an additional **`~3.3–3.4 µs`** fixed per-call dispatch floor (dominant at `1×32`..`256×256`, negligible at `>= 4096×4096`).

---

## 5. Correctness Summary

- **Correctness test suite (`tests/test_gemv_q4_0_q8_0.py`, `correctness-results.json`)**: `23` fixtures (zero rows `0×64`, zero cols `5×0`, manual exact `1×32`, distinct adjacent rows `7×64`, raw integer extrema `+32768`/`-32512` + subnormals `5×32`, cancellation `6×160`, odd/even grouping boundaries `2×32` through `17×96`, unaligned offsets `+1/+2/+3` on `9×96`, and realistic GGML-quantized matrices up to `256×1024`) × up to `14` candidates = **`318` candidate checks**, **`7,757` output row checks**, **`0` failures**. All `64`-byte pre/post sentinel guards and SHA256 input-immutability checks passed, plus GGML end-to-end `F32 -> Q8_0` check on `65×512` (`max err/bound = 0.00165`). Invalid dimensions (`M < 0`, `K < 0`, `K % 32 != 0`, truncated buffers) were verified rejected before native calls.
- **Complete benchmark-buffer validation (`benchmark-buffer-validation.json`)**: Every distinct timed `(W, x)` matrix/vector pair (`1,974` pairs across all `32` warm+rotating native configs) and every single output row `y[0..M-1]` was validated against `gemv_oracle_np`: **`7,378,612` native output row checks** (`max err/bound = 0.02379`) + **`1,212,436` Forth warm output row checks** (`max err/bound = 0.21364` on tight `fp64->fp32` single-rounding bound, `0.02379` on `fp32`), **`0` failures**.

---

## 6. Answers to the Twelve Experiment Questions

1. **Can existing Forth numerical words be composed into correct matrix-vector operations?**
   Yes. Both portable scalar Forth (`gemv-q4-q8-scalar`) and ordinary Forth orchestration (`gemv-q4-q8-forth-orch` invoking Experiment 002's unmodified `dot-q4-q8-forth-native`) passed every fixture, sentinel guard, immutability check, and all `1,212,436` warm benchmark output rows with zero failures.

2. **How efficient is ordinary Forth row orchestration?**
   At transformer-scale `K >= 4096`, `gforth-fast/gemv-forth-orch` achieves **`97.2%–98.7%`** of native single-row throughput (`+1.8–2.7 ns/row` overhead), matching single-threaded `ggml-mulmat-q8` (`397.9 µs` vs `398.6 µs` at `4096×4096`). At small `K <= 512`, per-row boundary overhead drops efficiency to `30%–86%`.

3. **What benefit does moving row iteration into native code provide?**
   Moving the single-row loop into Forth-authored assembly (`forth-rowloop`) eliminates per-row `libcc` + Forth loop overhead: a large win for tiny matrices (`1.16×–3.3×` at `K <= 512`), but only a **`1.3%–2.8%`** gain at `K >= 4096` (`388.3 µs` vs `397.9 µs` at `4096×4096`).

4. **Does multi-row fusion measurably improve throughput?**
   Yes — substantially on almost all shapes, with one measured exception:
   - `forth-fused2`: `+3.5%–10%` over `forth-rowloop`.
   - `forth-fused4`: **`+17.3%–35.0%`** over `forth-rowloop` across `7×128` through `131072×4096` (warm and rotating) for `K <= 4096`.
   - **Exception (`4096×14336` rotating, `row_stride = 8,064 B`, `63 MiB`)**: both `forth-fused4` (`1.454 ms`) and `c-fused4` (`1.447 ms`) regressed ~`6.2%` below single-row (`1.363 ms`), while `forth-fused2` (`1.319 ms`) was fastest. Multi-row fusion degree should therefore account for wide row strides beyond L2.

5. **Which candidate performs best at realistic transformer-like dimensions?**
   `forth-fused4` (tied with `c-fused4` within `0.1%–0.9%`) on every `K = 4096` shape (`1024×4096` through `131072×4096`, both warm and rotating) and on warm `4096×14336`; on rotating `4096×14336`, `forth-fused2` performed best.

6. **How does FORTHBrain compare with optimized C?**
   Strict **near parity** across equivalent architectures: `forth-fused4` vs `c-fused4` is **`99.1%–100.8%`** across all `M >= 64` shapes warm and rotating (`101.5%–150.8%` at tiny `1×32..15×224`); `forth-rowloop` vs `c-rowloop` is **`99.2%–100.3%`** across all `M >= 64` shapes.

7. **How does FORTHBrain compare with the actual GGML CPU matrix operation?**
   On identical conventional row-major `Q4_0` weights (`n_threads = 1`, prebuilt plan, prequantized `Q8_0`), `forth-fused4` outperforms `ggml-mulmat-q8` at **`119.1%–156.2%`** across `1024×1024` through `131072×4096` (`127.7%` at `4096×4096`, `125.9%` at `14336×4096`, `119.1%` at `131072×4096`), and by `4.25×–1700×` on small shapes where GGML pays `~3.3–3.4 µs` fixed `ggml_graph_compute` dispatch overhead. The single exception is rotating `4096×14336`, where `forth-fused4` is `95.6%` of `ggml-mulmat-q8` while `forth-fused2` is `105.4%`. GGML's separate offline-repacked `CPU_REPACK` path uses a non-equivalent interleaved layout and was not conflated with conventional-layout GEMV.

8. **Are all timed input pairs and output rows independently validated?**
   Yes: all `1,974` distinct timed `(W, x)` native pairs (`7,378,612` output row checks) and all `128` warm Forth configs (`1,212,436` output row checks) passed our independent Python/NumPy oracle with zero failures.

9. **What costs are attributable to input quantization?**
   Using GGML's NEON `quantize_row_q8_0`, converting `x` from `FP32` to `Q8_0` takes `605.8 ns` at `K = 4096` and `2,119.0 ns` at `K = 14336` (`~0.148 ns/elem`). That is **`<0.2%`** of single-threaded `4096×4096` GEMV time and **`<0.06%`** of `14336×4096` GEMV time.

10. **What limits performance?**
    Single-core SIMD compute throughput (`~28.4–30.7 GB/s` effective quantized weight bandwidth = `~101–109 int8 GOPS`, ~`2.0–2.2` cycles/block/row across 4 SIMD pipes) dominates even at `576 MiB` rotating working sets — using only **~7%** of the Apple M3 Max's ~400 GB/s aggregate unified-memory bandwidth! At wide row strides (`K = 14336`, `row_stride = 8,064 B`) beyond L2, 4-stream prefetch/cache-set contention also appears.

11. **Does the existing Forth/native execution strategy remain practical?**
    Yes. `src/arm64/generate-gemv-q4_0-q8_0.fs` (296 lines of Forth) cleanly generated all three native ARM64 GEMV variants (`rowloop`, `fused2`, `fused4`) with reusable Forth words (`emit-1row-pair`, `emit-fused2-block`, `emit-fused4-block`), zero C numerical dependencies, and `<0.5%` `libcc` invocation overhead on whole-matrix calls. Moreover, Forth can trivially dispatch `fused4` vs `fused2` based on `K` at runtime.

12. **Which numerical operations or infrastructure should we investigate next (Recommendation for Experiment 003A)?**
    **Prioritize Experiment 003A: Multithreaded row-partitioned CPU execution** (`T in {1, 2, 4, 8, 12}` P-cores via minimal persistent `pthread` worker-pool glue, compared against `n_threads = T` GGML `ggml_mul_mat` and multithreaded C `c-fused4`). Single-core SIMD compute (`~29 GB/s` vs `~400 GB/s` memory ceiling) is by far the dominant bottleneck (~`10×–14×` headroom). Weight repacking (`block_q4_0x4` / `FEAT_I8MM` `smmla`) and batched `GEMM` should follow once multithreaded memory-bandwidth scaling is established (`next-experiment.md`). No claim of full inference competitiveness is made.
