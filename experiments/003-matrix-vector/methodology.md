# Experiment 003 Methodology — Q4_0 × Q8_0 Quantized Matrix-Vector Multiplication

## 1. Operation, Layout, and Precision Modes

All candidates compute `y = W × x` where `W` is an `M × K` row-major `block_q4_0` matrix (`nb = K / 32`, row stride `nb * 18` bytes), `x` is a shared `K`-element `block_q8_0` vector (`nb * 34` bytes), and `y` is an `M`-element contiguous IEEE 754 binary32 (`float`) output vector (`4 * M` bytes). See [`matrix-layout.md`](matrix-layout.md) for stack effects, alignment, aliasing, and zero-size specifications.

| Candidate | Scope | Arithmetic Mode | Description |
|---|---|---|---|
| `gforth*/gemv-scalar` | Kernel-only | FP64 accum → FP32 store | Portable scalar Forth row loop calling `dot-q4-q8` (`src/gemv-q4_0-q8_0.fs`) |
| `gforth*/gemv-opt` | Kernel-only | FP64 accum → FP32 store | Ordinary Forth row loop calling `dot-q4-q8-opt` |
| `gforth*/gemv-forth-orch` | Kernel-only | FP32 NEON+SDOT | **Candidate A**: ordinary Forth row loop calling unmodified Exp 002 `dot-q4-q8-forth-native` (`libcc`) |
| `forth-rowloop` / `gforth*/gemv-forth-rowloop` | Kernel-only | FP32 NEON+SDOT | **Candidate B**: Forth-authored ARM64 whole-matrix single-row loop (`src/arm64/generate-gemv-q4_0-q8_0.fs`) |
| `forth-fused2` | Kernel-only | FP32 NEON+SDOT | **Candidate C (2-row)**: Forth-authored ARM64 2-row fused kernel sharing `x` loads & `d_x` |
| `forth-fused4` / `gforth*/gemv-forth-fused4` | Kernel-only | FP32 NEON+SDOT | **Candidate C (4-row)**: Forth-authored ARM64 4-row fused kernel sharing `x` + horizontal `addp`/`scvtf`/`fcvtl`/`fmla` |
| `c-dot-loop` | Kernel-only | FP32 NEON+SDOT | Independent C loop calling `noinline` single-row C NEON dot (`reference/gemv-q4_0-q8_0.c`) |
| `c-rowloop` | Kernel-only | FP32 NEON+SDOT | Independent C whole-matrix single-row NEON loop |
| `c-fused4` | Kernel-only | FP32 NEON+SDOT | Independent C 4-row fused NEON+SDOT (`vpaddq_s32` + `vcvt_f32_f16` + `vfmaq_f32`) |
| `ggml-vecdot-loop` | Kernel-only | FP32 NEON+SDOT | Pinned GGML repeated single-row `ggml_vec_dot_q4_0_q8_0(..., nrc=1)` (`reference/ggml-gemv-driver.c`) |
| `ggml-mulmat-q8` | Kernel-only | FP32 NEON+SDOT | Pinned GGML `ggml_mul_mat(W_q4_0, x_q8_0)` + `ggml_graph_compute(..., n_threads=1)` (prebuilt plan) |
| `ggml-mulmat-f32-e2e` | End-to-end | FP32→Q8_0 + SDOT | Pinned GGML `ggml_mul_mat(W_q4_0, x_f32)` + `ggml_graph_compute(..., n_threads=1)` (prebuilt plan) |

## 2. Independent Oracle and Correctness Validation

- `tests/oracle_gemv_q4_0_q8_0.py` extends Experiment 002's independent decoder (`tests/oracle_q4_0_q8_0.py`) without calling Forth or GGML decoders.
- For each row `r in 0..M-1`, `gemv_oracle_np` decodes raw Q4_0 nibbles and Q8_0 bytes, computes exact `int64` block dot products and exact `int64` absolute product sums, applies binary64 FP16 scales, and sums block contributions with exact `math.fsum` per row. On small/medium fixtures (`M * K <= 4096`), `gemv_oracle_np` is cross-checked bit-identically against pure-Python `gemv_oracle_py(..., check_elemwise=True)`.
- **Predeclared per-row tolerances** (unchanged from Experiment 002):
  - `S_r = max(sum_abs_blocks[r], sum_abs_elems[r])` (elementwise Higham conditioning scale accounting for intra-block SIMD cancellation).
  - FP32-accumulating candidates (`u = 2^-24`, `k = max(8, 2*nb + 8)`): `bound_f32 = max(1e-35, min(4*gamma_k, 1e-4) * S_r)`.
  - FP64-accumulated scalar Forth stored via `sf!`: `bound_f64_f32 = max(1e-35, (16*gamma_k(2^-53) + 2^-24) * S_r)`.
- **Guard and immutability checks (`tests/test_gemv_q4_0_q8_0.py`)**: `64`-byte sentinel regions (`0xA5`) before and after `y` detect out-of-bounds writes; SHA256 hashes before and after execution prove `W` and `x` are never modified.
- **Complete benchmark-buffer validation (`bench/run-gemv-q4_0-q8_0.py`)**: outside all timed regions, **every distinct timed `(W_j, x_j)` pair and every single output row `y[0..M-1]`** across all 32 `(shape, condition)` native configurations (`1,974` pairs, `7,378,612` row checks) and all `128` warm Forth configurations (`1,212,436` row checks) is validated against `gemv_oracle_np`.

## 3. Workloads and Timing Methodology

- **16 Matrix Shapes (`M × K`)**:
  - Small & odd/grouping boundaries: `1×32`, `3×96`, `7×128`, `15×224`, `64×512`, `65×512`, `256×256`.
  - Medium & transformer-like projections (representative of decoder projections, FFN up/gate/down projections, and 32K/128K vocabulary heads, without claiming equivalence to any specific model): `1024×1024`, `1024×4096`, `4096×4096`, `4097×4096`, `8192×4096`, `14336×4096`, `4096×14336`, `32768×4096`, `131072×4096`.
- **Datasets**: deterministic `N(0, 1)` binary32 tensors quantized with pinned GGML `quantize_row_q4_0_ref` and `quantize_row_q8_0_ref` outside timed regions (`SEED = 0xF047B003`). SHA256 digests cover all quantized `(W, x)` bytes.
- **Warm vs. Rotating**:
  - `warm`: `buffers = 1` across all 16 shapes (`18 B` to `288.0 MiB` weights).
  - `rotating`: `buffers = max(2, min(256, 64 MiB // weight_bytes))`, giving `256` buffers for small shapes, `~63–64 MiB` for medium shapes (`1024×1024` through `14336×4096`), `144 MiB` (`2` buffers) at `32768×4096`, and `576 MiB` (`2` buffers) at `131072×4096`. Cache eviction is not claimed for working sets smaller than L2/SLC.
- **Native timing**: `bench/timer-gemv-q4_0-q8_0.c` (`mach_absolute_time`, opaque function pointers, `y[i % M]` accumulated inside the loop plus complete `sum(y[0..M-1])` written to `volatile double observed` after the loop so every output element is observable). Per-candidate calibration targeting `>= 15 ms` per sample, warmup, and `15` interleaved randomized-order samples per configuration.
- **Separate overhead benchmarks**: `15` samples each for `quantize_row_q8_0` across all 9 distinct `K` values, and for `ggml_gemv_plan_create` + `ggml_gemv_plan_destroy` across `1×32`, `64×512`, `4096×4096`, and `131072×4096`.
- **Gforth timing**: persistent `gforth` and `gforth-fast` processes (`utime` batches targeting `~20 ms`, `15` samples/config, full `obs-sum` of `y[0..M-1]` printed each sample). `gemv-forth-orch`, `gemv-forth-rowloop`, and `gemv-forth-fused4` run on all 16 warm shapes; portable `gemv-scalar` and `gemv-opt` run on shapes with `M * K <= 1,048,576` (`1×32` through `1024×1024`; larger shapes omitted because a single `gforth/gemv-scalar` call at `4096×4096` would exceed `~270 ms` and `131072×4096` would exceed `~8.7 s` per call).
- **Bandwidth definitions**:
  - `effective_weight_gbs = (M * nb * 18) / median_ns`
  - `effective_io_gbs = (M * nb * 18 + nb * 34 + 4 * M) / median_ns`
  - Neither metric is equated with hardware DRAM traffic.
- **Compiler flags**:
  - Forth ARM64 assembly: `clang -c -arch arm64 -mcpu=native+dotprod`
  - Independent C NEON GEMV: `clang -O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64` (no `-ffast-math`)
  - GGML driver: `clang -O3 -arch arm64` linked against pinned `libggml-cpu.dylib` and `libggml-base.dylib` (`-O3 -DNDEBUG -mcpu=native+dotprod+i8mm+nosve+nosme`).
