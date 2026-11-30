# Experiment 003A Methodology — Parallel CPU Q4_0 × Q8_0 GEMV

## 1. Candidates and Matched Interfaces

All primary GEMV candidates compute `y = W × x` on identical conventional row-major `block_q4_0` weights `W` (`M × K`), shared `block_q8_0` activation `x` (`K`), and FP32 output `y` (`M`):

- **Candidate A (Single-thread baseline)**: `T = 1` fast path invoking Experiment 003's unmodified Forth-authored native kernels (`rowloop`, `fused2`, `fused4`) with zero worker synchronization.
- **Candidate B (Temporary workers)**: `gemv-q4-q8-temp-workers` in `src/parallel-gemv-q4_0-q8_0.fs` — spawns `T - 1` fresh Gforth pthreads per GEMV call and joins them afterward (quantifying thread creation/teardown cost).
- **Candidate C & D (Persistent Forth worker pool + kernel selection)**: `src/parallel-gemv-q4_0-q8_0.fs` under `gforth-fast` running `forth-pool/rowloop`, `forth-pool/fused2`, and `forth-pool/fused4` across `T in {1, 2, 4, 6, 8, 12, 16}` in bounded hybrid mode (`spin = 5000`), plus pure blocking mode (`spin = 0`, `forth-pool/fused4-blocking`) on five representative shapes (`64×512`, `1024×4096`, `4096×4096`, `14336×4096`, `131072×4096`).
- **Candidate E (Independent C persistent pool)**: `reference/parallel-gemv-c.c` — independent POSIX `pthread` worker pool with Dekker bounded spin-then-block (`spin = 5000`) and blocking (`spin = 0`), running competitive C NEON+SDOT kernels (`c-pool/rowloop`, `c-pool/fused2`, `c-pool/fused4`).
- **Candidate F (Actual multithreaded GGML)**: `reference/ggml-parallel-driver.c` — persistent `ggml_threadpool_new(&tpp)` (`n_threads = T`, default GGML `poll = 50`) attached to `ggml_cplan`, running both prequantized `ggml-mt-q8` (kernel-only) and end-to-end `ggml-mt-f32-e2e` (FP32 activation quantized internally per call, separately labeled).

## 2. Independent Correctness and Concurrency Stress Testing

- Reuses Experiment 003's independent Python/NumPy oracle (`tests/oracle_gemv_q4_0_q8_0.py`) and predeclared per-row bounds (`gemv_row_fp32_bounds`, `gemv_row_fp64_to_fp32_bounds`).
- `tests/test_parallel_gemv.py` verifies:
  - Edge cases: `M = 0`, `K = 0`, `T = 1`, `M < T` (`1×32`, `3×96`, `7×128` at `T = 8, 12, 16` -> empty worker assignments), odd rows (`15×224`, `65×512`, `129×256`, `257×512`), both partitioners, all 3 native kernels + portable `gemv-q4-q8-scalar` substitution, blocking & hybrid modes, temporary workers, `64`-byte pre/post output sentinels, SHA256 input immutability, and `pool-busy` non-reentrancy rejection.
  - Stress test: `200` rapid randomized-shape/kernel dispatches across `8` pool create/destroy cycles (`T = 4, 8, 12, 16` × `spin = 0, 5000`), pre-filling `y` with `0xFF` (`NaN`) before every call to catch missed rows, with a `120 s` deadlock watchdog.
  - Race detection: `reference/parallel-gemv-c.c` compiled with `-fsanitize=thread` (TSan) verified zero data races across `240` dispatches (`T = 4, 8, 12` × blocking/hybrid). Prebuilt Gforth binary lacks TSan instrumentation (explicit limitation).
- **Complete benchmark-buffer validation (`benchmark-buffer-validation.json`)**: outside all timed regions, every single distinct timed `(W_j, x_j)` pair (`41` pairs across `16` warm+rotating configs) and every single output row `y[0..M-1]` (`4,370,631` row checks) is validated at `T = 8` across all Forth, C, and GGML candidates.

## 3. Infrastructure, Bandwidth, and Scaling Measurements

- **Worker counts**: `1, 2, 4, 6, 8, 12, 16` (target M3 Max topology: `12` P-cores in two 6-core `16 MiB` L2 clusters + `4` E-cores sharing `4 MiB` L2).
- **Separate infrastructure benchmarks (`synchronization-results.csv`, `15` samples/config)**:
  - Pool create+destroy (`Forth`, `C`, `GGML`).
  - Empty-task persistent dispatch (`Forth` & `C`, blocking vs hybrid).
  - Temporary per-call worker GEMV (`64×512`, `1024×1024`, `4096×4096`, `14336×4096` at `T = 4, 8`).
  - Independent `256 MiB` multi-threaded NEON read-only memory bandwidth probe (`QoS = 0` and `QOS_CLASS_USER_INITIATED`) across `T = 1..16`.
- **Workloads (`15` samples/config, targeting `>= 12 ms`/sample)**:
  - `10` warm shapes: `64×512`, `256×256`, `1024×1024`, `1024×4096`, `4096×4096`, `4097×4096`, `14336×4096`, `4096×14336`, `32768×4096`, `131072×4096`.
  - `6` rotating shapes: `1024×4096` (`16` bufs, `36 MiB`), `4096×4096` (`7` bufs, `63 MiB`), `14336×4096` (`2` bufs, `63 MiB`), `4096×14336` (`2` bufs, `63 MiB`), `32768×4096` (`2` bufs, `144 MiB`), `131072×4096` (`2` bufs, `576 MiB`).
- **Metrics**: median, min, max, inclusive-quartile IQR, `speedup_vs_1t = median_1T / median_T`, `parallel_efficiency = speedup_vs_1t / T`, `effective_weight_gbs = (M * nb * 18) / median_ns`, `effective_io_gbs = (M * nb * 18 + nb * 34 + 4 * M) / median_ns`, and matched-`T` ratios vs C and GGML. Physical DRAM bus traffic is distinguished from logical weight throughput; warm/rotating labels do not assert hardware-counter-verified cache residency.
- **Note on spin-duration calibration**: Both Forth and C pools used `spin_limit = 5000` loop iterations, but `5000` C `yield` iterations execute much faster (~`2–3 µs`) than `5000` threaded-Forth iterations (~`20–30 µs`), causing C workers to fall back into `pthread_cond_wait` earlier on short-latency shapes (`64×512`..`4096×4096`). This difference is treated as a spin-window calibration effect, not an inherent Forth synchronization advantage.
