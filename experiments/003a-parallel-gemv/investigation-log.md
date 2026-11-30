# Experiment 003A — Investigation Log

Chronological record of concurrency probes, real bugs caught and fixed, failed attempts, and scaling discoveries.

## 1. Gforth 1.0.2 `unix/pthread.fs` `join` Use-After-Free
- **Failure**: Initial persistent-pool probe crashed with `Invalid memory address` during `pool-shutdown` when calling Gforth's `join ( task -- )` across `4, 8, 12` workers.
- **Root cause**: In installed `unix/pthread.fs` (`gforth_thread`), `pthread_cleanup_pop(1)` calls `gforth_free_stacks(t)` before `pthread_exit`, freeing the `user_area` struct `t` that holds `pthread-id`. Calling `join` after a worker exits dereferences the freed `t`.
- **Fix**: Each worker sets `1 pthread-joinwait !` and stores `pthread-id @` into main-memory array `w-pthreads[tid]` before signaling `pool-ready`. `pool-destroy` joins directly on `w-pthreads[tid]` via `pthread_join`, never touching the freed `task` struct. Verified cleanly across 10+ consecutive init/destroy cycles up to `16` threads.

## 2. Gforth 1.0.2 `libcc` Lazy First-Call Resolution Race
- **Failure**: `test_03_forth_concurrency_stress_200_rapid_dispatches` timed out (`120 s` watchdog) on dispatch #1 (`65×512 gemv-q4-q8-forth-rowloop` at `nw = 4, spin = 0`).
- **Root cause**: `test_02` had run `nw = 1` first, resolving all three `libcc` bindings on the main thread. `test_03` started directly at `nw = 4`, so 4 worker threads simultaneously invoked an unresolved `libcc` `c-function` word (`gemv-q4-q8-forth-rowloop`), racing on Gforth's lazy `dlsym`/XT-patching path.
- **Fix**: Added `prewarm-gemv-xt` (`>r 0 0 0 0 32 r> execute` — safe `M = 0` no-op on the main thread) at load time and inside `pool-set-kernel`. Immediately afterward, all `200` rapid randomized dispatches passed in `0.275 s`. (Transient stack-depth typo `0 0 0 0 32 rot execute` vs `>r ... r> execute` was caught immediately by unit tests.)

## 3. Temporary Worker Benchmark Stack-Depth Typo
- **Failure**: First run of `bench/run-parallel-gemv.py` crashed (exit 139) in the `run-temp` helper because `3 pick` read an input buffer pointer instead of `nw` (at stack depth 5).
- **Fix**: Replaced `3 pick` with named Gforth locals `{ nw iters }`. Re-ran cleanly with zero failures.

## 4. Independent 256 MiB Read-Only Memory Bandwidth Ceiling (`~125 GB/s`)
- **Finding**: Our independent multi-threaded NEON `vld1q_u64` read-only reduction over `256 MiB` measured `84.1 GB/s` (`1T`), `123.5 GB/s` (`2T`), `124.8 GB/s` (`4T`), `125.3 GB/s` (`6T`), `124.0 GB/s` (`8T`), `123.2 GB/s` (`12T`), and `123.1 GB/s` (`16T`). Setting `QOS_CLASS_USER_INITIATED` produced identical numbers (`124.4 GB/s` at `8T`).
- **Significance**: Without this reference, comparing `128 GB/s` GEMV throughput against Apple's advertised 400 GB/s SoC peak would have misclassified `131072×4096` at `8T–12T` as "only 32% of peak bandwidth." Instead, the reference proves `125–128 GB/s` IS **~100% saturation of achievable CPU read-only DRAM bandwidth** on this M3 Max!

## 5. Kernel Preference Inversion Under Shared Memory-Bandwidth Saturation
- **Measured on `131072 × 4096` (`288 MiB` warm)**:
  - `1T` (compute-bound): `forth-fused4` = `10.62 ms` (`28.4 GB/s`) beats `forth-rowloop` = `13.35 ms` (`+25.7%`).
  - `4T` (approaching knee): `forth-fused4` = `3.20 ms` (`94.4 GB/s`) still edges `forth-rowloop` = `3.28 ms` (`+2.5%`).
  - `6T–12T` (DRAM bandwidth saturated at `~125–128 GB/s`): **`forth-rowloop` (`2.45 ms` at `6T`, `2.40 ms` at `8T`, `2.35 ms` / `128.3 GB/s` at `12T`) BEATS `forth-fused4` (`2.67 / 2.42 / 2.50 ms`) and matches/edges `ggml-mt-q8` (`2.52 / 2.41 / 2.38 ms`)**!
- **Cause**: Under DRAM bandwidth saturation, `1` linear sequential weight stream per core (`rowloop`) produces cleaner hardware prefetching than `4` concurrent strided streams per core (`fused4`). Meanwhile, in L2-resident workloads (`4096×4096` = `9 MiB`, `T = 1..8`), `forth-fused4` stays compute-bound and scales to `194–221 GB/s` (`48.6 µs` at `8T`, beating GGML's `56.1 µs`).

## 6. Spin-Window Calibration Difference (`c-pool` vs `forth-pool`) & Static vs Dynamic Scheduling at `T = 12`
- **Spin calibration**: Both `forth-pool` and `c-pool` used `spin_limit = 5000`. Because `5000` C `yield` iterations expire in `~2–3 µs` while `5000` threaded-Forth iterations last `~20–30 µs` (comparable to GGML's `poll = 50`), C workers frequently fell into `pthread_cond_wait` (`~23–35 µs` wakeup) on `64×512`..`4096×4096` at `T = 8..12`. This is a spin-duration tuning difference (easily matched in C by using a larger C spin count like `50,000`), not an inherent Forth sync advantage.
- **Static partitioning vs GGML dynamic chunking at `T = 12`**: On `4096×4096` (`9 MiB`) and `14336×4096` (`31.5 MiB`) at `T = 12`, GGML (`42.3 µs` and `177.5 µs`) outperformed both `forth-pool` (`49.2–65.9 µs` and `214.2 µs`) and `c-pool` (`80.0 µs` and `212.2–224.1 µs`). Because both Forth and C used static partitioning, any single OS-preempted thread at `T = 12` (all 12 P-cores busy) delays the whole barrier, whereas GGML dynamically steals `64`-row chunks via `atomic_fetch_add`.
- **Oversubscription cliff at `T = 16`**: Adding the 4 E-cores hurt all pools; GGML exhibited a severe regression on `32768×4096` (`1.91 ms` vs `0.51 ms` at `12T`) and `131072×4096` (`12.24 ms` warm / `5.73 ms` rotating vs `2.38–2.41 ms` at `12T`), whereas Forth and C degraded smoothly (~`10%–18%` slower than `12T`).
