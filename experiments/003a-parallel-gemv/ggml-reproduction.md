# Experiment 003A — Pinned Multithreaded GGML CPU Reference Reproduction

Reuses the isolated pinned GGML CPU build from Experiments 001A–003 (`llama.cpp` commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, `build/pinned-llama-build/bin/libggml-cpu.dylib`, SHA256 `7a2ea1e18989d1770382c22ade17e06b4ed9ff2246a0712e4a0f54841e74ec8d`).

## Verified Multithreaded GGML Execution Path (`ne11 = 1, n_threads = T`)

Inspected directly in `build/pinned-ggml-source/ggml/src/ggml-cpu/ggml-cpu.c` (lines 1264–1484, 3225–3464):

1. **Persistent threadpool (`ggml_threadpool_new`)**: `reference/ggml-parallel-driver.c` constructs a persistent `struct ggml_threadpool` via `ggml_threadpool_params_default(n_threads)` (`poll = 50`, hybrid polling + `pthread_cond_wait` fallback) and attaches it to `cplan.threadpool`. This avoids the disposable per-call threadpool overhead seen in Experiment 003 (`1×32` dropped from `3.37 µs` disposable to `~1.1–1.3 µs` persistent at `64×512`!).
2. **Row scheduling & work stealing**: For `nr1 = 1` (single activation vector), `ggml_compute_forward_mul_mat` selects `chunk_size = 64` rows (when `nchunk0 >= 4 * nth`, else `nth` chunks) and assigns chunks dynamically across threads using `atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed)`. Dynamic chunk stealing mitigates straggler delays when `T = 12` approaches full P-core utilization.
3. **Kernel executed**: Because `ne11 == 1` (`ne11 % 2 != 0`), GGML executes single-row `ggml_vec_dot_q4_0_q8_0(..., nrc = 1)` (`sdot.4s` 2-block NEON loop + `tbl`/`smull` 1-block tail) in 16-row sub-chunks. When `src1->type == GGML_TYPE_F32` (`ggml-mt-f32-e2e`), all threads collaboratively quantize slices of `src1` into `cplan.work_data` via NEON `quantize_row_q8_0` before a `ggml_barrier`.

## Experiment 003A Full Reproduction Commands

Run from repository root:

```sh
sh bench/build-parallel-gemv.sh
python3 -m unittest tests/test_parallel_gemv.py -v
python3 bench/run-parallel-gemv.py --samples 15 --min-ms 12
```

Concurrency probes (run standalone):

```sh
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast probes/probe-gforth-concurrency.fs
```
