# Proposed Experiment 003A — Multithreaded Quantized Q4_0 × Q8_0 Matrix-Vector Multiplication

## Recommendation: Prioritize Multithreaded Execution (Experiment 003A)

Experiment 003 established that single-threaded Forth-authored 4-row fused NEON+SDOT (`forth-fused4`) matches independent optimized C (`99.1%–100.8%`) and outperforms actual single-threaded GGML CPU `ggml_mul_mat` (`119%–132%` across `1024×4096` through `131072×4096`), yet achieves only **`28.4–30.7 GB/s`** effective quantized weight bandwidth on one core of the Apple M3 Max.

Because the M3 Max has **12 performance cores** (16 total cores) and **~400 GB/s** aggregate unified-memory bandwidth, single-threaded execution leaves **~90%+ of memory bandwidth idle** strictly because 1 core is SIMD compute-bound at ~2.0–2.2 cycles/block per row (`~105 int8 GOPS`).

Therefore, **Experiment 003A should investigate multithreaded row-partitioned CPU execution** before pursuing weight repacking or additional operators:

1. **Scope**:
   - Partition `M` output rows across `T` threads (`T in {1, 2, 4, 8, 12}`) using minimal, clearly separated POSIX `pthread` worker-pool dispatch glue (reusing persistent worker threads, zero per-call thread creation).
   - Keep 100% of numerical computation in the Forth-authored ARM64 kernels (`forth-fused4`, `forth-fused2`, `forth-rowloop`), with Forth selecting row chunks and kernel variant (e.g., `fused2` vs `fused4` at wide `K = 14336`).
   - Compare directly against pinned GGML `ggml_mul_mat` + `ggml_graph_compute` configured with identical `n_threads = T` (and matched threadpool reuse) and independent multithreaded C NEON (`c-fused4`).
2. **Key Questions for Experiment 003A**:
   - At how many P-cores (`4`? `8`? `12`?) does `forth-fused4` transition from SIMD compute-bound (`~30 GB/s` per core) to unified-memory DRAM bandwidth-bound (~`300–400 GB/s` aggregate) on `14336×4096`, `32768×4096`, and `131072×4096`?
   - What is the thread wakeup/barrier overhead on smaller projections (`1024×4096`, `4096×4096`)?
   - Does `forth-fused4` retain its advantage over un-repacked GGML `ggml_mul_mat` when both scale across 8–12 threads, or do both converge at the DRAM bandwidth ceiling?
3. **Follow-on after 003A (Experiment 003B / 004)**:
   - Once multithreaded bandwidth saturation is measured, test whether offline weight repacking (`block_q4_0x4` / `FEAT_I8MM` `smmla`, compared against GGML's `CPU_REPACK` backend) reduces core count needed to saturate DRAM or speeds up batched prompt-processing (`GEMM`, `batch > 1`).
   - Independently, evaluate a **4-row native dot primitive** invoked from an ordinary Forth orchestration loop (`step 4` in Forth) to measure whether Forth-level multi-row orchestration achieves `<0.5%` overhead while keeping full Forth programmability.
