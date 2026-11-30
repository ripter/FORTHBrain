# Proposed Experiment 004 — Dynamic Forth Work-Stealing + Batched Quantized Matrix Multiplication (`GEMM`) / Core Transformer Primitives

Experiment 003A demonstrated that a **100% pure-Forth persistent worker pool** (`src/parallel-gemv-q4_0-q8_0.fs`) saturates the Apple M3 Max's achievable **~125–128 GB/s** CPU read-only DRAM bandwidth ceiling (`131072×4096`: `2.35 ms` warm / `2.41 ms` rotating, matching multithreaded GGML `2.38–2.41 ms`), achieves up to **`6.5×–7.4×`** speedup (`194–221 GB/s` L2 weight BW) on `4096×4096` at `8` workers, and exposes two clear, evidence-backed engineering opportunities for Experiment 004:

## Option A (Recommended Next Step — Experiment 004): Batched Quantized Matrix-Matrix Multiplication (`GEMM`, `Y = W × X`, `batch > 1`) + Dynamic Forth Chunk Work-Stealing

1. **Why dynamic chunk stealing in Forth matters first (small, clean upgrade to `src/parallel-gemv-q4_0-q8_0.fs`)**:
   - Experiment 003A revealed that at `T = 12` on medium matrices (`4096×4096`, `14336×4096`), static row partitioning stalls on OS preemption stragglers, whereas GGML's 64-row `atomic_fetch_add` work-stealing queue kept scaling cleanly from `8T` to `12T` (`56.1 → 42.3 µs` on `4096×4096`; `216.6 → 177.5 µs` on `14336×4096`).
   - Implementing a 10-line Forth dynamic chunk queue using Gforth's built-in `atomic+!@` (claiming `64`-row chunks dynamically inside `worker-body`) requires zero C code and directly tests whether dynamic work-stealing closes the `T = 12` medium-matrix gap!
2. **Why batched `GEMM` (`batch = 2, 4, 8, 16, 32`) is the natural next numerical frontier**:
   - Single-token decode (`GEMV`, `batch = 1`) is now **100% CPU DRAM bandwidth-saturated (`~125–128 GB/s`) at `6–8` workers**. Further single-token CPU GEMV optimization on conventional layout cannot exceed ~`128 GB/s`!
   - By contrast, prompt processing (`GEMM`, `batch = N_tokens >= 2`) reuses every loaded `Q4_0` weight block across `N_tokens` activation vectors — turning a DRAM-bandwidth-bound operation back into a **compute-bound** operation where ARM64 **`FEAT_I8MM` (`smmla`, 2×8 × 8×2 int8 matrix-multiply-accumulate)** and Forth-authored 4×2 / 4×4 register-tiled kernels can achieve **multiple-hundreds of int8 GOPS** (and directly compare against GGML's `nrc = 2` `smmla` and `llamafile_sgemm` paths!).
3. **Optional Companion Scope (if building toward a minimal Forth neural layer)**:
   - Measure the remaining non-GEMV elementwise/normalization primitives needed for a single transformer block (`RMSNorm`, `RoPE`, `SiLU/SwiGLU`, `Q8_0` online activation quantization in Forth-authored NEON) to verify Forth's quantization + activation pipeline stays `<5%` of parallel GEMV latency.
