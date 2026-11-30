# Proposed Experiment 003 — Quantized Q4_0 × Q8_0 Matrix-Vector Multiplication (`GEMV`)

Experiment 002 established that Forth-authored ARM64 NEON+SDOT achieves strict near parity (`98.1%–100.6%` for `n >= 512`, and `99.4%–102.4%` vs pinned GGML `nrc=1` on even block counts) on single-row Q4_0 × Q8_0 dot products, and revealed that single-dot Q4_0 × Q8_0 on Apple M3 Max stays SIMD compute-bound (`~69–71 GB/s`, `~3.0 cycles/block`) even up to `208 MiB` rotating working sets.

## What Changes in Experiment 003 (`y = W x`)

A real LLM decode step computes a matrix-vector product `y = W x` where `W` is `M × K` in `Q4_0` (weights) and `x` is a single `K`-element vector in `Q8_0` (activations, reused across all `M` rows):

1. **Activation reuse across multiple rows (2-row / 4-row / 8-row kernels)**:
   - Loading each `block_q8_0` (`34` bytes) once and dotting it against `2`, `4`, or `8` rows of `block_q4_0` (`18` bytes each) amortizes Q8_0 loads across rows and changes the compute-to-byte ratio dramatically (as `R` rows share `x`, effective bytes per block drop from `52 B` toward `18 B`, increasing arithmetic intensity!).
   - With `M` rows (`e.g., 4096 × 4096` -> `9.0 MiB` of Q4_0 weights, `14336 × 4096` -> `31.5 MiB`, `32000 × 4096` -> `70.3 MiB`), multi-row and multi-threaded `GEMV` will actually probe L2/SLC and unified-memory DRAM bandwidth ceilings!
2. **Comparison against actual GGML multi-row CPU paths**:
   - In Experiment 002, we strictly benchmarked `ggml_vec_dot_q4_0_q8_0` with `nrc = 1`.
   - In Experiment 003, we should compare single-row dispatch, `2`-row / `4`-row Forth-authored NEON+SDOT `GEMV`, GGML's `nrc = 2` (`smmla` / `FEAT_I8MM`) path, and investigate whether GGML's repacked `ggml_gemv_q4_0_4x4_q8_0` / `4x8` / `8x8` kernels (whose symbols were observed in `libggml-cpu.dylib`) rely on offline weight repacking and how much repacking vs. `smmla` contributes.
3. **Interactive/structured Forth code generation**:
   - Experiment 002 showed that Forth's textual assembly emission with parameterized helper words (`emit-block`, `emit-block-pair`) cleanly scaled from 36 lines (FP32) to 136 lines (Q4_0 × Q8_0).
   - For multi-row GEMV (with 4-row or 8-row register tiling and optional `smmla`), a small domain-specific Forth register/offset helper layer (still NOT a general-purpose assembler or compiler) will keep Forth-authored kernels readable and maintainable.
   - Multi-threading (splitting output rows across P-cores via minimal pthread dispatch glue vs GGML threadpool) can be evaluated separately from single-thread GEMV once single-thread GEMV is verified.

## Prerequisites Before Starting Experiment 003

- Independent Python `GEMV` oracle reusing `tests/oracle_q4_0_q8_0.py` per row, validating every output element of every benchmarked matrix shape.
- Explicit separation of:
  1. Single-threaded un-repacked `GEMV` (standard `block_q4_0` row-major layout).
  2. Repacked-layout `GEMV` (if compared against GGML's repacked `4x4`/`4x8`/`8x8` kernels — never compare repacked vs un-repacked without labeling the layout difference).
  3. Multi-threaded scaling (if included, matched thread counts and P-core topology).
- Preserve all Experiment 001, 001A, and 002 archives untouched.
