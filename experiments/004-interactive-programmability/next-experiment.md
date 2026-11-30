# Proposed Experiment 005 — Real Quantized Tensor Loading & Single-Layer Forward Pass Verification

## Readiness Assessment: Are We Ready to Load Real Neural Network Tensors?

**Yes — for a scoped, read-only tensor-loading and single-layer verification experiment (not a full inference engine yet).**

Experiments 001 through 004 have established the core vertical slice needed to execute real `Q4_0` weight matrices in Forth:
- Verified GGML-compatible `Q4_0` and `Q8_0` block layouts and independent Python/NumPy oracles (Exp 002).
- Competitive Forth-authored ARM64 NEON+SDOT GEMV kernels (`rowloop`, `fused2`, `fused4`) at near parity with optimized C and outperforming single-threaded GGML `ggml_mul_mat` (Exp 003).
- A 100% pure-Forth persistent multi-core worker pool saturating the M3 Max's ~125–128 GB/s CPU read-only DRAM bandwidth ceiling (Exp 003A).
- Clean, zero-overhead (`+0.5 ns`) interactive replacement, user-defined interventions, composable instrumentation, and fault recovery via Standard Forth `DEFER` words (Exp 004).

## What Still Remains Before Loading Full Models / Running End-to-End Inference

Before full transformer inference, a focused **Experiment 005** should establish and independently verify the missing bridge components without conflating them:

1. **Read-only GGUF header & `Q4_0` tensor-slice loader in Forth (minimal, inspectable)**:
   - Parse GGUF metadata and tensor directory entries (`name`, `dims`, `type`, `offset`) in pure Forth, mapping (`mmap` or file read) real `Q4_0` weight matrices directly into memory without copying or reformatting.
   - Independently validate loaded raw bytes and tensor dimensions against Python `gguf` / independent byte parser before running any math.
2. **Remaining single-block numerical primitives (all replaceable via `Defer` using Experiment 004's pattern)**:
   - Forth-authored `Q8_0` online activation quantizer (`FP32 → Q8_0`, matching GGML's verified layout so Forth no longer relies on external quantization at runtime).
   - Minimal `RMSNorm` and `SiLU` / `SwiGLU` elementwise primitives, independently verified against Python binary64 oracles.
   - Optional 10-line Forth dynamic `64`-row work-stealing partitioner (`atomic+!@`) to close the `T = 12` medium-matrix gap observed in Experiment 003A.
3. **Interactive single-projection / single-FFN-block experiment on real model weights**:
   - Run real `Q4_0` projection weights through `matvec-q4-q8`, independently verify outputs against pinned GGML / Python oracle, and demonstrate interactive Forth inspection/replacement (e.g., switching `fused4` vs `rowloop`, enabling finite-checks, applying user-defined diagnostic transforms) on actual real-world weight tensors — still without claiming full transformer inference, attention, KV cache, or tokenization.
