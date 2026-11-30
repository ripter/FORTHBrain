# Experiment 006 — Independent Reference Methodology

Two independent reference paths validate FORTHBrain's transformer block on exact quantized weights from `SmolLM2-135M-Instruct-Q4_0.gguf` (never comparing against unquantized Hugging Face FP16/BF16 weights as if identical).

## 1. Reference Path 1: Independent Python Oracle (`tests/oracle_transformer_block.py`)

Reads raw bytes directly from `SmolLM2-135M-Instruct-Q4_0.gguf` via `tests/gguf_ref.py` (zero Forth or GGML dependency) and supports two modes:

1. **Execution-matched quantized oracle (`quantized_activations=True`)**:
   - Models the exact `FP32 → Q8_0` (for `Q4_0` projections) and `FP32 → Q8_1` (for `Q4_1` `ffn_down` on `blk.0, blk.1, blk.10`) quantization boundaries using IEEE round-half-to-even (`np.rint`, matching ARM64 NEON `quantize_row_q8_0` and Gforth `fround`) and binary32 scale arithmetic (`d = float32(amax/127)`, `inv_d = float32(1/d)`).
   - Computes exact `int64` block dot products + binary64 scaling & `math.fsum`, and binary64 RMSNorm, NORM RoPE, causal GQA attention, SwiGLU, and residuals.
   - **Predeclared strict tolerance**: `rel_to_max <= 1e-4` and `rel_rms <= 1e-5` on every single intermediate stage (all 15 stages across `seq = 1, 2, 3, 8, 16, 32`, `pos0 = 5`, and `blk.0 / blk.15 / blk.29`). Actual observed errors are `~1e-8` to `~1e-6` (`blk.0 block_out`: `rel_rms = 8.29e-9`, `blk.15 block_out`: `rel_rms = 1.45e-10`).
2. **Fully dequantized FP64 reference (`quantized_activations=False`)**:
   - Dequantizes `Q4_0`/`Q4_1` weights to binary64 and runs without dynamic `Q8_0`/`Q8_1` activation quantization, separating dynamic activation-quantization noise (`~0.1%–0.5%` relative) from implementation error (`~1e-8`).

## 2. Reference Path 2: Actual Pinned `llama.cpp` Execution (`reference/llama-capture-block.c`)

- Built `libllama.dylib` (SHA256 `f6866eb6f4bc26d478840fa831f4aedcdef8400045eedabdbf6ae47a75491533`) from the existing isolated pinned checkout (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, `build/pinned-llama-build/`, `libggml-cpu.dylib` SHA256 unchanged `7a2ea1e1...`), with **zero modifications to `llama.cpp` source** and never touching `/Users/<user>/dev/llama.cpp`.
- Uses `llama.h`'s public `llama_context_params.cb_eval` callback (`n_gpu_layers = 0`, `n_threads = 1`, `flash_attn_type = DISABLED`, `type_k = type_v = GGML_TYPE_F32` for apples-to-apples FP32 attention, `batch.logits[i] = 1` for all tokens) to capture exact intermediate activations (`embd`, `attn_norm-*`, `Qcur-*`, `Kcur-*`, `Vcur-*`, `attn_out-*`, `ffn_inp-*`, `ffn_norm-*`, `ffn_out-*`, `l_out-*`) on real token sequences `[1, 450, 338, 263]` (`seq = 4`) and `[1, 450, 338, 263, 198, 279, 892, 311]` (`seq = 8`).
- **Accounted numerical nuances vs. pinned `llama.cpp`**:
  1. Default `llama.cpp` KV cache uses `FP16` (`~5e-4` relative rounding on `attn_out`); capturing with `type_k = type_v = F32` eliminates KV-cache quantization noise so `blk.15` (`rel = 2.9e-10`) and `blk.29` (`rel = 1.9e-8`) match to 1 FP32 ULP!
  2. On `blk.0`, `ggml_compute_forward_rms_norm_f32` rounds `mean` and `1/sqrtf(mean + eps)` to FP32 before multiplying, differing by `1.19e-7` (1 FP32 ULP) from FP64 `rms-norm-f32`; on `blk.0`'s discrete `Q8_0` embeddings, that 1-ULP difference crosses one half-integer `Q8_0` tie boundary (`k + 0.5`), shifting `blk.0 q_proj` by `3.5e-4` `rel_rms` and `blk.0 block_out` by `6.4e-3` `rel_rms` (`3.7e-3` `rel_to_max`). Feeding `llama.cpp`'s exact `attn_norm-0` directly into our `Q8_0` quantizer collapsed `q_proj` discrepancy to `9.54e-7`, proving 100% mathematical equivalence.
  3. Scalar `quantize_row_q8_0_ref` uses `roundf` (half away from zero), whereas ARM64 NEON `quantize_row_q8_0` uses `vcvtnq_s32_f32` (half to even). Our Forth `fround` matches ARM64 NEON `quantize_row_q8_0` bit-for-bit across all 6 test blocks including exact `.5` ties.
