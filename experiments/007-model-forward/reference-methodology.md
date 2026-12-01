# Experiment 007 — Independent Complete-Model Reference Methodology

Two independent complete-model reference paths validate FORTHBrain from token IDs through all 30 transformer blocks, final RMSNorm, and all 49,152 tied `Q8_0` vocabulary logits.

## 1. Reference Path 1: Independent Python Complete-Model Oracle (`tests/oracle_model_forward.py`)

Reads raw bytes directly from `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` via `tests/gguf_ref.py` (zero Forth, C, or GGML dependency) and supports two distinct arithmetic modes:

1. **Execution-matched quantized oracle (`quantized_activations = True`)**:
   - Decodes `Q8_0` embeddings directly from `token_embd.weight`.
   - Chains all 30 blocks in order, dynamically quantizing activations to `Q8_0` (for `Q4_0` weights) and `Q8_1` (for `blk.{0,1,10}.ffn_down.weight` `Q4_1` weights) using binary32 scale arithmetic and IEEE round-half-to-even (`np.rint`), computing exact `int64` block dot products + binary64 block scaling & sums.
   - Applies binary64 final RMSNorm (`output_norm.weight`, `eps = 1e-5`), quantizes `final_norm` to `Q8_0`, and executes exact `Q8_0 × Q8_0` GEMV against all `49,152` rows of tied `token_embd.weight`.
   - **Exact verification check**: when FORTHBrain's `matvec-q4-q8` is switched interactively to portable FP64-accumulating `gemv-q4-q8-scalar`, FORTHBrain agrees with this oracle **`max_abs = 0.0` (BIT-FOR-BIT IDENTICAL)** across ALL 30 chained blocks, `result_norm`, and all `49,152` vocabulary logits!
2. **Fully dequantized FP64 reference (`quantized_activations = False`)**:
   - Dequantizes all `Q4_0`, `Q4_1`, and `Q8_0` weight matrices to binary64 and omits dynamic activation quantization (`Q8_0`/`Q8_1`), quantifying the inherent dynamic activation-quantization envelope (`~3.9%–6.8%` `rel_rms` over 30 chained layers).

## 2. Reference Path 2: Actual Pinned `llama.cpp` Execution (`reference/llama-capture-model.c`)

- Compiled `build/llama-capture-model` against unmodified isolated pinned `libllama.dylib` (commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, SHA256 `f6866eb6f4bc26d478840fa831f4aedcdef8400045eedabdbf6ae47a75491533`, `libggml-cpu.dylib` unchanged `7a2ea1e1...`). Never touches `/Users/<user>/dev/llama.cpp`.
- **Execution Configuration**:
  - `n_gpu_layers = 0` (CPU-only), `n_ctx = 512`, `n_batch = seq_len`.
  - `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED` (standard causal attention).
  - `type_k = type_v = GGML_TYPE_F32` (FP32 KV tensors for apples-to-apples attention semantics without FP16 KV rounding).
  - `n_threads = n_threads_batch = 1` for deterministic reference captures (and `1` or `4` for comparable timing).
  - `batch.logits[i] = 1` for all `i` when `all_logits = 1`, or only `i = seq - 1` when `all_logits = 0`.
  - Uses public `llama_context_params.cb_eval` to capture `embd`, all 30 `l_out-0..29`, `result_norm`, and `result_output`.
  - Uses `llama_tokenize` (`--tokenize` mode) strictly to capture realistic deterministic prompt token ID fixtures (`tests/token_fixtures.json`).
- **Execution Differences Between `llama.cpp` and FORTHBrain**:
  - `llama.cpp` computes batched GEMM (`mul_mat` across all `seq` tokens using NEON+SDOT/I8MM tiled kernels, including NEON `Q4_1 × Q8_1`, NEON `Q8_0 × Q8_0`, and NEON `quantize_row_q8_0`), whereas FORTHBrain's Experiment 007 baseline runs token-by-token GEMV (`fused4` NEON for `Q4_0`, portable scalar Forth for `Q4_1`, `Q8_0` LM head, activation quantization, and causal GQA).
  - Both implementations execute uncached full-prompt prefill in Experiment 007 (neither benchmark uses cached autoregressive single-token decode).

## 3. Three-Mode Divergence Protocol & Predeclared Criteria

- **Mode A (Reference-Fed Isolated Blocks)**: feed pinned `llama.cpp`'s `l_out-{il-1}` into each FORTHBrain block `il = 0..29` independently; criterion `rel_rms <= 1e-3` on every block (actual worst: `9.36e-5` on `blk.29`; 27/30 blocks `<= 4.0e-7`).
- **Mode B (Chained 30-Block Execution)**: each implementation consumes its own preceding block output across all 30 blocks (`fused4`, portable `scalar_fp64`, Python oracle, pinned `llama.cpp`).
- **Mode C (Final Logits & Predictions)**: criterion `cosine_similarity >= 0.990` and `top5_overlap >= 3/5` across all 11 deterministic fixtures (`seq = 1..32`, repeated, vocab boundaries) against both Python oracle and pinned `llama.cpp`; actual observed minimum cosine similarity is **`0.99789`**, top-5 overlap **`4/5`–`5/5`**, top-10 overlap **`8/10`–`10/10`**, and **`10/11` exact Top-1 agreement** (with the single mismatch occurring on a `0.04`-logit tie).
