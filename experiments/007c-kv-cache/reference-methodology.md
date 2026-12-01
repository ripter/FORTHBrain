# Experiment 007C — Independent KV-Cache Reference Methodology

Four independent comparison paths validate Experiment 007C:

1. **Independent Python Persistent FP32 KV-Cache Oracle (`SmolLM2Oracle.forward_cached` in `tests/oracle_model_forward.py`)**:
   - Reads raw quantized GGUF bytes directly (zero Forth/GGML dependency), maintains explicit `[30, seq, 192]` FP32 `K_cache` (post-RoPE) and `V_cache` arrays, and executes token-by-token incremental attention + projections + final RMSNorm + tied `Q8_0` LM head.
   - **Predeclared criterion**: under `model-use-portable`, EVERY single one of all 30 layers' cached K and V vectors and all 49,152 logits must match `max_abs == 0.0` (bit-for-bit!). Under `model-use-native`, every layer's K/V and logits must achieve `cosine_similarity >= 0.995`.
2. **Existing Uncached FORTHBrain Execution (`model-forward-last`)**:
   - Because `causal-gqa-attn-cached-f32` executes the exact same per-position FP32 dot product, softmax, and weighted V-sum order as uncached `causal-gqa-attn-f32`, cached FORTHBrain and uncached FORTHBrain are required to match **bit-for-bit (`max_abs == 0.0`)** across all tested sequence lengths `1, 2, 3, 4 (repeat), 8, 16, 32, 64, 128` (`incremental-logits-results.json`, all `0.0`!).
3. **Pinned `llama.cpp` Uncached & Cached Execution (`build/llama-capture-model`, `build/llama-capture-tok-gen`, commit `fe14cad5`)**:
   - Configured strictly CPU-only (`n_gpu_layers = 0`), `type_k = type_v = GGML_TYPE_F32`, `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED` for apples-to-apples FP32 attention semantics.
   - **Important execution distinction verified during testing**: pinned `llama.cpp` uses batched multi-token GEMM (`mul_mat` I8MM/SDOT) during prompt prefill (`n_tokens > 1`) vs single-token `mul_mat_vec` during cached decode (`n_tokens = 1`). On `chat_france_capital` step 19, `llama.cpp`'s own cached vs uncached logits shift by `0.30` on a `0.074`-logit near-tie (`1463 " history"` vs `984 " art"`), whereas FORTHBrain cached and uncached remain bit-identical (`0.0`).
4. **Atomic Rollback & Lifecycle Verification (`tests/test_kv_cache.py`)**:
   - Independently tests 26 lifecycle, boundary, stale-detection, reentrancy, and mid-token exception rollback invariants (injecting a fault inside `blk.15` after layers `0..14` write to slot `pos`, verifying `kv-len` stays uncommitted, slot `pos` is zeroed across layers, and clean retry matches an uninterrupted run bit-for-bit).
