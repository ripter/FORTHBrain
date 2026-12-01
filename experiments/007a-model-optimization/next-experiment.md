# Proposed Experiment 008 — Cached Autoregressive Generation & Minimal Forth Tokenizer

## Readiness Assessment: Are We Ready for Autoregressive Text Generation?

**Yes — 100% ready!** Experiment 007A reduced single-token (`seq = 1`) complete 30-layer `SmolLM2-135M` forward latency by **`14.5×` (`46.25 ms → 3.155 ms`)**, beating single-threaded pinned `llama.cpp` (`3.312 ms`) while achieving **`11/11` exact Top-1 token agreement** (`cos = 0.9987–1.0000`) and preserving bit-exact portable reference paths and live zero-restart Forth `Defer` programmability!

At **`~3.15 ms` per single-token forward pass**, adding a per-layer KV cache will immediately yield **`~250–310 tokens/second`** cached autoregressive decoding in FORTHBrain on Apple M3 Max — fast enough for genuinely fluid, interactive Forth REPL text generation AND live mid-generation activation steering!

## Concrete Scope for Experiment 008

1. **Explicit Bounded Per-Layer KV Cache (`src/kv-cache.fs`)**:
   - Allocate `[n_layer=30, max_seq, n_head_kv=3, head_dim=64]` FP32 `K` and `V` caches (`30 × 2 × 512 × 192 × 4 = 23.6 MiB` for `max_seq = 512`, or `47.2 MiB` for `1024`).
   - Split forward execution into clean prefill (`seq` prompt tokens filling positions `0..seq-1`) and single-token cached decode (`1` token at position `pos`, attending over cached `K[0..pos], V[0..pos]` in `O(pos)` rather than recomputing all `pos` tokens!).
   - Validate cached single-token decode outputs **bit-for-bit** against uncached full-sequence `model-forward-all`!
2. **Minimal Pure-Forth GPT-2 Byte-Level BPE Tokenizer & Detokenizer (`src/tokenizer.fs`)**:
   - Read `tokenizer.ggml.tokens` (`49,152` strings) and `tokenizer.ggml.merges` (`48,900` merge rules) directly from the open `mmap`'d GGUF Brain.
   - Implement clean byte-level BPE encoding (`text → token IDs`) and UTF-8 detokenization (translating GPT-2 byte-alphabet characters like `Ġ` → space, `Ċ` → newline), independently validated against `llama_tokenize` / `llama_token_to_piece`.
3. **Minimal Interactive Autoregressive Generation & Live Mid-Generation Steering Demo**:
   - Simple greedy (`argmax`) and deterministic temperature/top-k sampling loop stopping at `eos_token_id = 2` (`<|im_end|>`) or `max_tokens`.
   - Benchmark **actual cached decode tokens/sec** cleanly separated from prompt-prefill latency, alongside a verbatim REPL transcript demonstrating live interactive intervention during generation!

*(Optional future prefill acceleration, if longer prompt prefills `seq >= 32` become a priority later: vectorized FP32 causal GQA attention + SwiGLU + multi-token batched GEMM.)*
