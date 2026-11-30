# Proposed Experiment 006 — First Real Single-Block / Minimal Transformer Forward Pass on `SmolLM2-135M`

## Recommended First Inference Target Architecture

**`SmolLM2-135M-Instruct` (`llama` architecture, `Q4_0` GGUF, `87.6 MiB`)** is the ideal first end-to-end target model for FORTHBrain:
- Standard, clean Llama-style decoder architecture (`general.architecture = llama`, Apache-2.0):
  - `30` layers (`llama.block_count = 30`), `d_model = 576`, `d_ff = 1536`, `9` query heads, `3` KV heads (GQA 3:1, `head_dim = 64`), `vocab_size = 49,152`, `context_length = 8192`, `rope.freq_base = 100000`, `rms_norm_eps = 1e-5`.
- Small enough (`88 MiB`) to run single-layer and full-model verification tests in seconds, yet structurally identical to modern 7B–70B Llama/Qwen/Mistral decoders.
- Already locally downloaded and verified in Experiment 005 (`207` of `272` tensors are executable 2D `Q4_0` weights!).

## Exact Quantization Formats & Numerical Operations Still Required

Looking directly at `SmolLM2-135M-Instruct-Q4_0.gguf`'s verified tensor inventory (`207` `q4_0`, `61` `f32`, `3` `q4_1`, `1` `q8_0`):

1. **Quantization formats needed for `SmolLM2-135M-Instruct-Q4_0.gguf`**:
   - **`Q4_0` × `Q8_0` GEMV**: ALREADY DONE (207 tensors: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, and 27 of 30 `ffn_down`!).
   - **`Q4_1` × `Q8_1` (or `Q4_1` dequant/dot)**: needed for the `3` `q4_1` tensors (`blk.0.ffn_down.weight`, `blk.1.ffn_down.weight`, `blk.29.ffn_down.weight`) — or `Q8_0` × `Q8_0` for `token_embd.weight` (used as both embedding lookup and tied LM head!).
   - **`FP32 → Q8_0` online activation quantizer in Forth** (so FORTHBrain quantizes hidden states between layers without calling GGML!).
   - *(For broader local models like `Qwen3.8-27B` / `Axion-35B`, `Q8_0 × Q8_0` and `Q6_K × Q8_K` would follow later.)*
2. **Numerical operations needed for a complete transformer block (all replaceable via `Defer` using Experiment 004's pattern)**:
   - Embedding row dequantization (`Q8_0` row lookup -> `FP32[576]`).
   - `RMSNorm` (`FP32` vector with `f32` learned weights `attn_norm.weight` / `ffn_norm.weight`).
   - `RoPE` (Rotary Positional Embeddings on `Q` and `K` heads, `head_dim = 64`).
   - Causal grouped-query self-attention (`GQA` 9:3) with a minimal single-sequence `KV` cache (`FP32` or `FP16`).
   - `SiLU` + elementwise multiply (`SwiGLU`: `silu(gate) * up`) and residual vector addition (`x + delta`).
   - `Softmax` / `argmax` over logits (`output` / tied `token_embd` projection).

## Concrete Scope for Experiment 006

Rather than jumping straight to full text generation, **Experiment 006** should implement and independently verify:
1. **Forth-authored `FP32 → Q8_0` activation quantization** (portable Forth + ARM64 NEON) + **`Q8_0` row dequantization / `Q8_0 × Q8_0` GEMV** + **`Q4_1` GEMV** (covering 100% of `SmolLM2-135M-Instruct-Q4_0.gguf`'s tensor types!).
2. **Core single-layer primitives** (`RMSNorm`, `RoPE`, `SiLU`/`SwiGLU`, residual add), each exposed as a replaceable `Defer` word.
3. **Full single-transformer-block (`blk.0`) forward pass** on real `SmolLM2-135M-Instruct-Q4_0.gguf` weights for a single token (`pos = 0`), independently verified element-by-element against a reference Python/GGML single-block oracle, demonstrating live Forth inspection and intervention on intermediate activations inside a real transformer block.
