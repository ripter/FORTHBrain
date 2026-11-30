# Experiment 006 — Verified Reference Model Architecture (`SmolLM2-135M`)

All architectural details below were verified directly against:
1. Reference Brain file: `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` bytes, SHA256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`, Apache-2.0, derived from `HuggingFaceTB/SmolLM2-135M-Instruct`).
2. Pinned `llama.cpp` source at commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`src/models/llama.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cpu/ops.cpp`).

## 1. Verified Hyperparameters (From GGUF v3 Metadata)

| Parameter | GGUF Metadata Key | Verified Value |
|---|---|---|
| Architecture identifier | `general.architecture` | `llama` |
| Model name | `general.name` | `Smollm2 135M 8k Lc100K Mix1 Ep2` |
| Transformer blocks | `llama.block_count` | `30` (`blk.0` .. `blk.29`) |
| Hidden-state size (`d_model`) | `llama.embedding_length` | `576` |
| Feed-forward intermediate size (`d_ff`) | `llama.feed_forward_length` | `1536` |
| Attention query heads (`n_head`) | `llama.attention.head_count` | `9` |
| Key/value heads (`n_head_kv`) | `llama.attention.head_count_kv` | `3` (Grouped-Query Attention, `3:1` ratio) |
| Head dimension (`head_dim`) | `d_model / n_head` | `64` (`576 / 9 = 64`; `kv_dim = 3 * 64 = 192`) |
| Rotary dimensions (`n_rot`) | `llama.rope.dimension_count` | `64` (full head rotation) |
| RoPE pairing type | `llama-model.cpp` line 3683 | `LLAMA_ROPE_TYPE_NORM` — consecutive pairs `(2i, 2i+1)` |
| RoPE frequency base | `llama.rope.freq_base` | `100000.0` (no RoPE scaling factors present) |
| RMSNorm epsilon | `llama.attention.layer_norm_rms_epsilon` | `1e-5` (`9.999999747378752e-6`) |
| Attention scale | `llama.cpp` line 122 | `1 / sqrt(head_dim) = 1 / 8 = 0.125` |
| FFN activation | `llama.cpp` line 182 | `LLM_FFN_SILU` + `LLM_FFN_PAR` (`SwiGLU`: `silu(gate) * up`) |
| Biases | tensor inventory | None (zero bias tensors in any block) |
| Residual ordering | `llama.cpp` lines 132–212 | Pre-Norm Llama (`inp + attn(norm(inp))`, then `ffn_inp + ffn(norm(ffn_inp))`) |
| Vocabulary / tied LM head | `llama.vocab_size` | `49152`; `output.weight` absent -> tied to `token_embd.weight` (`q8_0 [576, 49152]`) |
| Max context length | `llama.context_length` | `8192` |

## 2. Exact Per-Block Tensor Table (`blk.<il>.*`, `il = 0..29`)

Remember GGML 2D dimension convention: `ne[0] = K` (contiguous elements per row), `ne[1] = M` (output rows).

| Tensor Name | GGML Dims `[ne0, ne1]` (`[K, M]`) | GGML Type | Storage Bytes | Role |
|---|---|---|---|---|
| `blk.<il>.attn_norm.weight` | `[576]` | `f32` (`0`) | `2,304` | Pre-attention RMSNorm scale |
| `blk.<il>.attn_q.weight` | `[576, 576]` | `q4_0` (`2`) | `186,624` | Query projection (`Q`) |
| `blk.<il>.attn_k.weight` | `[576, 192]` | `q4_0` (`2`) | `62,208` | Key projection (`K`, 3 KV heads) |
| `blk.<il>.attn_v.weight` | `[576, 192]` | `q4_0` (`2`) | `62,208` | Value projection (`V`, 3 KV heads) |
| `blk.<il>.attn_output.weight` | `[576, 576]` | `q4_0` (`2`) | `186,624` | Attention output projection (`W_o`) |
| `blk.<il>.ffn_norm.weight` | `[576]` | `f32` (`0`) | `2,304` | Pre-FFN RMSNorm scale |
| `blk.<il>.ffn_gate.weight` | `[576, 1536]` | `q4_0` (`2`) | `497,664` | SwiGLU gate projection |
| `blk.<il>.ffn_up.weight` | `[576, 1536]` | `q4_0` (`2`) | `497,664` | SwiGLU up projection |
| `blk.<il>.ffn_down.weight` | `[1536, 576]` | **`q4_1` (`3`) on `il in {0, 1, 10}`**; `q4_0` (`2`) on all other 27 blocks | `552,960` (`q4_1`) / `497,664` (`q4_0`) | FFN down projection |

*Non-block tensors (for future full-model inference):* `token_embd.weight` (`q8_0 [576, 49152]`, `30,081,024 B`, used for real embedding lookup in Experiment 006 and tied as LM head in full inference) and `output_norm.weight` (`f32 [576]`, `2,304 B`).

## 3. Verified Operation Sequence per Transformer Block

For input hidden states `inp[0..seq-1, 0..575]` at positions `pos0 + t`:

1. `attn_norm[t] = RMSNorm(inp[t], attn_norm.weight, eps=1e-5)`
2. Quantize `attn_norm[t]` (`FP32 → Q8_0`) once per token; compute `Q[t] = W_q · q8`, `K[t] = W_k · q8`, `V[t] = W_v · q8`.
3. Apply in-place Llama NORM RoPE to `Q[t]` (`9` heads × `64`) and `K[t]` (`3` KV heads × `64`) at position `pos0 + t` (`freq_base = 100000.0`).
4. Multi-token causal GQA self-attention: for query head `h in 0..8` mapped to KV head `h_kv = h // 3` and token `t in 0..seq-1`:
   - `score[s] = dot(Q[t, h], K[s, h_kv]) / sqrt(64)` for `s = 0..t` (causal: `s > t` excluded).
   - `prob[0..t] = softmax(score[0..t])`.
   - `attn_ctx[t, h] = sum_{s=0..t} prob[s] * V[s, h_kv]`.
5. Quantize `attn_ctx[t]` (`FP32 → Q8_0`); compute `attn_out[t] = W_o · q8`.
6. Residual 1: `ffn_inp = inp + attn_out`.
7. `ffn_norm[t] = RMSNorm(ffn_inp[t], ffn_norm.weight, eps=1e-5)`.
8. Quantize `ffn_norm[t]` (`FP32 → Q8_0`) once per token; compute `gate[t] = W_gate · q8`, `up[t] = W_up · q8`.
9. `ffn_mid = silu(gate) * up`, where `silu(z) = z / (1 + exp(-z))`.
10. If `ffn_down` is `Q4_0` (27 blocks): quantize `ffn_mid[t]` to `Q8_0` and compute `W_down · q8_0`. If `ffn_down` is `Q4_1` (`blk.0, blk.1, blk.10`): quantize `ffn_mid[t]` to `Q8_1` (`36 B/block`, including `s = d * sum(qs)`) and compute `W_down · q8_1`.
11. Residual 2: `out = ffn_inp + ffn_down`.
