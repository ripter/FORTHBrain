# Experiment 007 — Verified Complete Model Architecture (`SmolLM2-135M-Instruct-Q4_0.gguf`)

All architectural and tensor properties were verified directly from `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` bytes, SHA256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`, Apache-2.0) and pinned `llama.cpp` commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`src/models/llama.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c`).

## 1. Verified Complete-Model Hyperparameters

| Parameter | GGUF Metadata Key | Verified Value |
|---|---|---|
| Architecture | `general.architecture` | `llama` |
| Model name | `general.name` | `Smollm2 135M 8k Lc100K Mix1 Ep2` |
| Transformer blocks (`n_layer`) | `llama.block_count` | `30` (`blk.0` .. `blk.29`) |
| Hidden dimension (`d_model`) | `llama.embedding_length` | `576` |
| FFN intermediate dimension (`d_ff`) | `llama.feed_forward_length` | `1536` |
| Attention heads (`n_head` / `n_head_kv`) | `llama.attention.head_count` / `head_count_kv` | `9` / `3` (GQA `3:1`, `head_dim = 64`) |
| Rotary embeddings | `llama.rope.dimension_count`, `freq_base` | `64`, `100000.0`, `LLAMA_ROPE_TYPE_NORM` `(2i, 2i+1)` |
| RMSNorm epsilon | `llama.attention.layer_norm_rms_epsilon` | `9.999999747378752e-6` (`1e-5`) |
| Vocabulary size (`vocab_size`) | `llama.vocab_size` | `49152` (valid token IDs: `0 <= id < 49152`) |
| Maximum context length | `llama.context_length` | `8192` (`pos0 >= 0`, `pos0 + seq <= 8192`) |
| Special tokens | `tokenizer.ggml.{unk,bos,eos,pad}_token_id` | `unk = 0` (`<\|endoftext\|>`), `bos = 1` (`<\|im_start\|>`), `eos = pad = 2` (`<\|im_end\|>`) |
| Tokenizer vocab pieces | `tokenizer.ggml.tokens` | `arr[str, 49152]` (GPT-2 byte-level BPE raw pieces; e.g., `Ġ` = leading space, `Ċ` = newline) |
| Final-logit transformations | `src/models/llama.cpp:219–232` | **None** (no logit softcapping, no logit scale, no output bias) |

## 2. Complete Tensor Inventory (`272` Tensors Total)

| Tensor(s) | Count | GGML Dims `[ne0, ne1]` (`[K, M]`) | GGML Type | Storage Bytes | Role |
|---|---:|---|---|---:|---|
| `token_embd.weight` | 1 | `[576, 49152]` | **`q8_0` (`8`)** | `30,081,024` | Token embedding lookup **AND tied LM head output weights** |
| `output.weight` | **0 (absent)** | — | — | `0` | Absent; weights tied to `token_embd.weight` |
| `output_norm.weight` | 1 | `[576]` | `f32` (`0`) | `2,304` | Final pre-logit RMSNorm scale |
| `blk.{0,1,10}.ffn_down.weight` | 3 | `[1536, 576]` | **`q4_1` (`3`)** | `552,960` each | FFN down projection (`Q4_1 × Q8_1`) |
| `blk.{other 27}.ffn_down.weight` | 27 | `[1536, 576]` | `q4_0` (`2`) | `497,664` each | FFN down projection (`Q4_0 × Q8_0`) |
| `blk.0..29.{attn,ffn}_norm.weight` | 60 | `[576]` | `f32` (`0`) | `2,304` each | Block pre-attention / pre-FFN RMSNorm |
| `blk.0..29.{q,k,v,o,gate,up}.weight` | 180 | `[576, 576/192/1536]` | `q4_0` (`2`) | `62K–498K` each | Block linear projections (`Q4_0 × Q8_0`) |

## 3. Verified End-to-End Forward Pass & Tied Output Projection Semantics

Verified against `build/pinned-ggml-source/src/models/llama.cpp` (lines 118–232) and `ggml/src/ggml-cpu/ggml-cpu.c` (lines 275–284):

1. **Embedding Lookup**: for `t = 0..seq-1`, dequantize row `token_ids[t]` of `token_embd.weight` (`Q8_0`, `18` blocks × `34` bytes = `612 B/row`) → contiguous `[seq, 576]` FP32 hidden states `h_0`.
2. **30 Chained Transformer Blocks**: for `il = 0..29`, `h_{il+1} = block_{il}(h_{il}, pos0..pos0+seq-1)`. Each block consumes the previous block's actual FP32 output.
3. **Final Normalization**: `result_norm[t] = RMSNorm(h_30[t], output_norm.weight, eps = 1e-5)` → FP32 `[seq, 576]`.
4. **Tied Vocabulary Output Projection (`Q8_0 × Q8_0`)**:
   - Because `output.weight` is absent, `model.output` aliases `token_embd.weight` (`GGML_TYPE_Q8_0 [576, 49152]`).
   - In `ggml-cpu`, `GGML_TYPE_Q8_0` defines `.vec_dot_type = GGML_TYPE_Q8_0` and `.vec_dot = ggml_vec_dot_q8_0_q8_0`.
   - Therefore, for each requested output position `t`, `result_norm[t]` is dynamically quantized `FP32 → Q8_0` (`18` blocks × `34` B = `612` B), and dotted against all `49,152` mapped `Q8_0` rows of `token_embd.weight` directly in place (zero weight conversion):
     `logit[v] = sum_{b=0}^{17} (d_w[v, b] * d_x[b]) * sum_{j=0}^{31} (int8(w.qs[v, b, j]) * int8(x.qs[b, j]))`.
   - No post-logit transformation is applied.
