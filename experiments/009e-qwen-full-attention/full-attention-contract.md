# qwen35 Full-Attention Block Contract

Traced from pinned llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`:
`src/models/qwen35.cpp` (`build_layer_attn`, `build_layer_ffn`, `graph::graph`),
`src/llama-graph.cpp` (`build_qkv`, `build_norm`, `build_rope`, `build_ffn`), and
`ggml/src/ggml.c` / `ggml-cpu` for RoPE and multiplication semantics.

## Tensor layout and shapes (reference 0.8B)

| Tensor | Type | ne0 (K) | ne1 (M) |
|---|---|---|---|
| `blk.N.attn_norm.weight` | F32 | 1024 | – |
| `blk.N.attn_q.weight` | F16 or Q8_0 | 1024 | 4096 = 2·n_head·head_dim |
| `blk.N.attn_k.weight` | F16 or Q8_0 | 1024 | 512 = n_kv·head_dim |
| `blk.N.attn_v.weight` | Q8_0 | 1024 | 512 |
| `blk.N.attn_output.weight` | Q8_0 | 2048 = n_head·head_dim | 1024 |
| `blk.N.attn_q_norm.weight` | F32 | 256 = head_dim | – |
| `blk.N.attn_k_norm.weight` | F32 | 256 | – |
| `blk.N.post_attention_norm.weight` | F32 | 1024 | – |
| `blk.N.ffn_gate.weight` | F16 or Q8_0 | 1024 | 3584 |
| `blk.N.ffn_up.weight` | F16 or Q8_0 | 1024 | 3584 |
| `blk.N.ffn_down.weight` | F16 or Q8_0 | 3584 | 1024 |

FORTHBrain's GEMV convention (`W` row-major, `ne[0]=K` contiguous, `M` rows) matches
GGML exactly. No transposition is required.

## Execution order (verified numerically)

1. `xnorm = RMSNorm(x, attn_norm, eps)` — no `1 + w` offset; eps is
   `qwen35.attention.layer_norm_rms_epsilon` (9.99999997e-7).
2. `qg = attn_q · xnorm` — output is **interleaved per head**:
   `qg[h·2·head_dim .. +head_dim]` is Q for head `h`,
   `qg[h·2·head_dim+head_dim .. +head_dim]` is that head's attention gate.
   (`ggml_view_3d` with `nb1 = 2·head_dim·sizeof`, then offset `head_dim·sizeof`.)
3. `Q[h] = RMSNorm(q_head[h], attn_q_norm, eps)` per head.
4. `K = attn_k · xnorm`, `K[h] = RMSNorm(k_head[h], attn_k_norm, eps)` per head.
5. `V = attn_v · xnorm` (no normalization).
6. Q and K: text-only M-RoPE, which reduces to NEOX RoPE over the first
   `rope.dimension_count = 64` dimensions of each head (see
   `rotary-position-contract.md`).
7. Causal GQA over `n_head=8` queries and `n_kv=2` KV heads, mapping
   `h_kv = h / (n_head / n_kv)`, scale `1/sqrt(head_dim) = 1/16`, softmax in FP32.
8. `gated = attn · sigmoid(gate)` (elementwise over `n_head·head_dim`).
9. `attn_out = attn_output · gated`.
10. `residual = x + attn_out`.
11. `post = RMSNorm(residual, post_attention_norm, eps)`.
12. `ffn = ffn_down · (silu(ffn_gate · post) * (ffn_up · post))` —
    `ggml_swiglu_split(gate, up) = silu(gate)·up`.
13. `out = residual + ffn`.

The gate sigmoid is applied to the *attention output*, not to the FFN. There is no
bias tensor in any of these blocks, and no `swiglu` clamp (the metadata has none).

## Quantization boundary

GGML's `vec_dot_type` for `Q8_0` weights is `Q8_0`, so `ggml_mul_mat` quantizes the
raw F32 activation to Q8_0 per 32-element block (`amax/127`, f16 scale) and uses the
integer block dot. FORTHBrain reproduces this exactly with `op-quant-q8_0` +
`op-matvec-q8_0`. `F16` and `BF16` weights use elementwise decode into an FP64
accumulator. F32 weights are read directly.

A 1-quantum flip in activation quantization caused by a ~1e-6 upstream RMSNorm
difference can move a Q8_0 stage by ~1e-3; this is expected and documented in
`reference-methodology.md`. It is not a correctness relaxation: the f16-only layer 23
matches pinned llama.cpp to 9.5e-7.

## Not implemented here

Gated delta-net blocks (all layers where `(blk+1) % full_attention_interval != 0`),
the MTP/NextN block, sparse/expert FFN, vision and tool paths.
