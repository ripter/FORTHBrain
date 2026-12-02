# Experiment 009F Preparation — Gated Delta-Net Linear-Attention Blocks

Derived from the actual 0.8B Brain (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`) and the pinned
llama.cpp `qwen35.cpp` (`build_layer_attn_linear`, `build_qkvz`, `build_gdn_l2_norm`,
`build_conv_state`, `build_rs`) and `llama-memory-recurrent.cpp`.

## Tensor inventory (0.8B linear layer, layer 0)

```text
blk.N.attn_norm.weight      F32   [1024]
blk.N.attn_qkv.weight       Q8_0  [1024, 6144]   key_dim*2 + value_dim
blk.N.attn_gate.weight      F16   [1024, 2048]   z gate
blk.N.ssm_conv1d.weight     F32   [4, 6144]      depthwise conv, kernel 4
blk.N.ssm_dt.bias           F32   [16]
blk.N.ssm_a                 F32   [16]
blk.N.ssm_beta.weight       F16   [1024, 16]
blk.N.ssm_alpha.weight      F16   [1024, 16]
blk.N.ssm_norm.weight       F32   [128]
blk.N.ssm_out.weight        F16   [2048, 1024]
blk.N.post_attention_norm.weight F32 [1024]
blk.N.ffn_{gate,up,down}    F16/Q8_0  same as full attention
```

27B differences: `ssm_dt_rank = 48`, `ssm_d_inner = 6144`, so
`value_dim = 6144`, `conv_dim = 2*16*128 + 48*128 = 10240`, `ssm_norm` is
`[128]` per head with 48 value heads, and the projections are Q8_0.

`beta_alpha` is stored as two separate tensors here; llama.cpp concatenates them
only when `ssm_beta_alpha_cat` exists (not in this Brain).

## Dimensions

```text
head_k_dim = ssm.state_size        (128)
head_v_dim = ssm.d_inner / ssm.dt_rank
num_k_heads = ssm.group_count      (16, fixed)
num_v_heads = ssm.dt_rank          (16 in 0.8B, 48 in 27B)
key_dim   = head_k_dim * num_k_heads
value_dim = head_v_dim * num_v_heads
conv_dim  = 2*key_dim + value_dim
```

Note the asymmetric mapping: 16 key heads and `dt_rank` value heads. Each value head
has its own (alpha, beta, dt, A) scalar and its own recurrent matrix; key heads are
pooled/expanded to value heads by `head_v_dim/head_k_dim` grouping in the delta rule
(to be confirmed against the pinned graph before implementation).

## Execution sequence (to implement exactly)

1. `xnorm = RMSNorm(x, attn_norm)`.
2. `qkv = attn_qkv · xnorm`, `z = attn_gate · xnorm`.
3. `beta = sigmoid(ssm_beta · xnorm)`, `alpha = ssm_alpha · xnorm`.
4. `alpha_biased = alpha + ssm_dt.bias`; `alpha_sp = softplus(alpha_biased)`;
   `gate = alpha_sp * ssm_a` (A is stored as `-A_log.exp()`).
5. Causal depthwise conv1d over `conv_dim` channels, kernel 4, using the persistent
   convolution history; then SiLU.
6. Split the convolved vector into Q, K (`key_dim` each) and V (`value_dim`).
7. L2-normalize Q and K per key head (`eps = f_norm_rms_eps`); llama.cpp's
   `build_gdn_l2_norm`.
8. Delta-rule recurrent update per value head:
   `S <- S * exp(gate)`, then the rank-1 update with `beta`, `K`, `V - S·K`,
   then `o = S·Q`.
9. Gated RMSNorm with `ssm_norm` and `silu(z)`.
10. `ssm_out · o`; residual; `post_attention_norm`; dense FFN; residual.

The exact update order, normalization placement and head mapping must be read from
the pinned `ggml_gated_delta_net` / `build_recurrent_attn` implementation before any
Forth code is written. Do not infer them from the tensor shapes.

## Persistent state

Per linear layer:

- convolution history: `[kernel-1, conv_dim]` F32 (or the layout the pinned
  `build_conv_state` uses);
- recurrent state: `[num_v_heads, head_v_dim, head_k_dim]` F32
  (0.8B: 16×128×128 = 262,144 elements = 1 MiB per layer; 27B: 48×128×128).

No conventional KV cache for these layers. State must support reset, replay,
snapshot/rollback on failure, and the same signature-based validity policy as the
full-attention state.

## Independent reference strategy

1. Capture the *input* hidden state to a linear layer plus
   `linear_attn_qkvz`, `linear_attn_qkv_mixed`, `z`, `beta`, `alpha`,
   `conv_output_raw`, `conv_output_silu`, `q_conv`, `k_conv`, `v_conv`,
   `state_predelta`, `state_postdelta`, `attn_out`, `ssm_out` with the pinned
   `cb_eval` tool extended to the linear-layer callback names.
2. Write an independent Python implementation of the recurrence using the pinned
   tensor bytes, and require agreement with the capture before any Forth work.
3. Implement one linear block in Forth against those tensors, then a full+linear
   pair, then the complete 0.8B trunk, then the 27B.

## Non-goals for 009F unless separately authorized

MTP execution, vision, tools, training, and broad native optimization. A native
delta-net kernel is a later, separately timed competitor.
