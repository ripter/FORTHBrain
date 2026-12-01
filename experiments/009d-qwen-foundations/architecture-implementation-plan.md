# Qwen35 Architecture Implementation Plan (after 009D)

This plan separates verified facts from assumptions. It is not implemented.

## Verified from the target GGUF

- architecture `qwen35`
- 64 trunk blocks + one MTP/NextN block
- full-attention block indices `3,7,11,...,63` and MTP block `64`
- remaining trunk blocks are gated delta-net linear-attention blocks
- dimensions: `d_model=5120`, `d_ff=17408`, heads 24, KV heads 4, head dim 256
- SSM: conv kernel 4, state 128, group count 16, time-step rank 48, inner 6144
- RoPE base 1e7, dimension count 64, sections `[11,11,10,0]`
- tensor inventory and shapes in `009c-model-architectures/qwen-model-inventory.json`
- tensor types: Q8_0, BF16, F32 only
- tokenizer pre `qwen35`, 248320 tokens, 247587 merges
- target template in `qwen-chat-template.txt`

## Verified full-attention tensor shapes

For a full-attention block:

```text
attn_norm.weight          F32   [5120]
attn_q.weight             BF16  [5120,12288]   # Q + gate, 2 * 24 * 256
attn_k.weight             BF16  [5120,1024]    # 4 * 256
attn_v.weight             BF16  [5120,1024]    # 4 * 256
attn_q_norm.weight        F32   [256]
attn_k_norm.weight        F32   [256]
attn_output.weight        Q8_0  [6144,5120]
post_attention_norm.weight F32  [5120]
ffn_gate.weight           Q8_0  [5120,17408]
ffn_up.weight             Q8_0  [5120,17408]
ffn_down.weight           Q8_0  [17408,5120]
```

Sequence (from the pinned llama.cpp qwen35 graph, to be re-verified block by block):

1. RMSNorm with `attn_norm`.
2. `attn_q` projects to 12288 values; split into Q (`head_dim*n_head`) and gate
   interleaved per head. Q is RMS-normalized per head with `attn_q_norm`.
3. K/V projections, K RMS-normalized per head with `attn_k_norm`.
4. MRoPE using the section layout and frequency base; causal GQA with 24/4 heads.
5. Sigmoid gate on attention output, then `attn_output` projection.
6. Residual, `post_attention_norm`, dense SwiGLU FFN, residual.

Open implementation detail: exact interleaving/layout of Q and gate in the BF16
`attn_q` rows and the exact rotary section/position layout must be verified against
pinned code and a small reference model, not assumed from dimensions alone.

## Verified linear-attention tensor shapes

For a gated delta-net block:

```text
attn_norm.weight          F32   [5120]
attn_qkv.weight           Q8_0  [5120,10240]   # Q/K/V intermixed
attn_gate.weight          Q8_0  [5120,6144]    # z gate
ssm_conv1d.weight         F32   [4,10240]
ssm_dt.bias               F32   [48]
ssm_a                     F32   [48]
ssm_beta.weight           Q8_0  [5120,48]
ssm_alpha.weight          Q8_0  [5120,48]
ssm_norm.weight           F32   [128]
ssm_out.weight            Q8_0  [6144,5120]
post_attention_norm.weight F32  [5120]
ffn_*                     Q8_0  same as full attention
```

Persistent state per linear layer:

- convolution history for kernel 4 over `conv_dim = 2*16*128 + 48*128 = 10240`;
- delta-net recurrent state with 48 value heads of dimension 128 and key/state
  dimension 128;
- no conventional KV cache for these layers.

Sequence to implement from the pinned graph:

1. `attn_qkv` and `attn_gate` projections.
2. Causal conv1d state update and SiLU.
3. Split Q/K/V; L2-normalize Q and K.
4. Beta sigmoid; alpha + `ssm_dt` bias, softplus, multiply by `ssm_a`.
5. Delta-rule recurrent update with gates.
6. Gated RMSNorm using `ssm_norm` and SiLU(z).
7. `ssm_out`; residual; post-attention norm; dense FFN; residual.

The exact delta recurrence update order, gate layout, and state indexing must be
taken from the pinned `build_layer_attn_linear`/`build_recurrent_attn` code and
validated numerically.

## State and capture plan

- Define an architecture-owned hybrid state with per-layer `conv_state` and
  `recurrent_state` plus KV state only for full-attention layers.
- Expose reset/rebuild and opaque state bytes through the 009C contract.
- Preserve committed token history for diagnostics.
- Capture representative intermediates without modifying the production path:
  - after RMSNorm;
  - Q/K/V projections and post-RMSNorm values;
  - RoPE-transformed Q/K;
  - attention/gate output;
  - conv output;
  - beta/alpha/gate scalars;
  - recurrent state before/after;
  - FFN gate/up/down and residuals.
- Compare each site against pinned llama.cpp `cb()` captures on the small reference
  model before attempting the 27B.

## Immediate order of work

1. Authorize/download/inspect the Qwen3.5-0.8B reference (see
   `reference-model-selection.md`).
2. Build a `qwen35` architecture package that validates the small model inventory
   but intentionally refuses execution.
3. Implement a full-attention layer only, against captured reference tensors.
4. Implement a single linear-attention layer and its state update.
5. Compose one full + one linear block; verify state and logits.
6. Extend to the complete small model, then the 27B.

Do not begin by implementing all 27B layers or MTP/vision.
