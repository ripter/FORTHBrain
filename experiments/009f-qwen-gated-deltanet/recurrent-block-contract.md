# qwen35 Gated DeltaNet Recurrent Block Contract

Traced from pinned llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`:
`src/models/qwen35.cpp` (`build_layer_attn_linear`, `build_qkvz`, `build_norm_gated`),
`src/models/delta-net-base.cpp` (`build_conv_state`, `build_recurrent_attn`,
`build_delta_net`), `src/models/models.h` (`build_gdn_l2_norm`),
`ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_gated_delta_net_one_chunk`,
`ggml_compute_forward_ssm_conv_f32`), `ggml/src/ggml-cpu/unary-ops.cpp`
(sigmoid, softplus).

## Tensor inventory (0.8B linear layer)

| Tensor | Type | ne0 | ne1 |
|---|---|---|---|
| `attn_norm.weight` | F32 | 1024 | – |
| `attn_qkv.weight` | Q8_0 | 1024 | 6144 = Q(2048)+K(2048)+V(2048) |
| `attn_gate.weight` | F16 | 1024 | 2048 (`value_dim`) |
| `ssm_conv1d.weight` | F32 | 4 (kernel) | 6144 (`conv_dim`) |
| `ssm_dt.bias` | F32 | 16 (`n_v`) | – |
| `ssm_a` | F32 | 16 | – |
| `ssm_beta.weight` | F16 | 1024 | 16 |
| `ssm_alpha.weight` | F16 | 1024 | 16 |
| `ssm_norm.weight` | F32 | 128 (`s_k`) | – |
| `ssm_out.weight` | F16 | 2048 | 1024 |
| `post_attention_norm.weight` | F32 | 1024 | – |
| `ffn_{gate,up,down}` | F16/Q8_0 | as in the full-attention block | |

Dimensions are derived, never hardcoded:

```text
s_k        = ssm.state_size                    (128)
n_k        = ssm.group_count                   (16)
n_v        = ssm.time_step_rank                (16 in 0.8B, 48 in 27B)
key_dim    = s_k * n_k
value_dim  = s_k * n_v                         (= ssm.inner_size)
conv_dim   = 2*key_dim + value_dim
```

## Execution (one token)

1. `xnorm = RMSNorm(x, attn_norm)`.
2. `qkv = attn_qkv · xnorm` laid out `[Q(key_dim) | K(key_dim) | V(value_dim)]`.
3. `z = attn_gate · xnorm` (`value_dim`).
4. `beta[h] = sigmoid((ssm_beta · xnorm)[h])`, `h = 0..n_v-1`.
5. `alpha[h] = (ssm_alpha · xnorm)[h]`.
6. `g[h] = softplus(alpha[h] + ssm_dt[h]) * ssm_a[h]`, with
   `softplus(x) = x > 20 ? x : log1p(exp(x))` exactly as the pinned CPU op.
7. Causal depthwise convolution over `[history(3) | qkv]` with kernel 4 and
   `ssm_conv1d`, then SiLU. See `convolution-contract.md`.
8. Split the convolved vector into `q`, `k` (`key_dim` each, `n_k` heads of
   `s_k`) and `v` (`value_dim`, `n_v` heads).
9. L2-normalise each q and k head: `x / sqrt(sum(x²) + eps)`. The pinned helper is
   `rms_norm(x, eps/n) * 1/sqrt(n)`, algebraically identical.
10. Delta rule for value head `h`, key head `h mod n_k`, with the state stored as
    `M[j][i] = S[i][j]` per head (the pinned layout):
    ```text
    M      *= exp(g[h])
    d[j]    = (v[j] - dot(M[j], k)) * beta[h]        j = 0..s_k-1
    M[j][i] += d[j] * k[i]
    o[j]    = dot(M[j], q) / sqrt(s_k)
    ```
    Order is decay → prediction → correction → output; the output uses the
    updated state, exactly as the pinned kernel.
11. Gated RMSNorm per value head: `gated[h] = RMSNorm(o[h], ssm_norm) * silu(z[h])`.
12. `out = ssm_out · gated`.
13. `residual = x + out`; `post = RMSNorm(residual, post_attention_norm)`;
    `ffn = ffn_down · (silu(ffn_gate·post) * (ffn_up·post))`; `y = residual + ffn`.

## Precision and quantization

- Q8_0 weights use Q8_0-quantized activations and the integer block dot
  (`op-quant-q8_0` + `op-matvec-q8_0`), matching `ggml_mul_mat`.
- F16/BF16/F32 weights decode elementwise; dot products accumulate in binary64.
- The convolution is computed in binary64 and stored as binary32 (GGML uses
  float32 accumulation; the difference is below 1e-6 on real data).
- The delta-rule dot products use binary64 accumulation (GGML's `vec_dot_f32` sums in
  double); decay, correction and output are elementwise binary64 → binary32.
- No biases exist in this block; `ssm_dt.bias` is the only bias and is applied to
  alpha.

## 0.8B vs 27B

Same contraction, different `n_v` (`dt_rank`) and `inner_size`, hence different
`value_dim`/`conv_dim`; the key-head expansion is `h mod n_k`, which is 1:1 in the
0.8B and 3:1 in the 27B. See `target-model-comparison.md`.

## Not implemented

MTP/NextN, complete hybrid generation, vision, tools.
