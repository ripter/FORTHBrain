# State Memory Analysis

## Recurrent state (implemented)

Per linear-attention layer:

```text
convolution history = conv_dim * (kernel-1) * 4 bytes
recurrent matrix    = n_v * s_k * s_k * 4 bytes
```

| Model | conv/layer | recurrent/layer | layers | total |
|---|---|---|---|---|
| 0.8B | 6,144·3·4 = 73,728 B | 16·128·128·4 = 1,048,576 B | 18 | 20,201,472 B (19.3 MiB) |
| 27B | 10,240·3·4 = 122,880 B | 48·128·128·4 = 3,145,728 B | 48 | 156,893,184 B (149.6 MiB) |

The state is independent of sequence length; `q35r-alloc` takes a token capacity for
bookkeeping and capacity rejection only.

## Full-attention KV state (Experiment 009E, for scale)

Per full-attention layer: `2 * cap * n_kv * head_dim * 4` bytes (K and V).

| Model | per token | at 4096 tokens, all full layers |
|---|---|---|
| 0.8B (6 layers, 2 KV × 256) | 12,288 B | 50,331,648 B (48 MiB) |
| 27B (16 layers, 4 KV × 256) | 131,072 B | 536,870,912 B (512 MiB) |

## Block scratch

The recurrent block allocates approximately
`(d_model*2 + d_ff*3 + conv_dim*2 + value_dim*5 + key_dim*2)` floats: about 330 KiB
for the 0.8B and 1.2 MiB for the 27B (independent of sequence length).

## Scaling estimate for 27B hybrid execution

- persistent state at 4096 tokens: ≈ 149.6 MiB recurrent + 512 MiB KV.
- per-token compute (one linear block): qkv 10240·5120 = 52.4 M MAC, gate
  6144·5120 = 31.5 M, beta/alpha 2·48·5120 = 0.5 M, ssm_out 5120·6144 = 31.5 M,
  FFN 3·5120·17408 = 267.4 M → ≈ 383 M MAC, plus 4.6 M delta-rule MAC.
  At the measured portable Q8_0 rate (~2.8 ns/MAC) that is ≈ 1.1 s per linear block
  per token, i.e. the same order as a full-attention block: portable GEMV, not the
  recurrence, is the bottleneck.
