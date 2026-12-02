# 0.8B vs 27B Gated DeltaNet Configuration

| Property | 0.8B (executed) | 27B (read-only inspection) |
|---|---|---|
| trunk blocks | 24 | 64 (+ MTP block 64) |
| linear-attention layers | 18 (all except 3,7,…,23) | 48 (all except 3,7,…,63) |
| full-attention layers | 6 | 16 (+ MTP) |
| d_model / d_ff | 1024 / 3584 | 5120 / 17408 |
| ssm.state_size (s_k) | 128 | 128 |
| ssm.group_count (n_k) | 16 | 16 |
| ssm.time_step_rank (n_v) | 16 | 48 |
| ssm.inner_size | 2048 | 6144 |
| value_dim = s_k·n_v | 2048 | 6144 |
| conv_dim = 2·key + value | 6144 | 10240 |
| key-head expansion | 1:1 | 3:1 (`h mod 16`) |
| conv kernel | 4 | 4 |
| RMS eps | 1e-6 | 1e-6 |
| qkv / gate / out | Q8_0 / F16 / F16 | Q8_0 / Q8_0 / Q8_0 |
| beta / alpha | F16 | Q8_0 |
| conv1d / dt / A / norm | F32 | F32 |
| ffn | F16 or Q8_0 | Q8_0 |

## What the 0.8B exercises

- every recurrent step: projections, causal convolution and history, L2
  normalization, decay/update gates, delta-rule state update, gated RMSNorm, output
  projection, residuals and dense FFN;
- 1:1 key/value head mapping (`h mod 16` with `n_v = n_k = 16`);
- both F16 and Q8_0 weight paths inside the same block;
- persistent convolution and recurrent state with rollback/invalidation.

## What it does not exercise

- the 27B's 3:1 key-head expansion (`n_v = 48`), though the implementation is
  written as `h mod n_k` and the metadata validation accepts any multiple;
- 27B dimensions (`conv_dim = 10240`, `value_dim = 6144`);
- Q8_0 gate/beta/alpha/out tensors (the 0.8B uses F16 for those);
- MTP/NextN and the complete hybrid layer schedule.

No additional model was downloaded; the 27B was inspected through the Experiment 009C
inventory and metadata.
