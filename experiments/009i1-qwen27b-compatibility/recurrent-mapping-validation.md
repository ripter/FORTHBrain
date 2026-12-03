# Recurrent configuration and head-mapping validation

## Actual target metadata

| Quantity | Value | Derivation |
|---|---:|---|
| `s_k` | 128 | `qwen35.ssm.state_size` |
| `n_k` | 16 | `qwen35.ssm.group_count` |
| `n_v` | 48 | `qwen35.ssm.time_step_rank` |
| `ssm.inner_size` | 6,144 | equals `s_k * n_v` |
| Key dimension | 2,048 | `s_k * n_k` |
| Value dimension | 6,144 | `s_k * n_v` |
| Conv dimension | 10,240 | `2*key + value` |
| Conv kernel | 4 | `qwen35.ssm.conv_kernel` |
| Recurrent layers | 48 | trunk layers not divisible by 4 (zero-based) |
| Per-layer conv history | 122,880 B | `10240 * 3 * 4` |
| Per-layer delta state | 3,145,728 B | `48 * 128 * 128 * 4` |
| All-layer recurrent state | 156,893,184 B | `48 * (122880 + 3145728)` |

## Pinned-source basis

- `src/llama-hparams.cpp:347-348` defines the executable layer count as
  `n_layer_all - n_layer_nextn`.
- `src/models/qwen35.cpp:20-21` marks recurrent layers only for
  `i < n_layer()` and `(i+1) % full_attention_interval != 0`.
- `ggml/src/ggml-cpu/ops.cpp:11124-11128` maps value head `iv1` to key head
  `iv1 % neq1` (and to the state head with the same modulo form).

## Targeted synthetic validation

`tests/qwen27b-recurrent-mapping-009i1.fs` runs one portable DeltaNet step with
the **actual target geometry** `n_v=48`, `n_k=16`, `s_k=128`, a non-zero
initial state, distinct key vectors per key head, per-head decay and beta. It
dumps the input state, q/k/v, decay, beta, output and post-step state.

The independent Python reference in
`tests/test_qwen27b_compatibility_009i1.py::test_09` reproduces the portable
operation in binary64 accumulation with binary32 stores and the transposed
state layout `M[i][j] = S[j][i]`.

Results:

| Comparison | Max abs | Row-relative | Cosine | Bit equal |
|---|---:|---:|---:|---|
| Output `[48,128]` | 0.0 | 0.0 | 1.0 | yes |
| State `[48,128,128]` | 0.0 | 0.0 | 1.0 | yes |

To show the mapping is not incidental, the same reference using `h mod 4`
instead of `h mod 16` differs from the executed output by
`1.5742308497428894` maximum absolute. The modulo-16 mapping is therefore
observable in the test, not merely assumed.

## Claim boundary

This validates the target **dimensions and head mapping** of the reusable
recurrent operation. It does not validate an actual 27B recurrent block:
no target embedding, attention projection, convolution weights or FFN weights
were executed. That is the next staged milestone.
