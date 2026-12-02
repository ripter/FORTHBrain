# Causal Convolution Contract

Pinned reference: `ggml_compute_forward_ssm_conv_f32` and `build_conv_state` /
`build_conv_state_store` (`delta-net-base.cpp`, `llama-graph.cpp`).

## Layout

`ssm_conv1d.weight` is `[kernel, conv_dim]`: `ne0 = kernel` (taps contiguous per
channel), `ne1 = conv_dim`. In memory: `w[ch][tap]` at `(ch*kernel + tap)`.

The persistent convolution state is `[conv_dim, kernel-1]`, oldest first. For token
`t` the window is `[hist[0], hist[1], hist[2], x_t]` and

```text
conv[ch] = sum_tap w[ch][tap] * window[tap]
```

so tap 3 applies to the current projection and tap 0 to the oldest history entry.

## History update

After the token, `hist[ch] = [hist[1], hist[2], x_t]`. The pinned `conv_state_store`
writes the last `kernel-1` rows of `[history | new tokens]`, which is the same
rolling window; with a single-token step the new history is `[hist[1..2], qkv_t]`.

## Activation

`conv_output_silu = SiLU(conv_output_raw)`. Q/K/V are split *after* the SiLU.

## Verified

- Initial history is all zero and the first token sees `[0,0,0,x_0]`.
- Captured `conv_states` at step `t+1` equals the Forth history after step `t`
  (max abs 2.9e-6 at layer 0, 1.5e-5 at layer 4; the difference is the qkv
  activation-quantization difference, since the history stores the projection).
- `conv_output_raw` and `conv_output_silu` match the pinned capture to 1e-6.
- Kernel tap ordering, channel layout, rollover, reset and replay are covered by
  `tests/qwen35-recurrent-009f.fs` and the 27-state-check lifecycle driver.
- Capacity is bounded by `conv_dim*(kernel-1)*4` bytes per linear layer; the
  convolution weight is validated to have exactly `kernel × conv_dim` elements.

## Kernel = 1

The implementation supports `kernel = 1` (no history) and skips the history buffer
in that case; the 0.8B and 27B both use kernel 4.
