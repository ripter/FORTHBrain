# Native Causal Depthwise Convolution Contract

Operation id: `ssm.conv.f32`
Forth boundary: `op-ssm-conv`
Portable reference: `ssm-conv-f32` in `src/qwen35-recurrent.fs`
Native candidate: `ssm-conv-f32-forth-neon` (`src/arm64/generate-ssm.fs`)

## Forth signature

```forth
op-ssm-conv ( x hist out newhist w conv-dim kernel -- )
```

| Buffer | Type | Layout | Meaning |
|---|---|---|---|
| `x` | F32 | `[conv_dim]` | current qkv projection |
| `hist` | F32 | `[conv_dim][kernel-1]` | rolling history, oldest first |
| `out` | F32 | `[conv_dim]` | `SiLU(conv)` result |
| `newhist` | F32 | `[conv_dim][kernel-1]` | `window[1:]` for the next token |
| `w` | F32 | `[conv_dim][kernel]` | tap `t` applies to `window[t]` |

`ssm_conv1d.weight` is `[kernel, conv_dim]`; in memory `w[ch][tap]` is at
`ch*kernel + tap`.

## Mathematical order and semantics

For each channel `ch`:

```text
window  = [hist[ch][0], ..., hist[ch][kernel-2], x[ch]]
raw     = Σ_t w[ch][t] * window[t]          (binary64 accumulation)
out[ch] = f32( raw / (1 + exp(-raw)) )      (SiLU from the binary64 raw value)
newhist[ch][t] = window[t+1]                (t = 0 .. kernel-2)
```

- Tap `kernel-1` applies to the current projection; taps `0..kernel-2` apply to
  history oldest-first.
- Initial history is all zero. Reset/replay semantics are owned by
  `q35r-reset`/`q35r-block-token`, not by the kernel.
- The architecture's `q35r-block-inner` copies `newhist` into the layer history
  after the whole block succeeds, so a failure never leaves a half-rolled history
  visible to a valid state.
- `kernel == 1` has no history and writes no `newhist` element; the kernel must
  accept a null/empty `hist`/`newhist` pair in that case.
- `q35r-conv-hook` is invoked by the architecture **after** `op-ssm-conv` and
  before the split/L2 step; the kernel does not bypass it.

SiLU must be evaluated from the binary64 accumulator and rounded once to F32. Do
not round `raw` to F32 before the exponential; the portable contract keeps `raw`
in binary64 (the historical `q35r-f-acc` FVariable).

## Native ABI

```c
void ssm_conv_f32_forth_neon(
    const float *x, const float *hist, float *out, float *newhist,
    const float *w, size_t conv_dim, size_t kernel);
```

- Seven register arguments.
- `out` is written; `newhist` is written when `kernel > 1`; the input history is
  **not** modified by the kernel (the architecture performs the commit copy).
- `conv_dim == 0` is a valid no-op.
- Calls the platform binary64 `exp` only to reproduce the established SiLU
  rounding; no other library call is made. Callee-saved `x19..x24`, `x30`, and
  `d8` are preserved.
- The same channel/tap ordering is used for every kernel size; the `kernel=4`
  path taken by both Qwen3.5-0.8B and Qwen3.8-27B is the same general loop.

## Registration and selection

`backends/apple-arm64/backend.fs` registers `apple.ssm.conv` for `ssm.conv.f32`.
Loading the package does not activate it. `forthbrain-use-native` activates it;
`q35m-use-portable` restores `ssm-conv-f32`. `op-ssm-conv` is part of
`q35r-sig` and `q35m-sig`.
