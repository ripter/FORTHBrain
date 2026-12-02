# Investigation Log — Experiment 009F

## Baseline

- `HEAD` at start `40ce2ef5fa5e045e4556079c39b02f3cf09e66db`, clean tree.
- Read 009D/009E contracts and the 009E gated-deltanet plan; traced the pinned
  recurrent graph and CPU kernels before writing Forth.

## Pinned-graph findings

- The pinned delta-net kernel stores the state transposed (`M[j][i] = S[i][j]`),
  applies decay → prediction → correction → output in that order, and scales the
  output by `1/sqrt(s_k)`.
- `g` and `beta` are per-value-head scalars for qwen35 (the KDA vector-gate variant
  is not used).
- Q/K/V are split *after* the causal convolution + SiLU, not before.
- L2 normalization is `rms_norm(x, eps/n) * 1/sqrt(n)`, i.e. `x/sqrt(sum(x²)+eps)`.
- The convolution state is the last `kernel-1` inputs in ascending time order.
- `softplus` is `x > 20 ? x : log1p(exp(x))`; sigmoid is `1/(1+exp(-x))`.
- The pinned batch and per-token paths are **bit-identical**, so step captures are a
  valid reference for a sequential implementation.

## Implementation bugs found and fixed

- A first-order conv buffer index mistake (channel vs tap) produced wrong values;
  caught by comparing `conv_output_raw` against the capture.
- `{ }` locals declared inside loops were used for per-channel/per-head scalars; they
  are fragile in Gforth 1.0.2. Replaced with module variables and explicit loop
  indices.
- The SiLU accumulation left the accumulator on the FP stack every channel, which
  overflowed the FP stack after ~4096 channels and looked like an invalid memory
  access. Fixed with an explicit FVariable.
- `catch` inside a word with locals corrupted the frame; `q35r-block-token` now
  stores its arguments in variables and has no locals.
- `try-token` initially dropped four cells on the success path; corrected to drop
  restored arguments only on failure.
- A `bytes=` call was missing the second length argument, producing a stack
  underflow at the end of the lifecycle driver.
- Tensor validation had an extra `drop` on `case` matched paths, leaking tensor ids;
  rewritten without the extra drop and with a helper type predicate.
- Initial layer-0 `ffn_up` was assumed F16 from the 009E pattern but is Q8_0 in this
  Brain; the checks now accept all supported types and the type mix is recorded.

## Numerical disposition

- Block outputs match the per-token capture to 1.2e-7 … 9e-6 across layers
  (layer 0 is 1.6e-4 because its FFN mixes Q8_0 and F16).
- Recurrent state matches to ≤4.8e-6 (≤3.4e-7 relative).
- Convolution history matches to ≤1.5e-5.
- All Q8_0 intermediates are within the pre-declared bounds; the elementwise stages
  (norm, beta, alpha, gate) match to ~1e-7.
