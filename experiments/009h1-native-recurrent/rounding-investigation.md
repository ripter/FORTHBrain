# Bounded Numerical Rounding Investigation

## Motivation

Experiment 009H found that the earliest reference divergence on the archived
19-position teacher-forced sequence was one FP32 ULP in `blk.0.attn_norm`. The
mathematical portable RMSNorm computes `x * (1/sqrt(mean(x^2)+eps)) * w` with a
single binary64-to-FP32 rounding. Pinned GGML executes two graph nodes:
`RMS_NORM` stores `x*scale` as FP32, then `MUL` multiplies by `w` and rounds again.
The ULP difference propagates into Q8_0 activation quantization.

## Implementation

- `rms-norm-f32` remains the default mathematical reference in `src/nn-ops.fs`.
- `rms-norm-f32-ggml` was added **separately** in `src/nn-ops.fs`; it performs the
  same binary64 reduction and inverse RMS, then explicitly stores the intermediate
  `x*scale` to FP32 and reloads it before multiplying by `w`.
- Qwen block norm call sites now dispatch through the existing `op-rmsnorm`
  deferred boundary (they previously called `rms-norm-f32` directly). The default
  binding is still `rms-norm-f32`, so existing execution is unchanged.
- Explicit selection only:
  - `forthbrain-use-rmsnorm-ggml` / `q35m-use-rmsnorm-ggml`
  - `forthbrain-use-rmsnorm-portable` / `q35m-use-rmsnorm-portable`
- Switching `op-rmsnorm` invalidates hybrid state through `q35r-sig` and
  `q35m-sig`, exactly like the other operation replacements.

No historical tolerance or acceptance criterion was changed.

## Method

Workload: archived 19-position chat sequence
`248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068, 271, 248069,
271, 9419, 0, 2500, 628, 353, 1438`, teacher-forced through Qwen3.5-0.8B with the
009H native Q8_0/FP16 path, compared against pinned `llama.cpp` `fe14cad5`
(`build/scratch-009h/discrepancy/llama_cap19/result_output.bin`).

Driver: `build/rmsnorm-19-009h1.fs` (archived as evidence in the reproduction
notes). Each mode runs one sequential prefill and writes 19 logits rows.

## Results

| Metric (19 positions) | Portable default | GGML-matched two-node |
|---|---:|---:|
| Top-1 agreement | 19 / 19 | 19 / 19 |
| Top-5 set agreement | 18 / 19 | 18 / 19 |
| Max relative logit error | 0.029415 | **0.028495** |
| Max absolute logit error | 0.820072 | **0.765183** |
| Minimum cosine | 0.998079 | **0.998924** |
| Positions `max_abs > 0.5` | 6, 9, 10 | 6, 9, 10 |
| Positions `max_rel > 0.03` | none | none |
| Positions `cosine < 0.9995` | 6, 8, 10 | **6, 10** |

The two modes diverge progressively after position 2 (`~2e-6` at positions 0–2,
`0.178` at position 3, peak `0.623` at position 6). Position 8's cosine breach is
resolved by matching GGML's two-node rounding; the late-position absolute breaches
at 6, 9, 10 and cosine breaches at 6, 10 remain.

## Conclusion

- The GGML-execution-matched path is implemented, selectable and verified, but is
  **not** the default and does not silently replace the mathematical reference.
- It measurably improves agreement on the archived 19-position workload (13.4% of
  the peak absolute error removed, position 8 cosine breach resolved).
- **Extended numerical discrepancies remain** at chaotic late positions and are
  still attributable to discrete Q8_0 activation flips, not to a block or state
  defect (009H's block-replay experiment already isolated that).
- Making this mode a first-class CLI/autotune option, and extending the forensic
  trace to the GGML-matched path, is proposed for the next experiment rather than
  expanding this assignment.
