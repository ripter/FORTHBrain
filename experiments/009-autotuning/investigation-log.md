# Investigation Log — Experiment 009

## Starting point

- Verified clean tree at `3b25cacd8ec5e38dd0b3978d304a5ac86bb546e3`.
- Inventoried existing selectors and boundaries: `matvec-q4-q8`, `op-matvec-q8_0`,
  `op-matvec-q4_1`, `op-quant-q8_0`, `op-quant-q8_1`, `op-attn-cached`,
  `op-transformer-block`, `op-transformer-block-cached`, `op-lm-head`, the
  persistent worker pool, and the KV-cache signature.
- Confirmed no new numerical kernel was needed; all candidates already existed.

## Design choices

- Bounded staged search (21 candidates), not a Cartesian product.
- Validation before timing against portable scalar references.
- Median of 9 alternating-order rounds; 2% tie preference for established defaults.
- Profile is one `key=value` per line, no executable Forth text, no addresses.
- Apply only through existing DEFER boundaries; preserve user intervention hooks.

## Measurements that shaped the result

- Q4_0 combined: fused4 23 µs vs fused2 28 µs vs rowloop 30 µs vs scalar 2,608 µs.
- Q8_0 vocabulary (49,152 x 576): fused2 464 µs vs fused4 470 µs vs rowloop 573 µs
  vs scalar 48,430 µs.
- Q4_1 ffn_down: fused4 20 µs, fused2 21 µs, rowloop 23 µs, scalar 1,358 µs.
- Cached attention combined across contexts 8..1023: GQA-3 287 µs, NEON stages
  312 µs, dotnative 4,002 µs, portable 6,399 µs.
- Worker combined Q4 gate + Q8 vocabulary: 4 workers 196 µs, 12 workers 227 µs,
  2 workers 249 µs, 8 workers 252 µs, 1 worker 480 µs.

## End-to-end result (the important negative finding)

The selected configuration (fused4 / fused2 / fused4 / GQA-3 / 4 workers) was
**slower** than the static native default on an independent workload:

```
B native      prefill 50,739 us  decode 26,197 us  total  76,936 us
C autotuned   prefill 58,261 us  decode 30,176 us  total  88,437 us  (1.149x)
```

The context-scaling ratio stayed between 1.145x and 1.266x slower across
16..1023 tokens. Isolated-kernel wins did not survive composition and worker
dispatch. This is reported as the experiment's actual result, not tuned away.

## Failed/abandoned attempts (preserved)

- The first independent evaluation included the full portable context-scaling
  sweep through 1023 tokens. Portable prefill at 1023 exceeded the bounded run
  budget (the 768-token point already took ~208 s), so the run was terminated and
  portable scaling was limited to contexts 16 and 128. Other configurations use
  all five contexts.
- An early profile parser used a line-oriented locals-heavy parser; it proved
  fragile under Gforth's locals/return-stack behavior and was replaced by a
  whole-file `key=value` search implemented in Forth with explicit global state.
- Profile loading requires the model to be allocated with `max-seq >= 5` so the
  tuner can prepare representative activations. Evaluation/test scripts allocate
  a larger model before loading. This requirement is documented; a smaller
  allocation is outside the supported tuning path.
- The profile format stores a measured SHA-256 and a structural Brain identity.
  The structural identity is what the Forth loader regenerates; the checksum is
  checked when present.

## Verification

- 5 focused autotuning tests passed.
- 13/13 focused + affected regression tests passed (autotune, Q8_1 boundary,
  portable selector/cache, activation probe, 007C KV cache, transformer block,
  Q4_1/Q8_1 kernels, native quantizers).
- All mutated/incompatible profiles rejected.
- Custom `op-transformer-block-cached` binding preserved across apply/restore.
- KV cache invalidated on apply and valid again after explicit reset.
- Demo profile round-trip reproduced the same selected tokens.
