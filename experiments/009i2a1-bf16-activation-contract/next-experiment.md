# Next experiment — remaining stage-D recurrent divergence

**Status:** stage C is resolved by the selectable BF16 activation contract.
Stage D is accepted for the representative full-attention layers (31, 63).
The representative recurrent layers (30, 62) still exceed the fixed absolute
block/output bounds.  The complete 64-layer trunk remains out of scope.

## What is resolved

- Actual layer-3 Q/gate, K, V, Q/K after RoPE, attention pre-gate, output
  projection, FFN and block output now pass the fixed 009I.1 stage-C bounds
  under `bf16-act-reference`.
- Q/gate, K and V projections are bit-identical to the pinned GGML execution
  and captured reference for all eight scored tokens.
- Layers 31 and 63 pass the same fixed local bounds.

## Concrete remaining blocker

Layers 30 and 62 are Q8_0-weight recurrent layers.  Their weights do not
exercise the BF16 activation contract, and their results are bit-identical
between mode A and mode B.  Against the fixed stage-B/D bounds:

| Layer | Block max abs | Relative | Cosine | Fixed absolute |
|---:|---:|---:|---:|---|
| 30 | `7.594e-3` | `3.70e-5` | `0.999999853` | fail 3.80× |
| 62 | `1.026e-2` | `5.98e-5` | `0.999999983` | fail 5.13× |

The earliest layer-30 stage over `2e-3` is `linear_attn_out` /
`attn_residual` (`2.267e-3`); the FFN then grows the error.  Layer 62's first
over-bound stage is the FFN (`ffn_swiglu` `1.210e-2`).  Relative and cosine
criteria pass throughout.

The 009I.1 plan has no stage-D dynamic-range clause.  The stage-B clause was
specific to layer 0 (target/0.8B layer-0 RMS ratio `6.0785`) and must not be
retrospectively extended.  The unscaled misses are preserved above.

## Scoped follow-up

1. Isolate the recurrent-layer Q8_0 contract at layers 30 and 62:
   - activation quantization (`op-quant-q8_0`) scale/rounding;
   - Q8_0 dot accumulation order versus pinned GGML (the pinned path uses
     float/SIMD chunk sums, while portable Forth uses exact integer block sums
     and binary64 scaling);
   - whether the fixed `2e-3` absolute block bound is meaningful at this depth
     and dynamic range.
2. Predeclare any depth-dependent absolute criterion in a **new** acceptance
   plan before measuring, using corresponding target/reference activation RMS
   values or a justified error-growth model.  Do not reuse the layer-0 rule
   without a new declaration.
3. If the fixed bound is retained, record the first failing stage and stop
   rather than widening the gate.
4. Re-run layers 30/62 and, only if they pass, re-open the complete-trunk
   milestone.

## Out of scope

No complete 27B trunk, public registration, generation, MTP, vision, GPU,
training, or broad autotuning.  F03 remains a separate unresolved 0.8B finding
and is not explained by this BF16 work.
