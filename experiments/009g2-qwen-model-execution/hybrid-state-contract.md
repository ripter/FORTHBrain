# Whole-Model Hybrid State and Lifecycle Contract (Experiment 009G.2)

## Validity

`q35m-valid?` is true only when all of the following hold:

1. the model is allocated and bound to the current mapped Brain generation;
2. the whole-model operation/intervention signature matches;
3. the full-attention block signature and KV state are valid;
4. the recurrent block signature and conv/recurrent state are valid.

The whole-model signature covers the mapped Brain address/generation,
`op-rmsnorm`, `op-silu-mul`, `op-attn-cached`, `op-matvec-q8_0`,
`op-matvec-f16`, `op-matvec-bf16`, `op-matvec-f32`, `op-quant-q8_0`,
`q35-attn-gate-hook`, `q35r-conv-hook`, and `q35m-layer-hook`.

## Commit

A token is committed only after every layer and the final RMSNorm succeed. The
model then appends the token id, increments length, and synchronizes the shared
block lengths/positions. Logits projection does not modify hybrid state.

## Failure policy

- Precondition failures (invalid token, capacity, context, no valid state) throw
  before any state is modified; the previous valid state remains valid.
- Any failure after execution starts invalidates all three validity flags
  (whole model, KV, recurrent). Partial layer state is never reported as valid.
- Recovery is explicit: `q35m-reset`, or `q35m-rebuild` to replay the committed
  token history under the current operations/hooks. No large state copies are
  made except a temporary copy of the token-id history during rebuild.

## Reset / rebuild / replay

- `q35m-reset` zeroes KV, conv history, and recurrent matrices; sets length 0 and
  position base 0; refreshes the signature.
- `q35m-rebuild` copies the committed token ids, resets, restores `pos0`, and
  replays the same token sequence through the complete model.
- Sequential stepping, prefill, reset/replay, and rebuild are required to be
  bit-identical for the same operations and hooks.

## Release

`q35m-free` releases KV, recurrent state, all block scratch, model scratch, and
history, and clears readiness. Reinitialization and allocation on a new Brain are
supported.

## Interventions

`q35m-layer-hook ( addr n layer -- )` is an in-place whole-model observation /
intervention point. Observation-only hooks must leave bytes unchanged. Because
the hook participates in the validity signature, changing it invalidates existing
hybrid state until reset/replay.
