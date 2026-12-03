# Next experiment — resolve the target BF16 activation contract

**Status:** blocked at 009I.2A stage C. Do not run the representative-layer
acceptance gate or the complete 64-layer trunk until the blocker is resolved.

## Concrete blocker

Actual layer 3 QG/Q/K diverge because pinned GGML's BF16 matmul uses
`vec_dot_type = GGML_TYPE_BF16`: it rounds the F32 activation to BF16 before the
BF16 weight dot product. The validated FORTHBrain BF16 GEMV contract keeps the
activation in F32 and accumulates in binary64.

Evidence:

- float64 dot with F32 activation vs pinned `Qcur_full-3`: `1.68e-3` max
  (first 64 rows);
- float64 dot with BF16-rounded activation vs pinned `Qcur_full-3`: `2.38e-7`;
- FORTH QG vs F32-activation float64: `1.31e-7`;
- FORTH QG vs pinned capture: `8.11e-3` at token 0, up to `2.09e-2` over the
  sequence.

## Scoped milestone

1. Add a **separate, opt-in** BF16 activation-conversion operation (for example
   `op-matvec-bf16-ggml` or an explicit BF16 activation-rounding primitive)
   that rounds F32 activations to BF16 with round-to-nearest-even before the
   existing BF16 dot. Do not silently change the historical FORTHBrain BF16
   contract used by 009H/009I.1.
2. Keep the default portable/native BF16 GEMV bit-identical to its archived
   contract. Preserve all 0.8B regressions.
3. Select the GGML-contract operation only for actual target block execution
   under an explicit mode flag.
4. Re-run the exact 009I.2A workload on target layer 3 (and then 31/63) and
   verify that:
   - `Qcur_full`, Q/K after RoPE and `attn_pregate` satisfy the fixed stage-C
     bounds (`1e-3` abs/rel, cosine `0.99995` for Q/K; `2e-3` for attention);
   - block output satisfies `2e-3`/`1e-3`/`0.9999`;
   - exact K/V slot bytes remain identical;
   - active BF16 conversion is demonstrated by an independent Python probe,
     not assumed.
5. Only after stage C passes, re-open the representative-layer gate D with the
   same actual predecessor activations.
6. Do not execute the complete 64-layer trunk, MTP, generation, vision, GPU,
   training or public 27B registration in that experiment.

## Required evidence

- Exact target SHA-256, token IDs, positions, selected layers, worker counts.
- Per-stage max abs, relative error and cosine against the pinned captures.
- Before/after comparison of the old F32-activation contract and the new
  GGML-BF16 activation contract on identical buffers.
- Proof that the 0.8B default path and all historical archives are unchanged.
- A recorded decision if the stage-C gate still fails: stop and report, do not
  widen the bound.

## Out of scope

No new optimized kernel, no broad autotuning, no complete-model acceptance, no
change to F03's unresolved status.
