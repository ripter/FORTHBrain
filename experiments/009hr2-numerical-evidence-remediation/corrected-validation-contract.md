# Corrected validation contract

This contract governs the active 009F/009H.1 tests as corrected by 009HR.2 and
the new verification tools. It does not rewrite any historical experiment.

## Recurrent inputs

- Early, middle and late sampled linear layers: `0, 4, 17, 22` of Qwen3.5-0.8B.
- Layer 0 is fed `model.input_embed`.
- Layers 4, 17 and 22 are fed the actual captured preceding-layer outputs
  `l_out-3`, `l_out-16` and `l_out-21`. Token embeddings are never substituted
  at a later layer.
- All 23 selected token positions are compared.
- The reference is pinned llama.cpp
  `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, CPU-only, per-token
  `LLAMA_CAP_STEP=1` captures.

## Convolution history

The state layout is `[conv_dim, kernel-1]`, oldest first, where

```text
conv_dim = 2 * (n_k * s_k) + (n_v * s_k)
         = 2 * key_dim + value_dim
```

A layer slot starts at `slot * conv_dim * (kernel-1)` floats, where
`slot = layer - (layer+1)/4`. The prior active 009H.1 test and the archived
`compare-layers-009h1.py` used `(kernel-1) * ssm.inner_size` and therefore
covered only one third of the 0.8B layer and the wrong slot. The corrected tools
use the formula above and assert the full history length.

The complete history includes the final committed state after the last real
token. Because the reference capture only exposes the pre-step state at token
`t`, one extra reference token is decoded solely to obtain `conv_states` at
`t = N`; it is not included in the 23-token numerical comparison.

## DeltaNet reference

For each value head `h`, key head is `h % n_k`. The order is fixed:

1. decay every state element and store F32;
2. binary64 prediction, then F32 delta;
3. binary64 correction, then F32 state store;
4. binary64 output reduction, F32 output store.

The printed source check confirms pinned llama.cpp uses
`iq1 = iv1 % neq1` and `ik1 = iv1 % nek1`, so the modulo mapping is the pinned
mapping, not an assumption.

## Independent convolution reference

For each channel:

```text
window  = [history[0..kernel-2], x]
raw     = sum_t w[t] * window[t]     in binary64
out     = f32(raw / (1 + exp(-raw)))   single store
newhist = window[1..kernel-1]
```

The historical 009H.1 oracle rounded `raw` to F32 before `exp`. That is
incorrect for the portable contract. The corrected oracle matches the portable
Forth kernels exactly on all synthetic cases. The legacy error is retained as a
negative control (maximum `2.384e-7`).

Q8_0 emulation stores the scale as binary16, uses the binary32 scale for
`1/d` during quantization, and uses the stored binary16 scale for
dequantization. `ties='even'` matches the ARM64 NEON quantizer; `ties='away'`
is used only to expose the scalar reference's `roundf` tie difference.

## Numerical versus byte equality

Two claims are kept separate:

- **numerical equality**: zero nonzero element differences after conversion;
- **bit-identical/byte equality**: identical raw IEEE byte representations.

The active 009F batch/step claim now asserts both, and only calls the result
bit-identical after the byte comparison. `native-equivalence-results.json`
reports `max_abs`, `max_rel`, RMS, cosine, nonzero-difference counts and byte
differences for every stage and state.

## Complete-model positions and labels

The five selected positions are compared individually. Configuration labels are:

| Label | DeltaNet | Convolution |
|---|---|---|
| A | portable | portable |
| B | native | portable |
| C | portable | native |
| D | native | native |
| D4w | native | native, 4 workers |

The 009G.2 logit bounds are applied at every position. The 009G.2 final-hidden
bound is asserted at the final position, which is the scope under which it was
established. Intermediate hidden metrics are recorded; a breach is reported in
`regression-results.json` and `remaining-findings.md`, not converted into a new
pass/fail test after the fact.

## Tolerances

No established tolerance was relaxed. The 009F block/state/conv tolerances and
the 009G.2 complete-model bounds are unchanged.

## Reproduction

```sh
# Corrected synthetic oracle (portable kernels)
python3 experiments/009hr2-numerical-evidence-remediation/tools/synthetic_oracle.py \
  --output experiments/009hr2-numerical-evidence-remediation/independent-oracle-results.json

# Actual captured recurrent inputs (all positions, final state, native equivalence)
python3 experiments/009hr2-numerical-evidence-remediation/tools/actual_capture_validation.py \
  --outdir experiments/009hr2-numerical-evidence-remediation

# Corrected A/B/C/D all-position complete-model comparison
python3 experiments/009hr2-numerical-evidence-remediation/tools/complete_model_all_positions.py \
  --output experiments/009hr2-numerical-evidence-remediation/complete-model-comparison-results.json

# Bounded F03 re-evaluation
python3 experiments/009hr2-numerical-evidence-remediation/tools/extended_discrepancy.py \
  --output experiments/009hr2-numerical-evidence-remediation/extended-numerical-discrepancy-results.json
```
