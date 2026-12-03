# Remaining findings and unresolved work

## Numerical acceptance

### F03 — extended 19-position discrepancy (unresolved)

The corrected re-evaluation reproduces the archived capture and the failures:

| Mode | Top-1 | Top-5 | Max abs | Per-position max rel | Min cosine | Abs > 0.5 | Cosine < 0.9995 |
|---|---:|---:|---:|---:|---:|---|---|
| fully portable default | 19/19 | 18/19 | 0.8200722 | 0.0294152 | 0.9980788 | 6, 9, 10 | 6, 8, 10 |
| fully portable + GGML norm | 19/19 | 18/19 | 0.7651832 | 0.0284949 | 0.9989243 | 6, 9, 10 | 6, 10 |
| native default | 19/19 | 17/19 | 0.7105584 | 0.0322922 | 0.9984040 | 6, 7, 9, 10 | 6, 10 |
| native + GGML norm | 19/19 | 17/19 | 0.7409897 | 0.0336752 | 0.9988669 | 6, 7, 9, 10 | 6, 10 |

The established absolute/cosine checks are not relaxed. The native mode also
breaches the `0.03` per-position relative bound at position 9, and its top-5 set
fails at positions 12 and 16.

Corrected attribution status:

- **Directly observed:** layer-0 RMSNorm is the first non-zero difference; the
  token-9 block-21 fp16 scale flips `0x25f4 -> 0x25f5`.
- **Demonstrated causal:** changing the RMSNorm rounding mode changes downstream
  logits; native execution changes the peak error.
- **Supported hypothesis:** discrete Q8_0/fp16 boundaries amplify small upstream
  differences chaotically.
- **Not demonstrated:** that block-21 element 672 is the amax (it is global index
  679), or that the block-21 scale flip alone seeds the position-10 error. The
  reference block's int8 quants are unchanged under the two scales.
- **Unresolved:** a complete causal chain from the first ULP to positions 6, 9
  and 10, and an acceptance-level fix.

### Intermediate hidden position 2 (new observation)

On the five-token complete-model workload, every A/B/C/D/D4w configuration has:

```text
position 2 final hidden: max_abs 0.5436678, max_rel 0.0250613, cosine 0.9995436
```

All logits at position 2 pass. The 009G.2 final-hidden bound (`0.5` abs, `0.02`
rel) was established for the final position; this observation is outside that
historical test's scope. It is recorded because the corrected comparison now
inspects every selected position. It should be investigated before the bound is
applied per position or before claiming all-position hidden parity.

## Deferred implementation findings

These were outside the assignment and remain at their prior status:

| Finding | Status |
|---|---|
| Worker-pool abort and release protocol | Deferred; not re-evaluated. |
| Mutable hook-policy invalidation | Partially covered by 009HR.1 for the observed component-reset path; arbitrary hook-internal policy changes remain a contract question. |
| SiLU operation replacement coverage | Not evaluated; the sampled generation observer still recorded zero calls. |
| Full 27B compatibility | Not evaluated; the 27B model was not executed. |
| General architectural refactoring | Deferred; no broad changes made. |

## New implementation defects

No new implementation defect was found. The corrected tests exposed validation
gaps and numerical acceptance observations, not a product-code fault. No
minimal implementation reproducer was required, and no implementation code was
changed.
