# Native Gated DeltaNet Operation Contract

Operation id: `ssm.delta.f32`
Forth boundary: `op-ssm-delta`
Portable reference: `ssm-delta-f32` in `src/qwen35-recurrent.fs`
Native candidate: `ssm-delta-f32-native` (`src/ssm-native.fs`) wrapping
`ssm_delta_f32_forth_neon` (`src/arm64/generate-ssm.fs`)

## Forth signature

```forth
op-ssm-delta ( state q k v decay beta out n-v n-k s-k -- )
```

All arguments are explicit; no model name, layer number, or 0.8B/27B dimension is
present in the kernel.

| Buffer | Type | Layout | Meaning |
|---|---|---|---|
| `state` | F32 | `[n_v][s_k][s_k]`, `M[i][j] = S[j][i]` | pinned transposed recurrent matrix per value head |
| `q` | F32 | `[n_k][s_k]` | L2-normalised query per key head |
| `k` | F32 | `[n_k][s_k]` | L2-normalised key per key head |
| `v` | F32 | `[n_v][s_k]` | value per value head |
| `decay` | **F64** | `[n_v]` | `exp(g[h])`, evaluated in binary64 by the architecture layer |
| `beta` | F32 | `[n_v]` | sigmoid gate |
| `out` | F32 | `[n_v][s_k]` | recurrent output (also used as per-head delta scratch) |

Value head `h` uses key head `h mod n_k`, matching the established 009F portable
reference. This is the arithmetic the 27B `48:16` expansion needs; the kernel never
assumes `n_v == n_k`. Verifying the pinned 27B grouping convention itself requires
executing the 27B model (Experiment 009I).

## Mathematical order

For each value head `h`, with `hk = h mod n_k`:

1. **Decay:** `M[i][j] = f32(M[i][j] * decay[h])` for every element.
2. **Prediction:** `p[i] = Σ_j (double)M[i][j] * (double)k[hk][j]` in binary64,
   then `delta[i] = f32(((double)v[h][i] - p[i]) * (double)beta[h])`.
3. **Correction:** `M[i][j] = f32((double)M[i][j] + (double)delta[i] * (double)k[hk][j])`.
4. **Output:** `out[h][i] = f32((Σ_j (double)M[i][j] * (double)q[hk][j]) * scale)`,
   where `scale = 1.0 / sqrt((double)s_k)` computed in binary64.

The ordering decay → prediction → correction → output is part of the contract and
must not be reassociated across phases. Within a reduction, an implementation may
use multiple binary64 accumulators and reduce at the end; the established native
kernel is bit-identical to the portable reference on captured 0.8B data.

Every `state` and `out` store rounds once to IEEE binary32. `decay` stays binary64
through the multiply so the portable reference is reproduced; do not round it to
F32 at the boundary.

## Native ABI

```c
void ssm_delta_f32_forth_neon(
    const float *state, const float *q, const float *k, const float *v,
    const double *decay, const float *beta, float *out,
    const size_t *dims);   /* dims = { n_v, n_k, s_k } */
```

- Eight register arguments (AAPCS64 x0..x7); dimensions travel through `dims` so
  the libcc binding never needs stack arguments.
- `state` and `out` are read/written in place; `q`, `k`, `v`, `decay`, `beta` are
  read-only.
- `n_v == 0` or `s_k == 0` is a valid no-op (used for binding prewarm).
- `s_k` need not be a multiple of four; the kernel has a 4-element AdvSIMD fast path
  and a scalar binary64 tail.
- Uses only baseline ARMv8.0-A AdvSIMD; no SVE/SME/BF16/dot-product instruction.
- Preserves all callee-saved registers (`x19..x28` are saved/restored).

## Registration and selection

`backends/apple-arm64/backend.fs` registers the candidate as `apple.ssm.delta`
for operation `ssm.delta.f32`. Loading the package only records the candidate; it
never replaces an active operation. `forthbrain-use-native` explicitly activates
it through `backend-activate-op`. `q35m-use-portable` restores `ssm-delta-f32`.

`op-ssm-delta` is part of `q35r-sig` and `q35m-sig`, so switching it invalidates
persistent hybrid state exactly like the existing matvec/attention switches.

## State ownership and failure

The architecture owns allocation, zeroing and lifetime. The kernel mutates only
`state` and `out` for the supplied layer and heads. If a later step in the block
throws, `q35r-block-token` rolls back the committed length/position and marks the
state invalid; a reset is required. The kernel itself has no hidden state and is
deterministic for identical inputs.
