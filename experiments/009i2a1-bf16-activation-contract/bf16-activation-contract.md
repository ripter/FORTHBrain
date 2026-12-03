# BF16 activation numerical contract — 009I.2A.1

This document separates two explicit, selectable numerical contracts for
BF16-weight matrix-vector products.  Both use the same BF16 weight decode and
the same GEMV kernel; they differ only in how the F32 activation vector is
prepared.  The historical contract is the default and is not redefined.

## A. Precision-preserving (historical, default)

```text
y[m] = sum_k f32(W_bf16[m,k]) * x_f32[k]
```

- Activation `x` stays in binary32.
- BF16 weights are decoded exactly as the high 16 bits of binary32 (`u16 << 16`).
- Products and the running sum use the existing GEMV implementation, which
  accumulates in IEEE binary64 and stores binary32.

This is the 009D/009H contract used by the 009H native kernels and the 009I.1 /
009I.2A FP32-activation evidence.  It remains the default.

## B. Reference-compatible (new, explicit)

```text
x_bf16[k] = round_to_nearest_even_bf16(x_f32[k])
y[m]      = sum_k f32(W_bf16[m,k]) * f32(x_bf16[k])
```

- The F32 activation is rounded to BF16 **once per matrix call**, expanded back
  exactly to binary32 (`(uint32)bf16 << 16`), then passed to the existing GEMV.
- Weight decode and accumulation are unchanged.
- No per-row activation conversion occurs.

This matches pinned GGML's `ggml_mul_mat(GGML_TYPE_BF16)` on the reference CPU
path, whose `vec_dot_type` is `GGML_TYPE_BF16` and which therefore converts the
F32 activation with `ggml_cpu_fp32_to_bf16` before `ggml_vec_dot_bf16`.

The implementation is in `src/bf16.fs`:

| Word | Stack | Meaning |
|---|---|---|
| `bf16-act-vector-round` | `( src dst n -- )` | Round F32 through BF16 and expand back to F32. |
| `bf16-prepare-f32` | `( x scratch n -- x' )` | Mode A: return `x` unchanged. |
| `bf16-prepare-bf16` | `( x scratch n -- x' )` | Mode B: fill `scratch`, return it. |
| `op-bf16-prepare` | `( x scratch n -- x' )` | Deferred, user-replaceable selection point. |
| `bf16-act-preserve` | `( -- )` | Select A (default). |
| `bf16-act-reference` | `( -- )` | Select B. |
| `bf16-act-reference?` | `( -- flag )` | Query the active selector. |

`q35-gemv` calls `op-bf16-prepare` immediately before `op-matvec-bf16` for
tensors of type 30 (BF16).  Q8_0 and F16 paths are untouched.

## Rounding and special values

`f>bf16` follows the pinned GGML rule exactly:

```c
if ((bits & 0x7fffffff) > 0x7f800000)
    bf16 = (bits >> 16) | 64;                 // quiet NaN
else
    bf16 = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
```

- Signed zero: sign bit preserved (`+0`, `-0`).
- Subnormals: BF16 subnormals are produced and preserved; the generic scalar
  conversion is used on the reference CPU path.
- Infinities: preserved with sign.
- NaN: quieted by the same OR-64 rule; NaN payload is not preserved beyond the
  quiet bit.
- The expand step is the exact upper-16-bit reinterpretation.

Independent checks: 532 edge patterns (zeros, infinities, quiet/signaling NaNs,
BF16 subnormals, smallest normal, maximum-finite boundary, random bit patterns)
and the actual captured 5,120-element `attn_norm-3` vector.  Portable Forth,
pinned `ggml_fp32_to_bf16_row`, and the independent Python RNE implementation
are bit-identical in all cases; the F32 expansion is byte-identical
(`conversion-correctness-results.json`).

## Accumulation is tested, not assumed

The pinned ARM64 `ggml_vec_dot_bf16` has no NEON path.  Its scalar tail computes

```c
sumf += (ggml_float)(GGML_BF16_TO_FP32(x[i]) * GGML_BF16_TO_FP32(y[i]));
```

where the product is binary32 and `ggml_float` is binary64.  FORTHBrain's GEMV
computes the product in binary64.  These are not the same expression.  The
experiment therefore checked the actual result rather than assuming rounding
alone is sufficient:

- independent float64 dot with the BF16-rounded activation reproduces the
  pinned `Qcur_full-3` capture;
- the pinned `ggml_mul_mat` graph and the pinned `ggml_vec_dot_bf16` call both
  produce outputs bit-identical to the capture;
- FORTHBrain mode B (portable, native fused2, and native 4/8-worker pool)
  produces outputs bit-identical to both the pinned harness and the capture for
  all 8 tokens on `attn_q`, `attn_k`, and `attn_v`, and on 4,096 real
  `output.weight` rows.

The observed binary32 product-vs-binary64 product difference is below the
binary32 output quantum for these workloads; it is recorded as a tested
property, not a blanket claim for all possible values.

## State validity, allocation and overrides

- `action-of op-bf16-prepare` is part of `q35-sig`, `q35r-sig`, and
  `q35m-sig`.  Changing the contract therefore invalidates persistent state
  until `q35-kv-reset` / `q35r-reset` / `q35m-reset` (or reallocation).
- Mode A allocates no new scratch and keeps the historical 009I.2A allocation
  accounting exactly (`SCRATCH=485440` for full attention at capacity 8,
  `650240` for recurrent).
- Mode B allocates one prepared-activation vector, sized
  `max(d_model, d_ff)` for full attention / vocabulary and
  `max(d_model, d_ff, conv_dim, value_dim)` for recurrent blocks.  At the 27B
  dimensions this is 69,632 B (`SCRATCH=555072` / `719872`).  Allocation is
  lazy, once per state, and is included in scratch reporting.
- `op-matvec-bf16` remains the independently loadable/selectable weight kernel
  (portable or native).  Mode B does not replace it.  A user-defined
  `op-matvec-bf16` replacement still receives the prepared activation.
- Restoring mode A after a mode-B run requires a reset; the state signature
  enforces that boundary.  Reset/replay and restore are bit-identical to the
  original mode-A output (`state-validity-results.json`).

## Scope

No GGML or llama.cpp code is linked into FORTHBrain.  The pinned harness is an
independent validation tool only.  No new assembly kernel or autotuning
campaign was added.
