# Numerical gate disposition — 009I.2A

The acceptance criteria are those predeclared in
`experiments/009i1-qwen27b-compatibility/numerical-acceptance-plan.md`. They were
not changed after measurement. Nothing in this experiment has been relaxed.
The historical 0.8B tolerances remain unchanged.

## Summary

| Stage | Scope | Outcome |
|---|---|---|
| A. Input embedding | actual `token_embd` rows | pass (009I.1, unchanged) |
| B. Layer 0 recurrent | actual 27B weights, eight tokens | **block/state pass; strict conv absolute and FFN relative bounds fail; all pass under the plan's authorized stage-B dynamic-range re-derivation** |
| C. Layer 3 full attention | actual predecessor `l_out-2` | **FAIL — Q/K after RoPE, attention pre-gate and block output exceed the mandatory stage-C absolute bounds** |
| D. Representative 30/31/62/63 | actual predecessor activations | diagnostic only, not accepted because execution stopped at C |
| E/F. Complete trunk / vocabulary | not executed | out of scope |
| G/H. Multi-token hybrid state | lifecycle probes | pass on selected recurrent/full-attention blocks |

**Disposition: concrete unresolved numerical blocker at stage C.** Expansion to
the representative-layer acceptance gate (D) and the complete trunk (E) is
stopped. The representative measurements are archived as diagnostics only.

## B. Layer 0 recurrent block (actual 27B weights)

Fixed stage-B bounds: block `2e-3`; state `5e-3`; conv history `1e-3`;
intermediates `2e-3`; relative `1e-3`; cosine `0.9999`.

Measured:

| Quantity | Max abs | Relative | Cosine | Strict result |
|---|---:|---:|---:|---|
| Block output | 9.3842e-4 | 4.68e-5 | 0.99999995 | pass |
| Recurrent state | 1.1592e-3 | 5.23e-5 | 0.9999999969 | pass |
| Conv history | 1.2960e-3 | 2.21e-5 | 0.9999999985 | absolute fails by 1.30× |
| `attn_norm` | 3.8147e-6 | 7.59e-8 | 1.000000000 | pass |
| `linear_attn_qkv_mixed` | 1.2960e-3 | 2.21e-5 | 1.000000000 | pass |
| `z` | 1.0390e-3 | 4.34e-5 | 0.999999999 | pass |
| `beta_sigmoid` | 6.8963e-5 | 6.91e-5 | 1.000000000 | pass |
| `alpha` | 1.0688e-3 | 6.46e-5 | 0.999999999 | pass |
| `gate` | 1.0347e-4 | 1.35e-5 | 1.000000000 | pass |
| `conv_output_silu` | 3.5286e-4 | 1.10e-5 | 1.000000000 | pass |
| `q_conv_predelta` | 1.2118e-4 | 1.22e-4 | 0.999999999 | pass |
| `k_conv_predelta` | 7.1645e-5 | 7.74e-5 | 0.999999999 | pass |
| `v_conv_predelta` | 2.8038e-4 | 8.71e-6 | 1.000000000 | pass |
| `attn_output` | 4.1843e-5 | 1.71e-5 | 1.000000000 | pass |
| `final_output` (gated) | 5.2180e-5 | 2.08e-5 | 1.000000000 | pass |
| `linear_attn_out` | 5.4359e-4 | 3.34e-5 | 0.999999996 | pass |
| `attn_residual` | 5.4359e-4 | 3.33e-5 | 0.999999996 | pass |
| `attn_post_norm` | 5.7596e-4 | 2.69e-4 | 0.999999849 | pass |
| `ffn_up` | 2.1630e-3 | 5.20e-4 | 0.999997902 | absolute fails by 1.08× |
| `ffn_gate` | 2.3150e-3 | **1.07e-3** | 0.999998041 | absolute 1.16×, relative 1.07× |
| `ffn_swiglu` | 1.2153e-3 | 3.59e-4 | 0.999999118 | pass |
| `ffn_out` | 1.3073e-3 | 2.29e-4 | 0.999998650 | pass |

The target layer-0 block RMS is `0.2886585`; the 0.8B layer-0 reference RMS is
`0.04748874`, a ratio of `6.0785` (>2×). The plan authorizes re-deriving the
stage-B **absolute** bound from the observed dynamic range. Applying the ratio
gives `1.2157e-2` for intermediate/conv absolute bounds. Under that predeclared
re-derivation, every layer-0 stage passes; the strict unscaled failures above
are preserved, not hidden.

## C. Layer 3 full-attention block (actual predecessor `l_out-2`)

Fixed stage-C bounds: Q/K after RoPE `1e-3`/`1e-3`/`0.99995`; attention output
`2e-3`/`1e-3`/`0.9999`; block output `2e-3`/`1e-3`/`0.9999`.

Measured:

| Quantity | Max abs | Relative | Cosine | Result |
|---|---:|---:|---:|---|
| `attn_norm` | 7.6294e-6 | 8.48e-8 | 1.000000000 | pass |
| `Qcur_full` (QG projection) | 2.0857e-2 | 1.37e-3 | 0.999999744 | outside every fixed gate |
| `gate_reshaped` | 1.2353e-2 | 1.27e-3 | 0.999999770 | outside every fixed gate |
| Q after RoPE | **1.1453e-2** | **1.10e-3** | 0.999999138 | **FAIL** (11.5× absolute) |
| K after RoPE | **1.2153e-2** | **1.09e-3** | 0.999999020 | **FAIL** (12.2× absolute) |
| V | 5.6262e-3 | 1.07e-3 | 0.999999084 | outside fixed gate |
| `attn_pregate` | **1.1133e-2** | 2.27e-3 | 0.999998715 | **FAIL** (5.6× absolute) |
| `attn_gated` | 4.0325e-3 | 1.97e-3 | 0.999997534 | outside fixed gate |
| `attn_output` | 5.0212e-2 | 3.51e-3 | 0.999997722 | outside fixed gate |
| `attn_residual` | 5.0213e-2 | 9.78e-4 | 0.999999721 | — |
| `attn_post_norm` | 3.8109e-3 | 9.11e-4 | 0.999999063 | — |
| `ffn_up` | 7.2537e-3 | 2.83e-3 | 0.999990801 | — |
| `ffn_gate` | 7.0680e-3 | 2.84e-3 | 0.999991732 | — |
| `ffn_swiglu` | 2.4113e-2 | 4.10e-3 | 0.999993329 | — |
| **Block output** | **4.6188e-2** | 8.95e-4 | 0.999999620 | **FAIL absolute (23.1×); relative and cosine pass** |

The mandatory Q/K-after-RoPE gate fails. The block output passes the relative
and cosine criteria but fails the fixed absolute criterion. There is no stage-C
dynamic-range re-derivation clause, and the bound is not relaxed post hoc.

## First meaningful divergence

The first meaningful divergence is the **BF16 `attn_q` projection (`Qcur_full`)
at layer 3**, before per-head RMSNorm and RoPE.

A controlled independent Python probe starts from the same captured
`attn_norm-3` row and the real BF16 `blk.3.attn_q.weight`:

| Probe | Max abs vs pinned `Qcur_full-3` |
|---|---:|
| float64 dot with F32 activation (FORTHBrain's current BF16 contract) | 1.68e-3 (first 64 rows) |
| float64 dot with activation rounded to BF16 (pinned GGML contract) | **2.38e-7** |

The FORTHBrain QG buffer agrees with the F32-activation float64 dot to
`1.31e-7`, and differs from the pinned capture by `8.11e-3` at token 0 (up to
`2.09e-2` over the sequence). Thus the observed difference is **not** merely
“quantization” in the abstract: it is caused by a specific contract difference.
Pinned GGML's BF16 matmul converts the F32 activation to BF16
(`vec_dot_type = GGML_TYPE_BF16`), while FORTHBrain's portable and native BF16
GEMV contracts keep the activation in F32 and accumulate in binary64. On
Q8_0-weight layer 0 this difference is absent, which is why layer 0 passes.

This is the concrete unresolved blocker. F03 remains a separate unresolved
finding and is not interpreted by this experiment.

## D. Representative layers (diagnostic only)

| Layer | Kind | Block max abs | Relative | Cosine | Status |
|---:|---|---:|---:|---:|---|
| 30 | recurrent | 7.5939e-3 | 3.70e-5 | 0.999999853 | abs fails 3.80× |
| 31 | full attention | 1.8066e-2 | 8.82e-5 | 0.999999184 | abs fails 9.03× |
| 62 | recurrent | 1.0258e-2 | 5.98e-5 | 0.999999983 | abs fails 5.13× |
| 63 | full attention | 3.3621e-1 | **1.085e-3** | 0.999996941 | abs fails 168×; relative 1.09× |

Recurrent state/history at layers 30 and 62 remains tightly bounded (state
`8.63e-5` / `1.07e-6`; conv history `1.42e-3` / `7.63e-6` max abs, all cosine
`≥0.999999995`). Because stage C failed, these are **not** presented as a pass
of gate D.

## What is accepted

- Actual layer-0 recurrent execution against actual 27B weights.
- Recurrent state, convolution history and all layer-0 intermediates under the
  plan's authorized stage-B dynamic-range rule.
- Persistent-state lifecycle, capacity/position checks, reset/replay and
  invalidation on selected target blocks.
- Native/portable agreement on identical buffers: recurrent block outputs,
  states and histories are bit-identical; full-attention Q/K/V projections are
  bit-identical, cached attention is numerically bounded but not bit-identical.
- Target allocation/accounting at the actual dimensions.

## What is not accepted

- Layer-3 full-attention stage-C Q/K/attention/block absolute bounds.
- Representative-layer acceptance gate D.
- Complete 64-layer text-trunk execution, vocabulary parity after the trunk,
  incremental model replay, or generation. None was performed.
- Any claim of 27B support, public registration, MTP, vision, GPU or training.
