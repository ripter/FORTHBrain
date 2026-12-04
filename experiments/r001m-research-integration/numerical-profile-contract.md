# R001.M — Numerical profile contract

This document defines the numerical behaviour that R001.M integrates. It does
not widen any historical acceptance criterion.

## 1. Default profile (unchanged)

The ordinary engine default remains the precision-preserving portable contract.
No R001.M change alters its arithmetic outputs.

| Boundary | Default implementation | Contract |
|---|---|---|
| `op-rmsnorm` | `rms-norm-f32` | `( x w y n -- ) ( F: eps -- )`; binary64 accumulation, one FP32 store per output |
| `op-silu-mul` | `silu-mul-f32` | `( gate up dst n -- )`; binary64 exponential, FP32 store |
| `op-sigmoid-mul` | `sigmoid-mul-f32` | `( x gate dst n -- )`; binary64 exponential, FP32 store |
| `op-matvec-q8_0` | `gemv-q8_0-q8_0-scalar` | scalar Q8_0 GEMV; native `fused2` may replace it without changing tested outputs |
| `op-matvec-f16` | `gemv-f16-f32` | portable FP16-weight GEMV |
| `op-matvec-bf16` | `gemv-bf16-f32` | portable BF16-weight GEMV with the selected activation policy |
| `op-ssm-delta` | `ssm-delta-f32` | `( state q k v decay beta out n-v n-k s-k -- )`; binary64 accumulation |
| `op-ssm-conv` | `ssm-conv-f32` | `( x hist out newhist w conv-dim kernel -- )`; binary64 accumulator, FP32 SiLU result |
| `op-ssm-l2` | `ssm-l2-f32` | `( x n -- ) ( F: eps -- )`; in-place |
| `op-ssm-sigmoid` | `ssm-sigmoid-f32` | `( vec n -- )`; in-place |
| `op-ssm-gate` | `ssm-gate-f32` | `( alpha dtb a g n -- )` |
| `op-quant-q8_0` | `quantize-f32>q8_0-scalar` | standard Q8_0 activation encoding |
| `op-f16-row>f32` / `op-bf16-row>f32` | portable row decoders | no numerical-mode change |
| `op-attn-cached` | `causal-gqa-attn-cached-f32` | existing cached causal attention contract |

`bf16-act-preserve` remains the default BF16 activation policy. Native backends
may provide faster implementations of the same contract; R001.M does not
change backend selection or architecture dispatch.

## 2. Opt-in reference-compatible profile

`q35m-use-reference-compatible` is explicitly opt-in. It first calls
`q35m-use-portable`, selects `bf16-act-reference`, and then binds:

- `op-rmsnorm` → `rms-norm-f32-ggml-exact`
- `op-matvec-q8_0` → `gemv-q8_0-q8_0-ggml`
- `op-dot-f16` / `op-matvec-f16` → `dot-f16-f32-ggml` / `gemv-f16-f32-ggml`
- `op-ssm-delta` → `ssm-delta-f32-ggml`
- `op-ssm-conv` → `ssm-conv-f32-ggml`
- `op-ssm-l2` → `ssm-l2-f32-ggml`
- `op-ssm-sigmoid` / `op-ssm-gate` → `ssm-sigmoid-f32-ggml` / `ssm-gate-f32-ggml`
- `op-silu-mul` → `silu-mul-f32-ggml`
- `op-sigmoid-mul` → `sigmoid-mul-f32-ggml`

The profile targets tested finite Qwen workloads against the pinned CPU ARM64
GGML execution shape. It is an approximation to that target, not an
unconditional exact-match or backend-independent output guarantee. In
particular:

- The portable binary64 multiply/add sequence is not an FP32 fused multiply-add.
- The NEON polynomial SiLU does not implement GGML's scalar tail.
- The profile does not promise agreement for other GGML builds, other platforms,
  other input ranges, arbitrary lengths or arbitrary sequence positions.

Selector order matters. `q35m-use-reference-compatible` updates global deferred
bindings. Live state must be reset or rebuilt before further execution. A later
native backend activation may overwrite some numerical bindings; callers that
need the portable reference profile must select it after backend activation and
must revalidate state.

## 3. Buffer and aliasing contract

`op-silu-mul ( gate up dst n -- )` is replaceable. The established replacement
contract does **not** require a replacement to accept aliased buffers. R001.M
therefore makes every engine call site pass three disjoint buffers:

- full-attention and recurrent FFN sites use separate gate, up and destination
  buffers;
- the recurrent gated-normalisation site stages the RMS-normalised value in the
  existing `q35r-b-swiglu` scratch, then calls
  `op-silu-mul(z, swiglu, gated, value-dim)`.

`q35r-b-swiglu` is dead until the FFN overwrites it later in the block, so its
use as staging has a documented lifetime and does not change final
intermediate-trace semantics. Its allocation and scratch accounting use
`max(d_ff, value_dim) * 4` bytes. Both tested Qwen profiles have
`d_ff > value_dim`, so their historical scratch footprint and 27B allocation
accounting are unchanged.

The built-in `silu-mul-f32` and `silu-mul-f32-ggml` happen to be elementwise-safe
for `up == dst`. That is an implementation property, not a requirement on
replacements. Tests use a replacement that rejects any aliasing and must still
execute real model steps in both default and reference-compatible modes.

`op-rmsnorm`, `op-sigmoid-mul`, the SSM operations and the matvec boundaries keep
their existing signatures and in-place/out-of-place behaviour. No R001.M change
adds a new alias requirement at any of those boundaries.

## 4. State validity and operation selection

The existing validity signatures remain authoritative:

- `q35m-sig` (22 cells) covers the model-level numerical and hook bindings.
- `q35r-sig` (15 cells) covers the recurrent boundaries and hooks.
- `q35-sig` (10 cells) covers the full-attention block boundaries.

Changing any signature member invalidates live state until reset or rebuild.
R001.M does not weaken or bypass this rule. The ordinary `q35m-use-portable` /
`q35m-use-reference-compatible` selectors and all individual `q35m-use-*-ggml` /
`q35m-use-*-portable` selectors retain their existing invalidation behaviour.

The ordinary public Qwen3.8-27B guard is unchanged. A separate research path may
validate the exact target and invoke the internal engine; that does not change
what the public entry point accepts.

## 5. Evidence boundary

- The 27B complete-model byte-identity evidence is for token 760 at position 0.
- Multi-token compatibility evidence is bounded to the tested token sequences and
  metrics; it is not byte identity.
- The F03 pure-Forth result is 16/19 positions under unchanged criteria at the
  final R001 HEAD. The 19/19 host-libm diagnostic is not implemented in `src/`.
- Accuracy comparisons apply only to the tested operations, fixtures and oracle
  contracts.
