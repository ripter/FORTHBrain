# Experiment 009E — Qwen35 Full-Attention Transformer Blocks

**Starting commit:** `df135bc93186831de82812893919b6a5ea54f3e5`

**Scope:** independently validated execution of the qwen35 conventional
full-attention block, its persistent FP32 KV state, text-only rotary positions, the
intermediate activation boundary, focused performance measurement, and preparation
for the gated delta-net blocks.

**Result: complete.** A full-attention block of the authorized Qwen3.5-0.8B
reference Brain executes in portable Forth and matches pinned llama.cpp. The 27B
target was not executed. Gated delta-net layers are not implemented.

## Authorized reference Brain

The explicitly authorized file was downloaded from
`unsloth/Qwen3.5-0.8B-GGUF` at revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`
and verified before use:

```text
file    Qwen3.5-0.8B-UD-Q8_K_XL.gguf
bytes   1,186,443,520          (matches the 009D proposal)
sha256  167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
license apache-2.0             (general.license in the GGUF)
```

No other quantization, vision projector or unrelated model was downloaded. The
weights live in the existing ignored model directory and are not committed.

The read-only inventory (`reference-model-inventory.json`) records every metadata
key, the hybrid layer schedule (full-attention layers 3,7,…,23; 18 linear-attention
layers), all 320 tensors with names, shapes, types and sizes, the tokenizer and the
chat template. It confirms that the 0.8B mixes F16 and Q8_0 weights and has no
`output.weight` — unlike the 27B, which uses BF16 Q/K/V plus Q8_0 and a BF16 output
matrix. The comparison is in `target-model-comparison.md`.

## Block contract and implementation

`src/qwen35-block.fs` implements the block traced from the pinned graph:

- metadata-driven validation (dimensions, hybrid schedule, rope sections, required
  tensors and weight types) with fail-closed behaviour;
- RMSNorm, Q+gate projection with the **per-head interleaved** layout, per-head Q and
  K RMSNorm, V projection, text-only NEOpE, causal GQA (8 queries / 2 KV heads,
  scale 1/16), sigmoid attention gating, output projection, residual,
  post-attention RMSNorm, dense SwiGLU FFN and second residual;
- weight-type dispatch: Q8_0 (activation quantized, integer block dot), F16, BF16 and
  F32, all through portable Forth kernels;
- replaceable boundaries: `op-matvec-f16`, `op-matvec-bf16`, `op-matvec-f32` and the
  existing `op-rmsnorm`, `op-silu-mul`, `op-attn-cached`, plus in-place activation
  hooks `q35-attn-gate-hook` and `q35-ffn-act-hook`.

`src/f16.fs` adds portable FP16 row decode, dot and GEMV using the existing exact
`f16>f` decoder; nothing is duplicated. `src/attn-cached.fs` is the Experiment 007C
cached GQA kernel extracted unchanged so qwen35 does not load the SmolLM2 model
machinery.

## Verified correctness

References: pinned llama.cpp `fe14cad5` `cb_eval` capture (CPU, one thread, no flash
attention, FP32 KV), an execution-matched GGML Q8_0×F32 `mul_mat` graph, and
pure-Python GGUF inspection. Tolerances were fixed before evaluation
(`reference-methodology.md`).

| Case | max abs diff | relative to reference max |
|---|---|---|
| layer 3, seq 23 | 9.0e-5 | 1.0e-4 |
| layer 7, seq 23 (all Q8_0) | 7.0e-4 | 3.4e-4 |
| layer 23, seq 23 (F16 Q/K/FFN) | 9.5e-7 | 1.6e-7 |
| layer 3, seq 1 / 5 | 4.5e-8 / 1.2e-7 | < 2e-7 |
| layer 3, positions 100..122 | 9.0e-5 | 1.0e-4 |
| layer 3, gapped positions | 3.2e-4 | 3.4e-4 |

Intermediates (`attn_norm`, `Qcur_full`, `Qcur`, `Kcur` post-RoPE, `Vcur`,
`gate_reshaped`, `attn_pregate`, `attn_gated`, `attn_output`, `attn_residual`,
`attn_post_norm`, `ffn_up`, `ffn_gate`, `ffn_swiglu`) all satisfy the pre-declared
bounds; see `intermediate-correctness-results.json`.

The f16-only layer acts as a control: sub-micro-unit agreement shows the layouts,
RoPE, GQA mapping and residuals are exact. The larger Q8_0 differences are explained
by activation-quantization boundary sensitivity: a ~1e-6 RMSNorm difference can flip
one 8-bit quantum, and the integer dot itself was verified against GGML to 1.2e-7.

## Persistent KV state

`kv-state-contract.md`; 17/17 checks in `tests/qwen35-kv-009e.fs`
(`persistent-state-results.json`):

- one-shot prefill and token-by-token replay are **bit-identical**, twice;
- reset/replay reproduces the same output;
- capacity 5 accepts 5 and rejects the 6th, rolling back the length and invalidating
  the cache;
- duplicate positions are rejected; gapped increasing positions are accepted;
- changing a numerical operation or the activation hook invalidates the cache; a
  reset is required;
- stack hygiene: `FINAL_DEPTH=0`.

## Interactive programmability

`tests/qwen35-intervention-009e.fs` (9/9 checks, `intervention-results.json`):

- observation-only and identity interventions leave the block output bit-identical;
- scaling the FFN activation changes the output (max diff 0.563);
- restoring the default hook reproduces the original output bit-identically;
- installing a hook invalidates persistent state until reset.

This is a numerical programmability demonstration only; no claim is made about
behaviour-associated activations, and no new activation registry was introduced.

## Modular loading

- Loading `src/architectures.fs` (the generic engine) defines neither `model-alloc`
  nor any qwen35 execution word.
- The qwen35 package is a separate source tree `architectures/qwen35/arch.fs`.
- It is deliberately **not** in `architectures/catalog.txt`: `arch-select` still
  rejects qwen35, preserving the Experiment 009C rejection contract, because complete
  generation requires the recurrent layers. The package binds the `arch-*` contract
  when loaded explicitly and rejects prefill/step with a clear message.
- Portable block execution requires no Apple numerical library; native backends
  remain optional.

## Performance (reference 0.8B, one block, seq 23, single thread)

Per token, from `performance-results.json`:

| Layer weights | Projections | FFN | Attention | RMSNorm | RoPE | KV |
|---|---|---|---|---|---|---|
| F16 (layer 3) | 90.9 ms | 194.9 ms | 0.25 ms | 0.015 ms | 0.010 ms | 0.002 ms |
| Q8_0 (layer 7) | 20.5 ms | 30.9 ms | 0.23 ms | 0.014 ms | 0.009 ms | 0.002 ms |

All cost is in the portable scalar GEMV (≈2.8 ns per MAC, Q8_0 ≈ 2.8 ns/MAC and F16
≈ 10 ns/MAC because F16 is decoded elementwise). A 27B full-attention block is
~372 M MAC, so ~1 s/block/token at the measured Q8_0 rate — an order-of-magnitude
indication that native GEMV kernels are the dominant scaling bottleneck. Attention,
RoPE, normalization and cache bookkeeping are negligible and unlikely to need native
work first.

## Tests

- `python3 -m unittest -v tests.test_qwen_full_attention_009e`: **12/12 passed**.
- Existing SmolLM2, 009B, 009C, 009D, KV cache, activation, backend and numerical
  suites are run in the final combined regression (log in `evidence/`).

## Limitations

- No gated delta-net recurrent execution, no complete qwen35 generation, no MTP, no
  vision, no tools, no server, no training.
- The 27B target was not executed; its tensor types (BF16) are validated only through
  the 009D BF16 contract and metadata comparison.
- BF16 full-attention execution is not exercised against a real BF16 block here.
- Q8_0 activation quantization makes ~1e-4 relative agreement the realistic bound for
  Q8_0-heavy layers; this is inherent to the reference's own quantization.
- The architecture package is intentionally unregistered until 009F.
- No push or publication.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
