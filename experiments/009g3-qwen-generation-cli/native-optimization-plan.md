# Native Integration and Optimization Plan for Experiment 009H

Experiment 009G.3 deliberately added no kernels and no native backend. The
portable Qwen3.5-0.8B path is correct and usable, but slow. This plan ranks the
highest-value work for 009H; every candidate must keep the existing portable
implementation as the correctness reference.

## Measured baseline (this experiment, portable Forth, gforth-fast)

Formal 13-token chat prompt, four greedy tokens, cap 64:

```text
model open (mmap + validate + alloc + tokenizer)   52 ms
chat prompt reconstruction + tokenization          27 us
prefill, 13 tokens                                 38.52 s   (2.96 s/token)
time to first token                                38.52 s
decode steps 1..3                                   5.93 / 5.95 / 6.01 s
decode forward total (3 steps)                     17.89 s
end-to-end response (prefill + 4 tokens)           56.42 s
sampling + streaming UTF-8                          ~4.6 ms / ~14 us
maximum RSS                                        1.24 GB (includes 1.18 GB mmap weights)
```

Another run of the same script measured 32.1 s prefill and 4.88 s per decode
token, i.e. host load/cache state gives roughly ±20% variance. 009G.2 measured
2.73 s for the trunk, 3.31 s for the tied F16 vocabulary projection, and 5.89 s
for a complete token; the same portable kernels are used here.

The user-facing `gforth cli.fs` (not `gforth-fast`) took 621 s for the archived
two-turn transcript. Engine selection is therefore a measurable factor even
before native code.

## Priority 1 — F16 tied vocabulary projection

`q35m-logits` projects 1024 hidden values against the 248320×1024 tied F16
embedding (`gemv-f16-f32`). This is roughly half of complete-token latency.
009H should provide an execution-matched NEON F16 dot/GEMV for this exact layout
(row-contiguous K = 1024) and compare it with the portable kernel on identical
buffers, including the top-1/top-5 outcome. This is the single largest win.

Constraints:

- keep the tied/untied selection and projection convention unchanged;
- preserve F16 decode/rounding semantics used by the portable path;
- report per-call agreement and complete-model 5-position logits, not only speed;
- do not change the sampler or add approximate vocabulary pruning.

## Priority 2 — Q8_0 weight GEMV for trunk and FFN projections

Most block projections use Q8_0 weights with GGML-compatible activation
quantization (`op-quant-q8_0` + `op-matvec-q8_0`). The current Qwen package uses
`gemv-q8_0-q8_0-scalar`. An existing Forth-authored NEON Q8_0 kernel family exists
in the repository for other experiments; 009H should bind an execution-matched
Q8_0 × Q8_0 kernel for the Qwen shapes and verify:

- identical `op-quant-q8_0` output,
- integer block-dot agreement on pinned activations,
- complete-model layer/logit agreement after a 5-token run,
- no change to the configuration or hook validity signature semantics.

This covers the projections used by all 24 layers and 3584-wide FFNs.

## Priority 3 — Cached GQA attention

Full-attention layers 3/7/11/15/19/23 use the portable
`causal-gqa-attn-cached-f32` kernel (8 query heads, 2 KV heads, head_dim 256,
RoPE width 64, f32 KV). 009H should bind an existing NEON cached-attention kernel
with generic head_dim/GQA support if it meets the 009E tolerance, and otherwise
add a clearly scoped Forth-authored NEON variant. Attention is a smaller share
than the projections but is on the critical path for every full layer.

## Priority 4 — Elementwise and normalization primitives

RMSNorm, per-head Q/K RMSNorm, SiLU-gated multiply, sigmoid gating, softmax, and
residual adds are small per call but frequent. Vectorized Forth/NEON versions can
reduce interpreter overhead and should be validated op-by-op against the portable
words. Do not fuse operations across the block boundary in a way that changes the
established intermediate semantics.

## Priority 5 — Batched prefill and response reconstruction

Prefill is sequential token-by-token. The CLI currently reconstructs the entire
conversation for every turn (correctness-first behavior), so multi-turn latency is
dominated by re-prefill. Two options for 009H:

1. a batched prefill path (GEMM over prompt tokens) with the same hybrid-state
   commit semantics, validated against sequential prefill bit-for-bit or within the
   existing tolerance; or
2. a conservative prefix cache that reuses committed hybrid state for an unchanged
   conversation prefix, with explicit invalidation on system/thinking/history
   changes.

Option 2 is the larger user-visible win but requires careful state-copy and
invalidation design. It must not be added as an ad-hoc CLI optimization; it belongs
in the engine/architecture contract.

## Priority 6 — Engine and host-level factors

- The CLI should document `gforth-fast cli.fs` as the recommended interactive
  engine for Qwen; `gforth` is roughly an order of magnitude slower on this
  workload. This is not a numerical change.
- Model open is already fast (~50 ms). The 1.24 GB RSS is dominated by the mapped
  1.18 GB Q8_K_XL file; do not attempt to avoid mapping or to load a smaller
  surrogate model.
- Keep single-threaded measurements for comparability. Any threading experiment
  must use identical buffers, cache conditions, and numerical modes and must be
  reported separately from portable results.

## Validation requirements for 009H

1. Per-operation pinned comparisons for every new kernel.
2. Five-position complete-model teacher-forced comparison against pinned
   llama.cpp, meeting the unchanged 009G.2 bounds.
3. The 19-position long-context study, reporting absolute/cosine breaches and the
   sensitivity analysis rather than hiding them.
4. Bounded greedy sequence agreement on the chat prompt.
5. SmolLM2 generation/CLI regressions and all historical archive checks.
6. Clear separation of portable and native results; no tolerance relaxation and no
   claim of general Qwen35 compatibility.

## Out of scope for 009H

Qwen3.8-27B execution, MTP/speculative decoding, vision, tool calling, an API
server, Brainware, training, additional hardware ports, and a general tensor
library remain out of scope.
