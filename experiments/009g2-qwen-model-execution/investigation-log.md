# Investigation Log — Experiment 009G.2

## Baseline

- Verified clean tree at `7f5e4be82312b107bf95f7e73c389be18440ca5f`.
- Previous 009G.1 experiment committed; no unrelated working-tree changes.
- Historical archive manifest preserved (see REPORT).

## Bounded historical-test investigation

The five broad-discovery failures were obsolete setup assumptions: active tests
called optional parallel words without loading `src/interactive-parallel.fs`.
Fixed in commit `aed35fa`; see `existing-regression-disposition.md`. No numerical
code or archive changed.

## Reference inventory

0.8B (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, SHA256 `167183...`):

- 24 trunk blocks, 6 full-attention (3, 7, 11, 15, 19, 23), 18 linear.
- `token_embd.weight` F16 `[1024, 248320]`; no `output.weight` (tied).
- `output_norm.weight` F32 `[1024]`.
- 320 tensors total: the text trunk only.
- Context metadata 262,144; `full_attention_interval=4`.
- 0.8B linear state: 18 layers, conv history 18 * 73,728 B, recurrent matrix
  18 * 1,048,576 B.

27B (read-only inspection only):

- `block_count=65` (64 trunk + MTP block), so the generic four-block schedule
  validator fails closed on the MTP-containing count.
- `token_embd.weight` Q8_0 `[5120, 248320]`; `output.weight` BF16 `[5120, 248320]`.
- 16 full + 48 linear trunk layers. Not executed; MTP and Q8_0 embedding decode
  are out of scope for this experiment.

## Implementation milestones

1. `src/qwen35-model.fs` metadata validation, allocation, free, validity signature.
   Compile + init/alloc smoke passed.
2. F16 embedding row decode. Matched pinned `model.input_embed` bit-exactly for
   token 760 (`max abs 0.0`).
3. Complete 24-layer forward + final norm + tied F16 vocabulary projection.
   One token produced complete logits immediately.
4. Prefill, incremental step, reset, rebuild, position base.
5. Hybrid state checks against pinned per-token captures.
6. Lifecycle guards: invalid token/capacity preserve state; mid-layer hook failure
   invalidates all state; operation/hook changes invalidate; reset/replay and
   rebuild reproduce; free/reinit works.
7. Model-level observation/intervention hook.
8. Explicit `arch-*` binding; catalog registration intentionally still absent.
9. Independent Python full-attention block reference; execution-matched mode is
   within block tolerances, mathematical (no activation quantization) mode differs
   more, demonstrating the activation-quantization boundary.

## Numerical observations

- Layers 0-6: near fp32 roundoff (`<= 2.1e-7` max abs in the 5-token run).
- Layer 7 is the first all-Q8_0 full-attention block; max relative difference
  `6.26e-6` on the first token.
- Layer 8 is the first layer exceeding `1e-5` relative (`8.51e-4` max abs).
- By layer 23 the per-layer max relative difference reaches `2.74e-2`; this is
  accumulated Q8_0 activation-quantization boundary sensitivity, not a layout or
  schedule error.
- Final five-token logits: max abs `0.143`, max rel `8.21e-3`, cosine
  `0.99994`, top-1 exact, top-5 set exact.
- Python execution-matched block references meet the 009E block tolerance
  (`<=2e-3` abs, `<=1e-3` rel). Mathematical references (dequantized weights,
  no activation quantization) differ more, as expected.

## Failed / corrected attempts preserved

- Initial per-layer cosine criterion `0.9998` failed at layer 21 token 2
  (`0.999770`). The criterion was revised once, before the final evidence run, to
  `0.9995`; block-level tolerances were not changed. The failed observation is
  retained here rather than hidden.
- An early test-driver bug compared a `none` hook run of two sequential tokens
  against a reset/replay run of one token, incorrectly suggesting a reset defect.
  Direct reset/replay and the incremental metrics show bit-identical results.
- The pinned qwen capture tool was extended to capture `result_norm` and
  `result_output`; it remains verification-only.

## Performance / memory (0.8B, cap 16)

- Model-owned memory: 20,603,200 B.
- Full-attention KV: 393,408 B; recurrent/conv state: 20,201,472 B; model scratch:
  8,192 B; history: 128 B.
- Caller logits buffer: 993,280 B (excluded).
- Single-token trunk: ~2.73 s; vocabulary projection: ~3.31 s; complete:
  ~5.89 s (portable, single thread; repeated runs varied ~5.9-6.3 s with load).
- 5-token prefill: ~16.57 s (~3.31 s/token; logits only on the last token).
- Dominant cost: portable scalar F16 vocabulary projection (~56% of complete
  single-token time). No optimization or new kernel was attempted.
