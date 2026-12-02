# Experiment 009F — Qwen35 Gated DeltaNet Recurrent Blocks

**Starting commit:** `40ce2ef5fa5e045e4556079c39b02f3cf09e66db`

**Scope:** implement and independently validate the qwen35 Gated DeltaNet linear-
attention block: projections, causal convolution and history, L2 normalization,
decay/update gates, the delta-rule recurrent state update, gated output
normalization, output projection, residual/FFN, persistent convolution and recurrent
state, and an observation/intervention boundary. Complete hybrid generation is out of
scope (planned in `hybrid-execution-plan.md`).

**Result: complete.** All 18 linear blocks of the authorized Qwen3.5-0.8B reference
Brain execute in portable Forth and match pinned llama.cpp. The 27B was inspected
read-only; no additional model was downloaded.

## Reference models

```text
executed:  Qwen3.5-0.8B-UD-Q8_K_XL.gguf   1,186,443,520 B
           sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
inspected: Qwen3.8-27B-UD-Q8_K_XL.gguf   31,457,991,680 B
           sha256 af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377
```

Weights remain in the ignored external model directory and are not committed.

## Contract

`recurrent-block-contract.md`, `convolution-contract.md`,
`recurrent-state-contract.md`. Dimensions, head counts, kernel size and head
expansion (`h mod n_k`) are derived from metadata and validated; nothing is
hardcoded to the 0.8B.

Implementation `src/qwen35-recurrent.fs` reuses the shared qwen35 numerical
infrastructure: `q35-gemv` (Q8_0/F16/BF16/F32 dispatch), `rms-norm-f32`,
`silu-mul-f32`, `vec-add-f32`, and the existing deferred boundaries. The only new
deferred boundary is the in-place `q35r-conv-hook`; the shared `q35-ffn-act-hook`
is reused for the FFN.

## Verified correctness

Per-token pinned capture (`LLAMA_CAP_STEP=1`), 23 tokens, layers 0, 1, 2, 4, 17, 22:

| Layer | block output abs | relative | recurrent state abs | conv history abs |
|---|---|---|---|---|
| 0 | 1.6e-4 | 2.6e-4 | 6.0e-7 | 2.9e-6 |
| 1 | 1.2e-7 | 1.3e-7 | 3.6e-7 | 4.8e-6 |
| 2 | 1.8e-7 | 1.3e-7 | 4.8e-7 | 3.8e-6 |
| 4 | 1.8e-7 | 1.9e-7 | 4.8e-6 | 1.5e-5 |
| 17 | 6.0e-6 | 2.2e-6 | 8.3e-7 | 5.7e-6 |
| 22 | 9.0e-6 | 1.6e-6 | 7.2e-7 | 5.7e-6 |

Layer 0 is the largest because its qkv projection and FFN use Q8_0 activation
quantization; its elementwise stages (RMSNorm, beta, alpha, gate) match to ~1e-7 and
its recurrent state to 6e-7. All 18 intermediates are within the pre-declared bounds
(`intermediate-correctness-results.json`).

The pinned llama.cpp batch and per-token paths are **bit-identical** for this model,
so the sequential Forth implementation is compared against both
(`block-correctness-results.json`).

Independent Python reference (`tests/qwen35_recurrent_ref.py`):
execution-matched emulation reaches ≤2e-3 absolute on the block output; the
mathematical (dequantized, no activation quantization) variant is retained as a
distinct higher-precision reference. Tolerances were fixed before measuring the Forth
implementation and were not relaxed.

## State lifecycle

27 checks (`persistent-state-results.json`): zero initial state/history, empty
allocation, one-shot prefill, bit-identical token-by-token replay (twice), capacity
rejection with length rollback, precondition rejection that keeps the state valid,
inner-failure rollback and invalidation, duplicate-position rejection, gapped-position
acceptance, operation/hook invalidation and reset restoration, and intentional direct
state modification. `FINAL_DEPTH=0`.

Memory: 20,201,472 B for the 0.8B (18 layers); 156,893,184 B estimated for the 27B
(48 layers) — `state-memory-analysis.md`.

## Observation and intervention

`tests/qwen35-recurrent-intervention-009f.fs`, 12/12 checks: the convolution
activation boundary is observed without changing output or state; an identity
intervention preserves both; scaling the convolution activation changes both
(max output diff 0.119); restoration reproduces the baseline; installing a hook
invalidates the state until reset. Intentional direct state modification is
demonstrated separately and distinguished from execution-policy changes. This is a
numerical programmability demonstration, not a claim about behaviour.

## Performance (0.8B, seq 23, one block, single thread)

Per token, layer 0: projections 45.9 ms, FFN 26.4 ms, delta update 4.6 ms,
output projection + gated norm 30.6 ms, convolution 0.50 ms, normalization 0.013 ms,
gates 0.003 ms, state commit 0.004 ms (≈108 ms/token). Layer 4 and 22 are within
5%. Portable scalar GEMV dominates; the recurrence itself is ~5%.

At the measured Q8_0 rate (~2.8 ns/MAC) a 27B linear block (≈383 M MAC) is ≈1.1 s
per token — the same order as a 27B full-attention block, so native GEMV, not the
delta rule, is the scaling bottleneck.

## Tests

- `python3 -m unittest -v tests.test_qwen_recurrent_009f`: **11/11 passed**.
- Final combined regression includes 009E, 009D, 009C, 009B, 009A1, backends,
  autotune, release blockers, KV cache and numerical suites.

## Limitations

- No complete hybrid forward pass, tokenizer/template selection by GGUF identity,
  untied BF16 vocabulary projection, MTP, vision or tools.
- Only the 0.8B configuration was executed; the 27B's 3:1 key-head expansion and
  larger dimensions are validated structurally, not numerically.
- qwen35 remains unregistered in `architectures/catalog.txt`; `arch-prefill` still
  rejects complete generation.
- No push or publication.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
