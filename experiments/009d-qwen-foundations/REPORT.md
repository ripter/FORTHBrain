# Experiment 009D — Qwen35 Numerical and Text-Processing Foundations

**Starting commit:** `06c1fa57d1a77fbe75e87a22471fbbcdb70de70e`  
**Scope:** BF16 foundations, F32 gap identification, tokenizer selection and Qwen35
tokenization, text-only Qwen chat serialization, intermediate-model selection,
regression disposition, and the next qwen35 implementation plan.

**Result: complete.** Qwen35 text processing and BF16 foundations are independently
verified. The target 27B model was not executed.

## BF16

Implemented portable Forth operations in `src/bf16.fs`:

- `bf16>f32`, `f>bf16` (round-to-nearest-even, quiet NaN);
- BF16 row decode / embedding-style access;
- BF16 × F32 dot product with FP64 accumulation;
- BF16 × F32 row-major GEMV.

Validated against pinned GGML (`reference/bf16-check.c`, linked only to pinned
`libggml-base`) and against real Qwen `output.weight` BF16 bytes:

- decode and conversion bit-exact for zero, signed zero, normal, subnormal, Inf, and
  NaN;
- real row decode bit-exact;
- real dot difference `7.45e-09`;
- real 8-row GEMV maximum difference `0.0` vs pinned and `2.79e-08` vs Python FP64.

No native BF16 kernel was added; no Apple numerical library is required.

## F32 / architecture gap

The existing F32 RMSNorm, softmax, SiLU, add, dot, RoPE, and GQA primitives were
reviewed. Qwen-specific gaps are documented rather than prematurely implemented:
per-head Q/K RMSNorm, MRoPE section behavior, sigmoid attention gating, gated
delta-net conv/recurrent state, L2 normalization, beta/alpha/softplus gating, gated
RMSNorm, and hybrid state lifecycle.

## Tokenizer

`src/tokenizer.fs` now selects the pre-tokenizer from validated GGUF metadata. The
Qwen35 implementation is in `src/tokenizer-qwen35.fs` and is loaded only for
`tokenizer.ggml.pre=qwen35`; SmolLM2 remains unchanged.

Added Unicode Mark ranges, raised the BPE hash tables for Qwen's 248k
vocabulary/merges, implemented the Qwen35 regex behavior, and made EOG
model-specific.

Pinned tokenizer comparison passed all **12/12** cases with exact IDs and decoded
bytes: English, whitespace/CRLF, contractions, Chinese, Japanese, combining marks,
emoji/ZWJ/flags, source code, JSON, blank lines, 1000-character repeats, and ChatML
special-token text.

Qwen metadata: 248,320 tokens, 247,587 merges, BOS 248044, EOS 248046, padding
248055, 27 control tokens; EOS is EOG.

## Chat serializer

`src/qwen-chat.fs` is reusable outside the CLI and supports:

- leading system/developer merging;
- user and assistant turns;
- generation prompt;
- thinking on/off;
- reasoning effort xhigh/medium/low;
- preserve-thinking on/off;
- text-only content.

Eight supported cases matched Jinja2 rendering of the exact target-GGUF template
byte-for-byte. The complete corrected template is in `qwen-chat-template.txt`; the
009C archive’s truncated extraction was preserved as historical evidence and not
modified.

Tools, tool execution, vision/image/video content, general Jinja, and reasoning
history remain explicitly unsupported.

## Existing regressions

Both documented 009C regressions were resolved without relaxing tolerances:

- `test_kv_cache.test_02`: test compared native cached attention with portable
  uncached attention; the test now selects portable for both paths.
- `test_kv_cache.test_03`: native candidate registration left four indices on the
  data stack; added `drop` to the four `backend-register` calls.
- Full `tests.test_kv_cache`: **4/4 passed**.

See `existing-regression-disposition.md`.

## Intermediate model

Proposed but not downloaded:

```text
unsloth/Qwen3.5-0.8B-GGUF
Qwen3.5-0.8B-UD-Q8_K_XL.gguf
1,186,443,520 bytes
sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
Apache-2.0
```

It is a genuine qwen35 hybrid model and is a better intermediate than a conventional
Qwen. Authorization is required before downloading. See
`reference-model-selection.md`.

## Tests

- Focused 009D tests: **7/7 passed**.
- Full `tests.test_kv_cache`: **4/4 passed**.
- Final combined regression: **70/70 passed** in 194.919 s
  (`evidence/regression-tests.log`), including SmolLM2 tokenizer/chat, 009B CLI,
  portable/native, activation, backend, autotune, cached generation, 009C
  architecture selection, and the corrected cache lifecycle suite.
- All **406** prior archive files verified unchanged at the starting commit
  (manifest `779142fe3409ade22690e957a4b8ef6e7e4ed9a076d688d74071b413f4609b41`).

## Performance

BF16 operations are correctness-first portable Forth; no timing claim is made
against native kernels. Qwen35 tokenizer initialization measured **29.3 ms** and
**17.6 MB** with 2^20 hash tables (248,320 vocabulary, 247,587 merges); the raw
log is in `evidence/tokenizer-init.log`.

## Limitations

- No Qwen inference, Gated DeltaNet execution, MTP, or vision.
- BF16 is portable only in this experiment.
- Small qwen35 model not downloaded; exact tensor inventory unverified.
- Tokenizer remains a shared core plus lazy pre-tokenizer module; full package
  registration can be a later refinement.
- The 0.8B template differs from the 27B template; template selection must remain
  per-GGUF.
- No push or publication.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
