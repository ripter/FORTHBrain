# Investigation Log — Experiment 009D

## Baseline

- Verified clean tree at `06c1fa57d1a77fbe75e87a22471fbbcdb70de70e`.
- Preserved the 009C architecture boundary and all prior archives (406 files,
  manifest `779142fe3409ade22690e957a4b8ef6e7e4ed9a076d688d74071b413f4609b41`).

## Regression uncertainty (bounded)

Before changing 009D code:

- `tests.test_kv_cache.test_02` failed `seq8_real` cached-vs-uncached by
  `0.606328964...`. The cached path was native NEON cached attention, while the
  uncached path used portable `op-attn`; the test setup compared two different
  implementations. Fixed by selecting `attn-use-portable` for both paths. The exact
  0.0 criterion remains.
- `tests.test_kv_cache.test_03` failed `depth 0=` with `DEPTH=4`. Root cause:
  top-level `backend-register` calls in `src/kv-cache-native.fs` left candidate
  indices `0,1,2,3` on the data stack. Added `drop` to the four registrations. The
  stack-depth check remains.
- Full `tests.test_kv_cache` now passes 4/4 with no tolerance changes.

## Qwen requirements

- Re-read the 009C model inventory/roadmap/template/boundaries.
- Actual target uses Q8_0/BF16/F32 tensors and qwen35 hybrid attention.
- Full-attention tensor patterns and linear-attention tensor patterns were confirmed
  from the target tensor directory.
- The 009C archived template extraction was truncated by a Forth `type` failure.
  Restored the historical 009C file and extracted the complete template
  independently with the pure-Python GGUF parser into
  `experiments/009d-qwen-foundations/qwen-chat-template.txt`.

## BF16

- Implemented portable BF16 decode, RN-even encode, row decode, BF16×F32 dot, and
  BF16×F32 GEMV in `src/bf16.fs`.
- Compiled `reference/bf16-check.c` against pinned `libggml-base` as an independent
  reference. The helper is validation-only and is not linked into FORTHBrain.
- Verified conversion, row decode, dot, and GEMV on the real `output.weight` BF16
  tensor.
- Observed conversion/rounding bit-exactness vs pinned GGML; real row exactness;
  GEMV max abs 0 vs pinned and 2.79e-08 vs Python FP64 accumulation.

## Tokenizer

- Added a separate Qwen35 pre-tokenizer module loaded on demand.
- Added Unicode Mark ranges to `src/unicode-cats.fs`.
- Found the old BPE hash table (`2^17`) saturated for Qwen's 248k vocabulary/merges;
  this caused an apparent infinite loop. Raised to `2^20`.
- Implemented Qwen's regex whitespace behavior, including `\s+(?!\S)` leaving one
  trailing space for a following word prefix.
- Fixed local/scope and stack bugs in the Qwen pre-tokenizer and EOG policy.
- Exact IDs and decoded bytes matched the pinned tokenizer across text, Unicode,
  combining marks, emoji, code, JSON, long repeats, and special tokens.

## Chat

- Implemented `src/qwen-chat.fs` with text-only system/user/assistant turns,
  generation prompt, thinking mode, reasoning effort, and preserve-thinking.
- Found that the actual GGUF template uses plain ` thinking`, not a zero-width
  character; corrected the serializer.
- Corrected trimming semantics (both leading and trailing) and system merging.
- All eight supported cases match Jinja2 rendering of the exact 27B template
  byte-for-byte.

## Small model

- Qwen3.5-0.8B is a genuine qwen35 hybrid model and is a better intermediate than a
  conventional Qwen.
- Proposed `unsloth/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
  (1,186,443,520 bytes, SHA256 `167183...`, Apache-2.0) as closest to the target
  quantization family.
- No download was performed; authorization is required. Its exact tensor inventory
  must be verified after download.
