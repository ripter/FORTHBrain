# Investigation Log — Experiment 009E

## Baseline

- `HEAD` at start: `df135bc93186831de82812893919b6a5ea54f3e5`, clean tree.
- 009D report/contracts re-read; pinned revision `fe14cad5` used throughout.

## Authorized reference Brain

- Downloaded only `unsloth/Qwen3.5-0.8B-GGUF` revision
  `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, file
  `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, into the existing ignored model directory.
- Verified 1,186,443,520 bytes and SHA256 `167183ae…662805` against the Experiment
  009D proposal; license metadata is `apache-2.0`. No other quantization, mmproj or
  unrelated model was downloaded. Weights are not committed.

## Tensor/type surprises

- The 0.8B has **no** `output.weight` (tied F16 embeddings) and mixes F16 and Q8_0
  weights, unlike the 27B (BF16 Q/K/V + Q8_0). This required a portable F16 row
  decode/GEMV (`src/f16.fs`) built on the existing exact `f16>f` decoder.
- `tokenizer.ggml.bos_token_id` is absent; EOS 248046 is the EOG (already handled by
  009D).
- The 0.8B publishes a different chat template than the 27B; template selection must
  stay per-GGUF.

## Pinned-graph findings

- Q and the attention gate are **interleaved per head** in `attn_q` (verified by
  `ggml_view_3d` strides and numerically).
- `qwen35.rope.dimension_sections` + `LLM_ARCH_QWEN35 → IMROPE` collapses to NEOX
  RoPE over 64 dimensions for text, including gapped absolute positions.
- Attention scale is `1/sqrt(256)` and GQA maps `h_kv = h / 4`.
- `build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR)` computes
  `down * (silu(gate·post) * (up·post))`.
- Q8_0 weights use Q8_0-quantized activations (`vec_dot_type`), which the existing
  `op-quant-q8_0` + `op-matvec-q8_0` reproduce; verified against an execution-matched
  GGML `mul_mat` graph to 1.2e-7.

## Implementation bugs found and fixed

- Forth `str=`-based tensor-name lookup initially composed the wrong address (the
  suffix offset was passed as the length); fixed and validated by exact tensor ids.
- `move`/`fill` argument order and a `q35-kv-cap`/word name collision caused invalid
  memory accesses during bring-up; all corrected.
- The per-head Q/K RMSNorm first passed the weight as `x`; caught by comparing
  `Qcur` against the capture (error ~5.0 instead of ~2e-6).
- `>number` needs a double on the stack; the environment parsers corrupted the stack
  (including a bogus `4096`-byte sequence length). Fixed with `0 0 2swap`.
- `catch` restores the protected word's arguments, so failure checks leaked five
  cells per rejected token; fixed with a `try-token` helper.
- `>r/r>` inside a word with locals silently corrupts the locals frame in Gforth
  1.0.2; replaced with driver variables. All three drivers now report
  `FINAL_DEPTH=0`.

## Numerical disposition

- Layers 3 and 23 (F16 Q/K/FFN) match pinned llama.cpp to 9.0e-5 and 9.5e-7.
- Layer 7 (all Q8_0) matches to 7.0e-4. Root cause: a ~1e-6 RMSNorm difference can
  flip one Q8_0 activation quantum at a block boundary; the integer dot itself
  matches GGML to 1.2e-7. Documented, not hidden by loosened tolerances.
- Gapped positions 0,1,2,5,9,20,21,40,100..114 match to 3.2e-4.
