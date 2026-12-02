# Complete Qwen35 Text-Trunk Execution Contract (Experiment 009G.2)

Implementation: `src/qwen35-model.fs`, composing `src/qwen35-block.fs` (009E) and
`src/qwen35-recurrent.fs` (009F). No CLI, tokenizer, chat, or hardware backend is
required by this module.

## Input embedding

`token_embd.weight` is read directly from the mapped GGUF.

- 0.8B: F16, GGUF dims `[1024, 248320]` = `[d_model, vocab]`.
- 27B: Q8_0 `[5120, 248320]` (inspected read-only; rejected by this
  experiment because the model-level embedding decoder accepts F32/F16/BF16).
- Row `t` starts at `tensor_data + t * d_model * element_bytes`.
- Portable decode: `f32` copy, `f16-row>f32`, or `bf16-row>f32`.
- Other embedding types are rejected before allocation.

## Text trunk

- 0.8B: `block_count = 24`, all trunk. Full layers 3, 7, 11, 15, 19, 23;
  18 gated delta-net linear layers.
- 27B (inspected read-only, not executed): `block_count = 65` (64 trunk + one
  MTP block), 16 full + 48 linear trunk layers. The current generic block
  validator rejects the non-multiple-of-four count, so 27B initialization fails
  closed rather than guessing an MTP schedule.
- Block `il` is full-attention iff `(il+1) % full_attention_interval == 0`.
- Full-attention body: `src/qwen35-block.fs`, unchanged.
- Linear body: `src/qwen35-recurrent.fs`, unchanged.
- No block numerical algorithm was rewritten.

## Per-layer state ownership

The model owns one hybrid state object:

```text
full-attention region : per full layer  K/V [cap, n_kv*head_dim] F32
                        shared absolute position array [cap]
recurrent region      : per linear layer conv history [conv_dim, kernel-1] F32
                        per linear layer recurrent matrix [n_v, s_k, s_k] F32
model region          : committed token ids [cap], length, position base
```

`cap` is the caller's maximum sequence length. Recurrent state size is independent
of `cap`; KV size scales with `cap`. `q35r` state is allocated once for all linear
layers.

## Final normalization and vocabulary projection

- `h = RMSNorm(last_hidden, output_norm.weight, layer_norm_rms_epsilon)`.
- If `output.weight` exists (27B: BF16 `[5120, 248320]`), use it untied.
- Otherwise (0.8B) use the tied `token_embd.weight` as the vocabulary matrix.
- Projection convention: `ne0 = d_model` (contiguous K), `ne1 = vocab` (rows M).
- Supported output types: F32, F16, Q8_0, BF16.
- 0.8B vocabulary: 248,320; logits buffer is caller-provided, 993,280 bytes.

## Scratch

- `q35` block scratch: attention/FFN vectors and Q8 activation scratch.
- `q35r` block scratch: recurrent projections/conv/delta vectors and Q8 scratch.
- Model scratch: two `d_model` F32 vectors (`x`, `y`), 8,192 bytes for 0.8B.
- History: `cap * 8` bytes.
- Logits are not owned by the model.
- `q35m-mem-bytes` reports model-owned state and scratch, excluding the caller's
  logits buffer and mapped weights.

## Position and context bounds

- Default position base is 0; `q35m-forward-last` may set an explicit `pos0`.
- Token position is `pos0 + committed_length`.
- Positions must remain `< qwen35.context_length` (262,144 for the 0.8B metadata).
- `committed_length < cap` is required for each new token.
- Complete-model gapped positions are not claimed; the block-level 009E contract
  retains that coverage.

## Auxiliary tensors

- The 0.8B text trunk has no vision/audio/MTP tensors in the text GGUF; all 320
  tensors are `token_embd`, `output_norm`, or `blk.*`.
- The 27B mmproj is a separate GGUF and is never loaded.
- MTP/NextN tensors, if present, are excluded.

## Fail-closed validation

Before allocation, reject: non-qwen35 architecture, missing/incorrect
`token_embd`, `output_norm`, `output.weight`, tokenizer/vocabulary mismatch,
unsupported weight types, wrong dimensions, missing rope/SSM metadata, and
incompatible hybrid schedules. Block modules perform their own tensor validation.
