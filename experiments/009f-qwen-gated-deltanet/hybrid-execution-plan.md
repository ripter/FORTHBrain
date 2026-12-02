# Experiment 009G Plan — Complete qwen35 Hybrid Text Execution

Both block types now execute and are independently validated: full-attention
(009E, `src/qwen35-block.fs`) and Gated DeltaNet (009F, `src/qwen35-recurrent.fs`).
009G composes them into a complete text-only hybrid forward pass.

## 1. Layer schedule

- Trunk blocks `0 .. n_layer-1`; block `il` is full-attention when
  `(il+1) % full_attention_interval == 0`, otherwise linear. The schedule is
  already validated against `qwen35.full_attention_interval` and the absence of an
  explicit recurrent-layer array.
- MTP/NextN blocks (`il >= n_layer`) are excluded from the main pass.
- For the 0.8B: 24 trunk blocks, 6 full + 18 linear. For the 27B: 64 trunk blocks,
  16 full + 48 linear, plus MTP block 64 (out of scope).

## 2. Embedding access

- `token_embd.weight` is F16 in the 0.8B (tied with the output) and F16 in the 27B
  as well, but the 27B has a separate BF16 `output.weight`.
- Add a portable F16 embedding row decode (already available via
  `f16-row>f32`) and use `bf16-row>f32` when `token_embd` is BF16.
- Do not add a model loader: read the mapped tensor directly, one row per token.

## 3. State ownership

One architecture-owned hybrid state object per Brain with two regions:

```text
attention region : per full-attention block  K/V [cap, n_kv*head_dim] + slot positions
recurrent region : per linear block          conv history + recurrent matrix
```

The two existing modules already provide the allocators, accessors, validity
signatures and rollback contracts. 009G adds a thin owner that:

- allocates both regions with the same token capacity;
- keeps a per-layer dispatch table (`il -> block kind, state offsets`);
- exposes reset, rebuild-from-token-history, cache-validity and memory reporting
  through the 009C arch contract;
- binds both modules' `op-*` boundaries once and snapshots a single combined
  signature (`op-rmsnorm`, `op-silu-mul`, `op-attn-cached`, `op-matvec-*`,
  `q35-ffn-act-hook`, `q35r-conv-hook`, Brain mapping).

## 4. Complete forward pass

Per token (or per sequence prefix), for `il` in `0..n_layer-1`:

1. `xnorm = RMSNorm(x, blk.il.attn_norm)`.
2. Full-attention: the 009E block body (Q+gate, norms, RoPE, GQA, gate, `wo`).
   Linear-attention: the 009F body (qkv/gates, conv, delta, gated norm, `ssm_out`).
3. `x += attn_out`; `x += ffn(RMSNorm(x, post_attention_norm))` (dense SwiGLU).
   The two modules already return the complete post-FFN block output; 009G chains
   them and must not edit their internals.
4. After the last block: `h = RMSNorm(x, output_norm)`.
5. `logits = output.weight · h` when present, else the tied `token_embd.weight`
   transposed projection (0.8B). BF16/Q8_0/F16/F32 dispatch through `q35-gemv`.

Incremental decoding uses the same per-layer state and processes one token; prefill
loops the same code. Attention positions are absolute; recurrent layers are
position-independent.

## 5. Tokenizer and chat template

- `src/tokenizer.fs` already selects the qwen35 pre-tokenizer from GGUF metadata and
  handles Qwen EOG. No change is expected beyond wiring `fb-tokenize`/`fb-decode`.
- Chat serialization stays per-GGUF: 009D's `src/qwen-chat.fs` implements the 27B
  template. The 0.8B publishes a different template; 009G must select by
  `tokenizer.chat_template` identity (or an explicit per-model template id) rather
  than assume one template for `qwen35`.

## 6. Context lifecycle

- Reset zeroes both regions and clears the committed token history.
- Rebuild replays the committed token IDs from the embedding through the full
  forward pass, regenerating both states; this is the deterministic recovery path.
- Capacity exhaustion and any execution failure invalidate the combined state;
  a reset/rebuild is required. The 009E/009F commit/rollback semantics are preserved
  by delegating to their block entry points.

## 7. Registration and CLI

- Add `qwen35|qwen35|architectures/qwen35/arch.fs|...` to
  `architectures/catalog.txt` only after complete execution passes, and implement
  `arch-prefill`/`arch-step`/`arch-reset`/`arch-rebuild` in the package.
- This supersedes the 009C "qwen35 is rejected" contract; record that explicitly
  and keep the 009C archive untouched.
- The CLI/engine is architecture-agnostic already (`fb-*`); it should need no
  Qwen-specific code beyond template selection (which must live in a reusable
  module, not in the CLI).
- Native backends remain optional: the portable `op-*` boundaries are the same ones
  the ARM64 kernels already replace for Q8_0 GEMV and cached attention.
  New native work is only justified for the linear-block GEMV and the delta/conv
  loops after correctness is established.

## 8. Reference comparison

1. Pinned `llama-capture-qwen35` captures per-step `l_out-<il>` for every trunk
   layer, `result_norm` and `result_output` for 23 tokens.
2. Compare the 0.8B complete forward pass layer by layer, then logits
   (max abs and rank agreement), then greedy token sequences for several prompts.
3. Require the same tolerances used per block (block output 2e-3/1e-3); logits may
   accumulate more quantization noise and need a documented, pre-declared bound.
4. Also compare the 27B metadata/logits only after a small-model pass; the 27B is
   not authorized for execution in this plan.

## 9. Remaining blockers

- No complete-model tokenizer/template selection by GGUF identity yet.
- `output.weight` typing differs (untied BF16 vs tied F16); the BF16 GEMV exists but
  was not exercised on a real BF16 vocabulary projection.
- The 27B has 3:1 key-head expansion and much larger conv/value dimensions; the
  implementation is generic but only the 0.8B configuration is executed here.
- MTP/NextN, vision and tools remain separate milestones.
