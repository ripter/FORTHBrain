# Qwen3.8-27B Implementation Roadmap

This roadmap is based on the actual local GGUF inspected in
`qwen-model-inventory.json`; it does not claim Qwen execution.

## Reference facts

- File: `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`
- SHA256: `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- GGUF architecture: `qwen35`
- 65 blocks in the tensor namespace: 64 text-trunk blocks plus one MTP/NextN block
- 48 linear-attention (gated delta-net) blocks and 17 full-attention blocks
  (16 trunk full-attention blocks + the MTP block)
- 5,120 hidden width, 17,408 FFN width, 24 query heads, 4 KV heads,
  256 key/value head length, 262,144 declared context
- SSM: conv kernel 4, state size 128, group count 16, time-step rank 48,
  inner size 6,144
- Full attention interval 4; full-attention layers `3,7,11,...,63,64`
- RoPE base `1e7`, dimension count 64, sections `[11,11,10,0]`
- Tensor types: 453 Q8_0 (26.29 GB), 53 BF16 (5.14 GB), 360 F32 (10.69 MB)
- Tokenizer: GPT-2 BPE, pre-tokenizer `qwen35`, 248,320 tokens, 247,587 merges
- Separate mmproj: `Qwen3.8-27B-mmproj-BF16.gguf`, architecture `clip`,
  projector `qwen3vl_merger`, 27 vision blocks
- Pinned llama.cpp revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`
  recognizes `qwen35` and `qwen35moe`; it was not used to execute this model here.

## Milestone 0 — package selection and rejection (this experiment)

Implemented: `qwen35` is discovered as an unsupported architecture, rejected
before allocation/execution, with no `model-alloc` loaded. This is the safe
default until a package exists.

## Milestone 1 — tokenizer and text-only template

Required work:

- add `qwen35` pre-tokenizer behavior to the reusable tokenizer family;
- verify vocabulary/merges/special-token IDs against `llama-tokenize` and the
  pinned tokenizer;
- implement a text-only Qwen chat serializer first: system/developer merge,
  user/assistant turns, `<|im_end|>`, and the assistant generation prefix;
- defer tools, image/video placeholders, and full reasoning policy.

Correctness oracle: exact token-ID sequences for fixed prompts; chat template
bytes must match the reference for text-only messages.

## Milestone 2 — missing numerical tensor formats

Existing reusable operations:

- Q8_0 × Q8_0 GEMV (`gemv-q8_0-q8_0`, portable and native);
- Q8_0 activation quantization and row dequantization;
- F32 RMSNorm, softmax, dot, vector add, SiLU/multiply;
- Q4_0/Q4_1 paths for the SmolLM2 reference.

Missing for this model:

- BF16 decode and GEMV/dot path for 53 tensors, including `output.weight` and
  full-attention Q/K/V;
- any Qwen-specific combined Q+gate projection helper;
- per-head Q/K RMS normalization;
- MRoPE/YaRN section handling and attention scaling;
- sigmoid attention gate;
- gated delta-net operations:
  - conv1d state and causal convolution;
  - L2 normalization of Q/K;
  - beta sigmoid and alpha softplus + `ssm_dt` bias + `ssm_a` gating;
  - delta-rule recurrent state update;
  - gated RMSNorm with SiLU gate;
  - `ssm_out` projection.

These belong in numerical/architecture-owned Forth code; no new C kernel is
required for the first correctness milestone.

## Milestone 3 — full-attention Qwen35 layers (17 layers)

Sequence:

1. RMSNorm with `attn_norm`;
2. combined Q+gate projection (`attn_q.weight`, BF16), split into Q and gate;
3. per-head Q RMSNorm (`attn_q_norm`);
4. K/V projections (`attn_k`, `attn_v`, BF16), per-head K RMSNorm;
5. MRoPE, causal GQA attention with 24 query / 4 KV heads, head dim 256;
6. sigmoid gating of attention output;
7. `attn_output` projection;
8. residual + `post_attention_norm`;
9. dense SwiGLU FFN with Q8_0 gate/up/down;
10. residual.

The existing generic causal GQA code can be reused only after head-dim/quantized
projection and gating/normalization differences are handled.

## Milestone 4 — gated delta-net linear-attention layers (48 layers)

Persistent state per layer:

- convolution state for kernel size 4 over `conv_dim = 2*key_dim + value_dim`
  (`2*16*128 + 48*128 = 10,240` channels);
- recurrent delta-net state with value head dim 128, 48 value heads, and
  key/state dimension 128;
- no conventional KV cache for these layers.

Sequence:

1. RMSNorm with `attn_norm`;
2. QKV + gate projections (`attn_qkv`, `attn_gate`, Q8_0);
3. conv1d state update + SiLU;
4. split Q/K/V, L2 normalize Q/K;
5. beta sigmoid, alpha softplus and `ssm_a` gate;
6. delta-rule recurrent state update;
7. gated RMSNorm (`ssm_norm`, SiLU gate);
8. `ssm_out` projection;
9. residual + `post_attention_norm`;
10. dense SwiGLU FFN;
11. residual.

This is the main reason the architecture state contract must not assume KV-only
state. A hybrid context must expose committed length, capacity, reset/rebuild, and
opaque state bytes without exposing a KV-only layout.

## Milestone 5 — hybrid persistent state and rebuild

Required behavior:

- allocate per-layer conv state and recurrent state alongside KV state for full
  attention;
- snapshot/rebuild semantics for correctness after numerical operation changes;
- rollback on failed token commit;
- reject rebuild when exact state cannot be reconstructed;
- expose context length/capacity/history and state bytes through the architecture
  contract.

The simple SmolLM2 `kv-rebuild` pattern is not sufficient for the recurrent
portion unless snapshots or recomputation are implemented.

## Milestone 6 — output head, EOG and text generation

- BF16 `output.weight` projection and `output_norm`;
- Qwen EOG/control token set (include `<|im_end|>`, `<|endoftext|>`, and any
  configured control tokens);
- thinking/reasoning stream policy separated from ordinary text streaming;
- stop conditions and tokenizer streaming for multi-byte text.

## Milestone 7 — optional MTP and vision

- MTP: one `blk.64` draft block with `nextn.eh_proj`, `enorm`, `hnorm`,
  `shared_head_norm`; not part of baseline text generation.
- Vision: separate `clip` mmproj with 27 blocks and `qwen3vl_merger`; future
  architecture/capability, not a reason to load vision code for text generation.

## Recommended intermediate reference

Do not download yet. If a smaller model is available for validation, prefer a
`qwen35` text model from the same family (for example a Qwen3.5/3.8 0.8B or 2B
GGUF) with the same tokenizer family and full/linear layer pattern. It should
exercise both `attn_*` and `ssm_*` paths, hybrid state, and the Qwen tokenizer
without the 27B memory/bandwidth cost.

Acceptance criteria for an intermediate model:

- exact metadata/tensor pattern matches the qwen35 package's expected inventory;
- both a full-attention layer and a linear-attention layer are present;
- tokenizer pre-tokenizer is `qwen35`;
- reference logits/token IDs available from pinned llama.cpp or an independent
  Python oracle.

## Correctness gates before touching the 27B model

1. tokenizer exact-ID conformance;
2. BF16 decode/GEMV conformance against pinned GGML;
3. Q/K RMSNorm and MRoPE conformance;
4. full-attention layer output vs reference;
5. linear-attention layer output and state vs reference;
6. hybrid prompt prefill and incremental token equality;
7. text generation token equality on fixed prompts;
8. no regressions in SmolLM2/portable/native paths.

## Explicit non-goals for 009C

No Qwen execution, no new optimized kernels, no GPU, no server/GUI, no vision/MTP
implementation, and no claim of Qwen compatibility.
