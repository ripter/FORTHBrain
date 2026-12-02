# Next Experiment (proposed)

## 009G.3 — Qwen3.5-0.8B CLI integration and generation

Complete text-trunk execution is validated in 009G.2. The next milestone is
application integration, not new numerical work.

Scope:

1. Register qwen35 in `architectures/catalog.txt` only after `arch-select`,
   tokenizer selection and chat serialization are wired end-to-end.
2. Select the qwen35 tokenizer (`tokenizer.ggml.pre=qwen35`) and the exact chat
   serializer through the 009G.1 session interface.
3. Connect `fb-open` / `fb-prefill` / `fb-step` / `fb-rebuild` to the model-level
   state, preserving the CLI's architecture-independence.
4. Validate greedy and sampled generation against pinned llama.cpp on short
   sequences, then a small prompt set.
5. Preserve SmolLM2 and all 009G.2 correctness/lifecycle tests.
6. Measure end-to-end prefill/decode separately from raw trunk execution.

Out of scope: 27B execution, MTP/speculative decoding, vision, tools, API server,
training, new native kernels.

Known blockers inherited from 009G.2: the portable tied-F16 vocabulary projection
is the dominant decode cost; a native F16 or vocabulary-projection path would need
its own contract and validation. The 27B remains out of scope until a memory-bounded
execution plan and MTP/embedding-type decisions exist.
