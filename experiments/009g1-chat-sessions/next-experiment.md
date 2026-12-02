# Next Experiment (proposed)

## 009G.2 — Qwen3.5-0.8B end-to-end text generation

Use the 0.8B model as the intermediate before the 27B target. This experiment did
not execute Qwen neural inference and makes no Qwen generation claim.

Scope:

1. Register a qwen35 architecture package only after `arch-validate` checks the
   exact 0.8B tensor inventory and metadata.
2. Bind the existing qwen35 full-attention and gated delta-net blocks into a
   complete embedding-to-logits loop.
3. Select the tokenizer from `tokenizer.ggml.pre=qwen35` and the serializer from
   exact `tokenizer.chat_template` bytes through `src/chat-session.fs`.
4. Verify token IDs, per-layer intermediates, final logits, and greedy text
   against an independent reference on the 0.8B Brain.
5. Keep the CLI model-independent: it should load a Brain, select tokenizer and
   chat serializer from metadata, and contain no Qwen formatting code.
6. Preserve all current SmolLM2 and numerical regressions.

Only after 0.8B parity should the 27B target be attempted. The 27B Q8_0 model is
31.5 GB and needs a scoped memory/execution plan; no timing claim should be made
from this host without measuring it.
