# Next Experiment

1. Split the tokenizer into a reusable GPT-2 BPE core plus selectable pre-tokenizers,
   starting with `smollm` and `qwen35`. Verify token IDs against pinned llama.cpp.
2. Implement a text-only Qwen chat serializer (system/developer merge, user/assistant,
   `<|im_end|>`, assistant prefix) without tools/vision/reasoning policy.
3. Add BF16 decode/GEMV and per-head Q/K RMSNorm tests against pinned GGML.
4. Implement a full-attention Qwen35 layer (Q+gate projection, MRoPE, GQA, sigmoid
   gate, post-attention norm, dense SwiGLU) and compare a single layer against the
   pinned reference.
5. Implement the gated delta-net linear-attention layer with conv/recurrent state,
   L2 normalization, beta/alpha gating, delta update, and gated RMSNorm.
6. Define hybrid persistent-state snapshot/rebuild semantics and test prompt prefill
   plus incremental decoding.
7. Use a small qwen35-family intermediate model if available; do not download it
   without authorization.
8. Keep MTP and vision as separate later milestones.
