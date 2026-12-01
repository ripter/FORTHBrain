# Next Experiment

1. Obtain authorization, download, and read-only-inspect the proposed
   `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`; verify its exact tensor inventory and tokenizer
   template.
2. Create a qwen35 architecture package that validates the small model but refuses
   execution until the layer implementations are ready.
3. Implement and verify one conventional-attention block using pinned llama.cpp
   intermediate captures.
4. Implement and verify one gated delta-net linear-attention block, including conv
   state and recurrent state.
5. Define the hybrid state snapshot/reset/rebuild lifecycle in the architecture
   contract and validate prompt prefill plus incremental decode.
6. Add per-model tokenizer/template selection so the 0.8B template and the 27B
   template can coexist without CLI-specific branches.
7. Keep MTP and vision separate future milestones.
