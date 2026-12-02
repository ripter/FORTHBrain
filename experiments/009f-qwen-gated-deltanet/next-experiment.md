# Next Experiment

1. Implement the hybrid state owner and complete text-only forward pass described in
   `hybrid-execution-plan.md` (Experiment 009G).
2. Validate the 0.8B layer by layer against per-step `l_out` captures, then logits and
   greedy tokens for several prompts.
3. Add per-GGUF tokenizer/template selection (the 0.8B and 27B templates differ).
4. Implement the untied BF16 vocabulary projection path and validate it on the 27B
   tensor metadata (without executing the 27B unless authorized).
5. Register qwen35 in `architectures/catalog.txt` only after complete execution
   passes; explicitly supersede the 009C rejection contract and preserve that archive.
6. Measure and, if justified, add native kernels for the linear-block GEMV and the
   delta/conv loops; keep the portable path as the correctness reference.
7. Keep MTP/NextN, vision and tools as separate later milestones.
