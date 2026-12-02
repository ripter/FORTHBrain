# Next Experiment

1. Extend `reference/llama-capture-qwen35.c` with the linear-layer callback names
   listed in `gated-deltanet-implementation-plan.md` and capture them for one 0.8B
   linear layer.
2. Build and validate an independent Python gated delta-net reference against those
   captures, including the exact head mapping and update order.
3. Implement `conv_state` and `recurrent_state` in the architecture-owned state
   object with the same reset/rollback/signature policy as the full-attention KV
   cache.
4. Implement one linear block in Forth and validate every intermediate, then a
   full+linear pair, then the complete 0.8B trunk.
5. Only after the recurrent path passes: register qwen35 in
   `architectures/catalog.txt`, implement `arch-prefill`/`arch-step`, and enable
   complete 0.8B generation. Keep the 009C rejection contract documented as
   superseded at that point.
6. Add BF16 full-attention execution against the 27B tensor types (the BF16 GEMV
   contract already exists from 009D).
7. Treat MTP/NextN and vision as separate later milestones.
