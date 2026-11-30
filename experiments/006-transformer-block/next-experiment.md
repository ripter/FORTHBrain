# Proposed Experiment 007 — Targeted Kernel Optimization & Complete 30-Block `SmolLM2-135M` Forward Pass

## Readiness Assessment: Are We Ready for Experiment 007?

**Yes.** Experiment 006 proved that FORTHBrain executes complete real `SmolLM2-135M` transformer blocks (`blk.0`, `blk.15`, `blk.29`) directly from read-only `mmap`'d GGUF weights, matching both our independent execution-matched Python oracle (`rel_rms = 8.3e-9` on `blk.0`, `1.5e-10` on `blk.15`, `1.9e-8` on `blk.29`) and pinned `llama.cpp` (`cb_eval`), while preserving zero-restart interactive Forth replacement of intermediate neural operations.

## Concrete Scope for Experiment 007

Guided directly by Experiment 006's measured profiling breakdown (`profiling-results.csv`), Experiment 007 should implement the small, high-leverage missing pieces needed for a complete 30-block forward pass (logits from token IDs) and competitive single-token speed:

1. **Profile-driven Forth-authored ARM64 NEON kernels (3 targeted additions, reusing Experiment 002/003's AOT mechanism)**:
   - **`Q4_1 × Q8_1` NEON+SDOT GEMV** (eliminates the `93%` / `1.34 ms` scalar bottleneck on `blk.0`, `blk.1`, and `blk.10`, expected `~80×` speedup to `~17 µs`).
   - **`FP32 → Q8_0` & `Q8_1` NEON activation quantizer** (eliminates the `21%` / `24 µs` per-block quantization overhead, expected `~40–50×` speedup from `~4–11 µs` to `~0.1–0.2 µs`).
   - **`Q8_0 × Q8_0` NEON+SDOT GEMV** (required for the tied `49,152 × 576` `token_embd.weight` LM head projection producing vocabulary logits).
2. **Complete 30-layer single-pass forward execution (logits from fixed token IDs, no tokenizer/chat loop yet)**:
   - Chain `brain-embed-tokens` → `blk.0 .. blk.29` → final `output_norm` (`RMSNorm`) → tied `token_embd.weight` (`Q8_0 × Q8_0` LM head) → `49,152` FP32 logits.
   - Independently validate top-k token predictions and full logit vectors against pinned `llama.cpp` (`llama_get_logits_ith`) on fixed prompt token sequences!
3. **Minimal KV cache & greedy next-token generation (Experiment 007B or 008)**:
   - Add an explicit, bounded per-layer FP32/FP16 KV cache and minimal BPE tokenizer/detokenizer (reading `tokenizer.ggml.tokens` & `merges` directly from the open Brain) to achieve FORTHBrain's first end-to-end interactive token generation — while keeping every layer and operation inspectable and replaceable from the Forth REPL!
