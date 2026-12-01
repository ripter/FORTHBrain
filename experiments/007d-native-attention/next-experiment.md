# Proposed Experiment 008 — Practical Neural Activation Research in FORTHBrain

## Readiness Assessment: Are We Ready for Experiment 008?

**Yes — 100% ready!** With Experiment 007D complete, FORTHBrain now provides:
- **Complete 30-layer `SmolLM2-135M` text-in, text-out cached inference in Forth** at **`285–306 tok/s`** incremental decode (`ctx = 1..64`, within **`1.10×–1.15×`** of single-threaded pinned `llama.cpp`!), **`255 tok/s`** at `ctx = 128`, **`162–163 tok/s`** at `ctx = 512` (`9.3×` over Exp 007C), and **`100–105 tok/s`** at `ctx = 1023` (`12.9×` over Exp 007C)!
- **Zero-restart interactive `Defer` hooks** at every meaningful layer boundary (`op-rmsnorm`, `op-rope`, `op-attn-cached`, `op-silu-mul`, `op-transformer-block-cached`, `op-lm-head`, `op-select-token`), conservative cache-validity tracking (`kv-sig` + monotonic `brain-gen-id`), atomic rollback, and bit-exact portable reference paths.

**Is additional inference optimization necessary before a research preview release?**
**No.** At `~160–300 tok/s` interactive decode up to `512` tokens (and `~100 tok/s` at `1024` tokens) with `115 ms` chat TTFT, FORTHBrain is already fast enough for fluid, interactive mechanistic interpretability and activation-intervention research from the Forth REPL!

## Concrete Scope for Experiment 008 (Practical Activation Research)

1. **Logit-Lens Layer Trajectory Inspection (`logit-lens`)**:
   - Project any intermediate layer `blk.0 .. blk.29`'s hidden state directly through `output_norm` + `op-lm-head` during a single forward pass to inspect how token predictions evolve layer-by-layer in the Forth REPL.
2. **Per-Head Attention Ablation & Attention-Pattern Inspection**:
   - Build directly on `op-attn-cached` and `kv-scores` to record/print per-head attention weights and selectively ablate/scale individual `(layer, head)` pairs (generalizing Experiment 007D's `mask-head0-attn`).
3. **Activation Patching / Steering Between Cached Prompts**:
   - Capture residual-stream activation vectors at `(layer, pos)` from prompt A and patch/add scaled direction vectors into prompt B using `op-transformer-block-cached` + `kv-rebuild`, quantifying exact logit & probability shifts reproducibly.

*(Optional future speedups if long-context `>= 512` or batched prompt prefill later become priorities: exact fast-exp vectorized `softmax-f32` to cut `23%–30%` at `ctx = 512..1023`, and NEON `RMSNorm` / `SwiGLU` / multi-token prefill GEMM.)*
