# Proposed Experiment 007A — Profile-Driven Native Forth Kernels for Complete-Model Acceleration

## Readiness Assessment: Are We Ready for Experiment 007A?

**Yes.** Experiment 007 established a complete, independently validated 30-layer `SmolLM2-135M` forward pass in FORTHBrain (`0.0` bit-exactness across all 30 blocks + 49,152 logits under portable FP64 accumulation; `0.9979–1.0000` cosine similarity and `10/11` exact Top-1 agreement vs pinned `llama.cpp` under default `fused4`), with full baseline measurements preserved in `experiments/007-model-forward/`.

## Concrete Optimization Targets Ranked Directly by Experiment 007 Profiling

At `seq = 1, 1T` (`41.3 ms` uncached FORTHBrain vs `3.18 ms` pinned `llama.cpp` — a `13.0×` gap), **92.8% of total runtime** comes from just two portable scalar kernels (`83.6%` LM head + `9.1%` three `Q4_1` blocks), plus `21.2%` inside each `Q4_0` block from portable activation quantization:

1. **Priority 1 — Forth-authored ARM64 NEON+SDOT `Q8_0 × Q8_0` GEMV (`op-matvec-q8_0`)**:
   - Currently **`39.5 ms` (`83.6%` of `seq=1`, `36.8%` of `seq=8`)** for `49,152 × 576` (`30.08 MiB` weights).
   - Multi-threaded (`4T`) NEON+SDOT over `30 MiB` at Apple M3 Max bandwidth should drop LM head latency from `39.5 ms` to **`~0.5–1.0 ms`** (`~40–80×` speedup)!
2. **Priority 2 — Forth-authored ARM64 NEON+SDOT `Q4_1 × Q8_1` GEMV (`op-matvec-q4_1`)**:
   - Currently **`4.32 ms` (`seq=1`) / `34.7 ms` (`seq=8`) / `126.0 ms` (`seq=32`)** across just 3 blocks (`blk.0, blk.1, blk.10`).
   - Reusing our Experiment 003 `fused4` structure with `Q4_1` unsigned nibbles + `m * s` term will drop each `Q4_1` `ffn_down` from `1.34 ms` to `~17 µs` (`~80×` speedup, cutting `seq=1` by `4.0 ms` and `seq=32` by `~120 ms`)!
3. **Priority 3 — Forth-authored ARM64 NEON `FP32 → Q8_0` & `Q8_1` Activation Quantizer (`op-quant-q8_0`, `op-quant-q8_1`)**:
   - Currently `50×` slower than GGML NEON (`24.2 µs` / `21%` per `Q4_0` block = `~0.73 ms` across 30 blocks at `seq=1`, `~24 ms` at `seq=32`).
   - Expected `~40–50×` speedup via NEON `vmaxvq_f32` + `vcvtnq_s32_f32` (`~0.7 ms` saved at `seq=1`).
4. **Priority 4 (for longer prompts `seq >= 32`) — Vectorized FP32 `causal-gqa-attn-f32` (reusing `dot-forth-native` + NEON `axpy`)**:
   - Currently `2.17 ms/block` (`~65 ms` across 30 blocks at `seq=32`), dominating prompt prefill once `Q4_1` and `Q8_0` are accelerated.

**Projected post-007A `seq=1` complete-model forward latency**: `~3.5–4.0 ms` (1T) / `~2.0–2.5 ms` (4T) — bringing FORTHBrain directly into the `2.0–3.2 ms` range of pinned `llama.cpp` while retaining 100% interactive `Defer` programmability!

## What Remains After 007A for Autoregressive Generation (Experiment 008)

1. Explicit bounded per-layer KV cache (`[n_layer, max_seq, n_head_kv, head_dim]` FP32/FP16) so decode step `t` computes attention against cached `K[0..t], V[0..t]` in `O(t)` instead of recomputing all `t` tokens.
2. Minimal pure-Forth BPE tokenizer/detokenizer reading `tokenizer.ggml.tokens` and `tokenizer.ggml.merges` directly from the open GGUF Brain (translating raw GPT-2 byte-level pieces like `Ġ`/`Ċ` to UTF-8 text).
3. Simple stop-condition greedy / top-k sampling loop (`eos_token_id = 2`, `max_tokens`).
