# Proposed Experiment 007C — Persistent Per-Layer KV Caching for Cached Autoregressive Decoding

## Motivation from Experiment 007B Measurements

Experiment 007B achieved **100% exact tokenization (`24/24`)**, **100% exact greedy autoregressive generation (`56/56` tokens across 3 prompts)**, reproducible sampling, and live REPL programmability — while proving quantitatively why uncached recomputation hits a wall as sequence length grows:

- At `seq = 1` (Experiment 007A), a single-token 30-layer forward pass takes only **`3.155 ms`** (`4T_lmhead`, faster than `1T` pinned `llama.cpp`!).
- Yet in Experiment 007B's **uncached** chat generation (`37` prompt + `16` generated tokens), recomputing all `37..52` tokens on every step pushes per-token latency from `129 ms` to `218 ms` (`5.75 tok/s` uncached vs `384.6 tok/s` cached `llama.cpp 4T` — a `67×` gap!).

## Concrete Scope for Experiment 007C

1. **Explicit Bounded Per-Layer FP32 KV Cache (`src/kv-cache.fs`)**:
   - Allocate contiguous `K` and `V` buffers of shape `[n_layer=30, max_seq, n_head_kv=3, head_dim=64]` FP32 (`30 × 2 × 512 × 192 × 4 = 23.6 MiB` for `max_seq = 512`).
   - Explicit lifecycle (`kv-alloc`, `kv-reset`, `kv-free`), tracked `kv-pos`, stale-Brain-mapping guard, and quiescent-boundary protection.
2. **Cached Single-Token Attention Path (`causal-gqa-attn-cached-f32`)**:
   - During **prefill** (`seq` prompt tokens at `pos0 = 0`): write `K_rope[0..seq-1]` and `V[0..seq-1]` into the cache and run causal attention.
   - During **decode step `t`** (`1` new token at `pos = cur_pos`): compute projections & RoPE for **only 1 token**, append `K_rope[pos]` and `V[pos]` to the layer cache, and attend query `Q_rope[pos]` against cached `K[0..pos], V[0..pos]` in `O(pos)` (reusing `dot-forth-native` if needed)!
3. **Bit-Exact Equivalence Validation Against Uncached Experiment 007B**:
   - Verify cached prefill + cached step-by-step decode matches uncached `model-forward-all` logits and generated token sequences to FP32 machine epsilon across all 30 blocks and all prompts!
4. **Expected Performance Impact**:
   - Single-token cached decode latency should drop from **`129–218 ms/tok` → `~3.2–3.8 ms/tok`** (**`~260–310 tok/s`** — a **`~50×` speedup** over Experiment 007B uncached chat generation!) while raising practical context limits from `128–256` tokens to `512–2048+` tokens!
5. **Preserve Full-Model Interactive Programmability**:
   - Keep `op-transformer-block`, `op-select-token`, `op-attn`, and KV-cache inspection/intervention live from the Forth REPL!
