# Next Experiment Priorities — Post-009I.4A Evidence-Driven Roadmap

Every priority below is ranked strictly by **measured wall-clock impact** from Experiment 009I.4A's profiling, hardware bandwidth ceiling (`127.15 GB/s` CPU DRAM read limit), and conversation replay measurements.

---

## Priority 1 — Incremental Conversation State Reuse + Single Turn Checkpoint (`009I.4B`)

- **Measured bottleneck:** In our 5-turn `Qwen3.8-27B` chat benchmark (`conv-27b-nw10.log`), **97.7%** of total conversation wall time was spent in prompt prefill, and **68.5%** (`352 / 514` tokens, growing to **81.8%** on Turn 5) reprocessed already-committed conversation history.
- **Expected user-visible gain (Analytical from measured `3.91 tok/s` prefill):**
  - Turn-5 time-to-first-token on `27B` drops from **`~43.5 s` to `~7.9 s` (`5.5x` faster TTFT)** with **zero kernel changes**.
  - Cumulative 5-turn prefill drops from **`~131.5 s` to `~41.4 s` (`3.18x` faster)**.
- **Scope:**
  1. Prefix-match incoming prompt token IDs against `arch-context-history` (`q35m-toks`) when `arch-cache-valid?` is true, prefilling only the uncommitted suffix (`init-ids[L_match .. np-1]`).
  2. Add a single turn-boundary recurrent state snapshot (`156.9 MB` on `27B`, `19.6 MB` on `0.8B`, `< 1 ms` copy) taken right before `<think>` so templates that strip prior-turn `<think>...</think>` (`qwen35-0.8b` and `qwen38-27b` with `thinking = on`) also achieve `~4.8x` TTFT speedups without full replay from token `0`.

---

## Priority 2 — Batched Prompt Prefill (`Q8_0` + `BF16` / `FP16` Multi-Token GEMM)

- **Measured bottleneck:** Single-token prefill reads all `26.984 GB` of `27B` trunk weights from unified memory *once per prompt token*, capping single-token CPU prefill at `3.94 tok/s` (`91%+` of M3 Max's `127.15 GB/s` CPU DRAM ceiling).
- **Measured potential (from pinned `llama.cpp` `W3` 55-token benchmark at 10 threads):**
  - `llama.cpp` `batch_prefill` (`8.05 tok/s`, `6.84 s`) is **`2.04x` faster** than FORTHBrain single-token prefill (`3.94 tok/s`, `13.95 s`) and **`2.42x` faster** than `llama.cpp` `seq_prefill` (`3.32 tok/s`, `16.56 s`).
  - On `Qwen3.5-0.8B`, batched GEMM prefill reaches `734 tok/s` vs `111.4 tok/s` sequential (`6.6x` faster).
- **Scope:** Forth-authored ARM64 NEON/SDOT `B`-token (`B = 4` or `8`) `Q8_0`, `BF16`, and `FP16` GEMM kernels sharing each weight block load across `B` prompt tokens, paired with `arch-prefill` chunking. Combined with Priority 1, Turn-5 `27B` TTFT drops from **`43.5 s` -> `~3.9 s` (`>11x` faster)**.

---

## Priority 3 — Native NEON Elementwise / Normalization Kernels + Long-Context Parallel Cached Attention

- **Measured bottleneck (`m2-prof-27b-nw10.log` and `cap-probe.log`):**
  1. At short context (`cap = 128`, `282.4 ms` wrapped decode step on `27B` at `10` workers), GEMVs (`252.3 ms`, `89.3%`) and parallel SSM (`5.8 ms`, `2.0%`) leave **`~24.3 ms/token` (`8.6%`)** in portable Forth operations:
     - `op-silu-mul`: **`11.55 ms/token`** (`1,409,024` elements)
     - `op-rmsnorm`: **`6.32 ms/token`** (`2,881` calls)
     - `vec-add-f32`: **`2.10 ms/token`** (`128` calls)
     - `op-ssm-l2` + `op-sigmoid-mul` + `sample-greedy`: **`2.60 ms/token`**
     Accelerating these in `backends/apple-arm64` can save **`~18–20 ms/token` (`~7%` faster `27B` decode: `277 ms -> ~258 ms/tok`, `3.88 tok/s`, reaching `91%` of the physical CPU DRAM floor; and `~20%` faster `0.8B` decode: `14.05 ms -> ~11.2 ms/tok`, `~89 tok/s`, surpassing pinned `llama.cpp` on `0.8B` as well!)**.
  2. **At long context (`n_valid = 2048..4096`), `op-attn-cached` becomes a major bottleneck:**
     - Measured across 16 full-attention layers on `27B`: `0.06 ms` (`L=1`), `1.52 ms` (`L=64`), `12.0 ms` (`L=512`), **`48.9 ms` (`L=2048`)**, and **`171.3 ms` (`L=4096` — `+62%` step latency!)** because `causal-gqa-attn-cached-neon-stages` is single-threaded and calls portable `softmax-f32` (`24` heads * `4096` `fexp`s * `16` layers).
     - Partitioning `op-attn-cached` across the `24` query heads on the existing worker pool + native NEON softmax will cut `L=4096` attention overhead from **`171.3 ms` down to `< 12 ms`** (`>14x` faster long-context decode!).

---

## Priority 4 — Fundamental Ceiling Note for Further `27B` Single-Token Decode Speedups

- On Apple M3 Max **CPU**, reading `29.53 GB` of `Q8_0 + BF16` weights at the hardware's measured `127.15 GB/s` CPU DRAM read limit imposes a hard physical ceiling of **`4.26 tokens/s` (`234.6 ms/token`)** for `Qwen3.8-27B-UD-Q8_K_XL`. FORTHBrain is **already at `3.61–3.65 tokens/s` (`85%` of physical CPU ceiling)** and **32% faster than 12-thread `llama.cpp` CPU (`2.73 tokens/s`)**.
- Exceeding `~4.2 tokens/s` single-token decode on `27B` without GPU will require either:
  1. Lower-bit quantization support (e.g., `Q4_0` / `Q4_K` / `Q6_K`, reducing weight traffic by `1.5x–2.0x`), or
  2. Multi-Token Prediction (`MTP` / speculative decoding using `blk.64.nextn.*`, which is already present in `Qwen3.8-27B-UD-Q8_K_XL.gguf`!), amortizing each `29.5 GB` weight read across `2` accepted tokens!
