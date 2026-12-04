# Conversation Prefill Analysis — Experiment 009I.4A

## 1. Measured Multi-Turn Reprocessing Cost

Currently, every interactive chat turn in `tools/cli/cli.fs` serializes the complete conversation transcript (`chat-build`), tokenizes it (`fb-tokenize`), and calls `fb-generate-tokens` (`cgen-from-tokens`), which executes `arch-reset` and re-prefills every token from position `0`.

### Measured 5-Turn `Qwen3.8-27B` Session (`W5`, `gforth-fast`, `10` workers)

| Turn | Serialized Bytes | Serialize + Tokenize | Prompt Tokens | Already-Processed Prefix Tokens | Prefill Time | Decode Calls | Decode Time | Total Turn Time | Prefill Share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `162 B` | `0.072 ms` | `34` | `0` (`0.0%`) | `9.44 s` | `1` | `0.30 s` | `9.74 s` | `96.9%` |
| 2 | `323 B` | `0.099 ms` | `72` | `35` (`48.6%`) | `19.99 s` | `2` | `0.60 s` | `20.58 s` | `97.1%` |
| 3 | `451 B` | `0.121 ms` | `101` | `74` (`73.3%`) | `28.07 s` | `3` | `0.90 s` | `28.98 s` | `96.9%` |
| 4 | `634 B` | `0.170 ms` | `137` | `104` (`75.9%`) | `38.15 s` | `2` | `0.60 s` | `38.75 s` | `98.4%` |
| 5 | `786 B` | `0.192 ms` | `170` | `139` (`81.8%`) | `47.40 s` | `3` | `0.91 s` | `48.31 s` | `98.1%` |
| **Sum** | — | **`0.654 ms`** | **`514`** | **`352` (`68.5%`)** | **`143.05 s`** | **`11`** | **`3.31 s`** | **`146.36 s`** | **`97.7%`** |

*(Measured at Milestone 0c, `10` workers, `spin=5000`; at final `spin=30000` (`3.91 tok/s` prefill), the same 514 prefill tokens still cost `~131.5 s`, of which `~90.0 s` (`68.5%`) is pure redundant reprocessing of prior turns!)*

Key measured observations:
- **Chat serialization + BPE tokenization are negligible:** `0.07–0.19 ms` per turn (`< 0.001%` of turn latency).
- **Prefill dominates multi-turn latency:** Across 5 concise turns, `97.7%` of total wall time (`143.05 s` of `146.36 s`) was spent in prefill, and **`68.5%` of all prefill forward passes (`352` of `514` tokens)** recomputed tokens that were already committed to hybrid state on the preceding turn. By Turn 5, **81.8%** (`38.8 s` out of `47.4 s` TTFT) is redundant prefix recomputation; over a 10-turn conversation, redundant prefix cost grows quadratically (`O(T^2)`).

---

## 2. Quantitative Evaluation of Candidate Reuse & Prefill Strategies

*(Per Section 10, the table below separates measured baselines/reference timings from analytical projections derived from our measured per-token rates.)*

| Strategy | Applicable When | Estimated 5-Turn `27B` Prefill (`10w`) | Estimated Turn-5 TTFT (`10w`) | Engineering Complexity & State Implications |
|---|---:|---:|---:|---|
| **Current full replay (Measured)** | Always | `131.5 s` (`514` tok @ `3.91/s`) | `43.5 s` (`170` tok) | Zero extra state; `O(T^2)` cumulative turn cost. |
| **1. Exact serialized-token prefix + incremental hybrid continuation (Estimate)** | `qwen38-27b` (`preserve_thinking=1`, `thinking=off`), `smollm2` | **`41.4 s` (`162` new tok, `3.18x` faster)** | **`7.9 s` (`31` new tok, `5.5x` faster)** | **Low–Medium.** Compare new tokenized prompt `ids[0..N-1]` against `q35m-history` (`q35m-toks[0..L-1]`) + `cgen-pending-tok`. When `ids[0..L-1]` matches committed history, skip `arch-reset` and prefill only `ids[L..N-1]`! |
| **2. Turn-boundary recurrent checkpoint + partial replay (Estimate)** | `qwen35-0.8b` (strips `<think>\n\n</think>\n\n` on prior turns) & `qwen38-27b` (`thinking=on` / `/pop`) | **`~46.5 s` (`~182` tok, `2.83x` faster)** | **`~9.0 s` (`~35` tok, `4.8x` faster)** | **Medium.** Unlike KV cache (`kv_len` truncation), Gated DeltaNet state (`M[48, 128, 128] = 151.0 MB` + `5.9 MB` conv history on 27B) is destructive in-place. Saving **one** `156.9 MB` pre-assistant snapshot (`~0.7 ms` `memcpy`) allows rolling back `<think>...</think>` when template history strips reasoning tags! |
| **3. Batched prompt processing / GEMM (Measured on `llama.cpp` + Estimate)** | Initial long prompts, RAG/document paste, `/rebuild`, cold turns | **`~64.5 s` alone (`~2.04x` faster); `~20.3 s` combined with #1 (`~6.5x` faster!)** | **`~21.3 s` alone; `~3.9 s` combined with #1 (`~11x` faster!)** | **High.** Measured directly on `W3` (`55` tokens, `10` threads): `llama.cpp` `batch_prefill` (`8.05 tok/s`) is **`2.04x–2.42x` faster** than single-token prefill (`3.32–3.94 tok/s`) by amortizing `26.98 GB` of weight reads across `B` tokens (`GEMM`). Requires multi-row `Q8_0`/`BF16` GEMM kernels and multi-token block scratch. |

---

## 3. Crucial Template-Prefix Subtlety Discovered in Code Audit

Inspecting `src/qwen-chat.fs` (`qwen38-27b`) and `chat/qwen35-0.8b.fs` (`qwen35-0.8b`) revealed an essential difference in token-prefix stability across turns:

1. **`qwen38-27b` (`src/qwen-chat.fs`, default `preserve_thinking = 1`) & `smollm2`:**
   - With `thinking = off`, Turn `k`'s prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n\n`. The assistant generates `<reply>` (trimmed) + `<|im_end|>`.
   - On Turn `k + 1`, `qchat-build` emits `<|im_start|>assistant\n<think>\n\n</think>\n\n<reply><|im_end|>\n<|im_start|>user\n...`.
   - Provided `<reply>` has no leading/trailing whitespace trimmed by `qchat-put-str` (and no BPE boundary merge across `<reply>` + `<|im_end|>`, since `<|im_end|>` is a special token `248046`!), **100% of Turn `k`'s committed tokens remain an exact prefix of Turn `k + 1`!**
2. **`qwen35-0.8b` (`chat/qwen35-0.8b.fs`, lines 54–58):**
   - Turn `k`'s generation prompt appends `<|im_start|>assistant\n<think>\n\n</think>\n\n` (`lastu < i`).
   - On Turn `k + 1`, a new user message advances `lastu`, so Turn `k`'s historical assistant block is serialized as `<|im_start|>assistant\n<reply><|im_end|>\n` — **omitting the 4 tokens `248068, 271, 248069, 271` (`<think>\n\n</think>\n\n`) that were fed into the recurrent DeltaNet matrices during Turn `k`!**
   - Consequently, pure longest-common-prefix matching on `qwen35-0.8b` diverges 4 tokens *before* Turn `k`'s assistant reply! Without a pre-assistant recurrent state checkpoint, `qwen35-0.8b` would have to replay from `0`, whereas a single `19.6 MB` (`0.8B`) / `156.9 MB` (`27B`) recurrent checkpoint taken at `<|im_start|>assistant\n` lets Turn `k + 1` restore that checkpoint in `< 1 ms` and prefill only `<reply><|im_end|>\n<|im_start|>user\n...`!

---

## 4. Concrete Engineering Recommendation for Next Experiments

1. **Immediate Priority (Experiment 009I.4B — Incremental Prefix Continuation + Single Turn Checkpoint):**
   - Add an architecture-independent `fb-generate-tokens-incremental` (or opt-in continuation path in `cgen-from-tokens`) that:
     1. Checks `arch-cache-valid?` (`q35m-sig-matches?` already guarantees zero stale reuse if any `Defer` op, profile, worker mode, or hook changed!).
     2. Computes the exact longest common token prefix `L_match` between `init-ids[0..np-1]` and `arch-context-history` (`0..L_used-1`), ensuring at least `1` token (`L_match < np`) remains to produce fresh logits.
     3. When `L_match == L_used` (the common case in `qwen38-27b` with `thinking = off` and `smollm2`!), skips `arch-reset` completely and prefills only the suffix `init-ids[L_used .. np-1]` (`5.5x` Turn-5 TTFT speedup on 27B with **zero extra memory**!).
     4. Adds one optional `arch-checkpoint` / `arch-restore-checkpoint` slot (`156.9 MB` on 27B = `0.5%` of RSS; `19.6 MB` on 0.8B) saved just before assistant generation so `qwen35-0.8b` and `thinking = on` sessions also achieve `~4.8x` multi-turn TTFT speedup without replaying from position `0`!
2. **Subsequent Priority (Batched Prefill GEMM):**
   - Implement `B`-row (`B = 4` or `8`) Forth-authored ARM64 NEON/SDOT `Q8_0` and `BF16` GEMM kernels to double initial-prompt / document prefill throughput (`~3.9 tok/s -> ~8.0 tok/s` on 27B CPU).
