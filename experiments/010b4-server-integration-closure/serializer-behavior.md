# 010B.4 — Chat Serialization, Prefix Stability & Reuse Behavior

## 1. Model-Native Serialization vs. Prefix Stability

The server selects a registered chat serializer (`chat/catalog.txt`, via `src/chat-session.fs`) at model load time:

| Serializer ID | Default For | `<think>` Handling on Multi-Turn Conversations | Exact-Prefix Reuse Behavior |
|---|---|---|---|
| `qwen38-27b` (`src/qwen-chat.fs`, `chat/qwen38-27b.fs`) | `Qwen3.8-27B` | With `--thinking off --preserve on`: preserves `<think>\n\n</think>\n\n` on historical assistant turns. Default `--thinking` is `on` (`effort=xhigh`, `preserve=on`) per serializer `init`. | **Prefix-stable:** Turns `2..N` match `arch-context-history[0..L-1]` and achieve incremental KV/SSM reuse (`x_fb.replayed = false`, `63.4%` reduction measured on 27B 4-turn test; `69.38%` on 0.8B 5-turn test). |
| `qwen35-0.8b` (`chat/qwen35-0.8b.fs`) | `Qwen3.5-0.8B` (native GGUF match) | Emits `<think>\n\n</think>\n\n` **only when `i > lastu`** (no later user message). Strips `<think>\n\n</think>\n\n` from earlier assistant turns as soon as a new user message arrives (`i <= lastu`). | **Partial reuse:** Identical `max_tokens=1` repeats (`L == np`) reuse `100%`, and assistant-tail extensions (`i > lastu`) reuse cleanly. Ordinary Turn 2+ (`[U1, A1, U2]`) diverges before `A1`, triggering intentional `prefix-mismatch` full replay because Qwen3.5's hybrid Gated DeltaNet SSM state cannot safely roll back without replay. |
| `smollm2` (`chat/smollm2.fs`) | `SmolLM2-135M` | No `<think>` markers; `<\|im_start\|>role\n...<\|im_end\|>\n`. | **Prefix-stable out of the box:** Turns `2..N` reuse incrementally (`71.64%` reduction measured over 5 turns in `010B.3`). |

> **Important engineering principle:** FORTHBrain **preserves exact GGUF native template matching by default** and never silently rewrites a model's native chat template just to inflate cache hit rates.

## 2. Inspecting & Selecting the Active Serializer

- **Inspect at runtime:** Call `GET /health` and check `model.chat_serializer` (added in `010B.3`):
  ```json
  "chat_serializer": "qwen38-27b"
  ```
- **Default selection:** Exact byte/FNV-1a match of the GGUF's `tokenizer.chat_template` against `chat/catalog.txt` (`qwen38-27b` for `Qwen3.8-27B`, `qwen35-0.8b` for `Qwen3.5-0.8B`, `smollm2` for `SmolLM2-135M`).
- **Explicit override (`010B.4` `--chat-serializer` / `FORTHBRAIN_CHAT_SERIALIZER`):** Users who want prefix-preserving KV/SSM reuse on `Qwen3.5-0.8B` can explicitly pass `--chat-serializer qwen38-27b --thinking off --preserve on`.

## 3. Equivalence Distinctions

- **Cached vs. fresh numerical equivalence (same serializer):** Validated bit-exact (`max_abs_diff = 0.0` across all `248,320` FP32 logits in both `010B.3` on `0.8B` and `010B.4` on `27B`) for identical requests under the same serializer.
- **Native vs. override serializer (different serializers):** Switching `qwen35-0.8b` to `qwen38-27b` changes the prompt bytes fed to the model (retaining historical `<think>\n\n</think>\n\n`), so it is **not** claimed to be behaviorally identical to `qwen35-0.8b`'s native serializer. For **`Qwen3.8-27B`**, `qwen38-27b` **is** its native validated GGUF serializer (`--thinking off` used in bounded quick-start & deterministic validation; `--thinking on` remains available if reasoning traces are desired and sufficient `max_tokens`/`context` are allocated).

## 4. Conditions Requiring Full Replay

Even with a prefix-stable serializer, the engine cleanly falls back to full replay (or invalidates cache) whenever exact numerical equivalence requires it:
1. Initial request (`empty-state`) or `--reuse off` (`reuse-disabled`).
2. Edited earlier user/assistant message, edited system prompt, shortened conversation, regenerated response, or switching to another conversation (`prefix-mismatch`).
3. Multi-token `stop` string truncation that stripped bytes inside an already-committed token (`prefix-mismatch`).
4. Identical repeat of a previously finished `>1`-token generation where committed `arch-context-used > np` (`prefix-mismatch`, because SSM/KV state cannot roll back committed tokens).
5. Mid-stream TCP cancellation or engine exception (`state-invalidated` via `fb-invalidate`).
