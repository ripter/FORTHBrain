# 010B.3 — Stateless Request Semantics and Persistent Neural State Reuse Design

## 1. Review of Existing Reuse Architecture (`tools/server/api.fs` & Engine)

`server.fs` is a logically stateless HTTP API server backed by a single persistent sequential neural-state slot inside the FORTHBrain engine (`src/generate-cached.fs` and active `architectures/*/arch.fs`):

1. **Message Serialization (`api-chat-impl` -> `chat-init` -> `api-apply-serializer-settings` -> `api-msgs-chat` -> `chat-build-alloc`)**:
   - Clients send their complete conversation `messages` on every `POST /v1/chat/completions`. No server-side conversation history or session identifier exists or is required.
   - Leading `system`/`developer` messages, alternating `user`/`assistant` messages, and server thinking settings are serialized into the model's canonical prompt format before tokenization.
2. **Tokenization (`fb-tokenize`)**:
   - The serialized prompt string is tokenized into `ids[0..np-1]`. Zero-token prompts return HTTP `400 bad_request`; `np > fb-context-capacity` returns pre-generation HTTP `400 context_length_exceeded`.
3. **Capacity Limit Clamping**:
   - Before prefill, `cp-max-tokens` is clamped to `max(0, fb-context-capacity - np + 1)` so `np + max(0, maxn - 1) <= fb-context-capacity` holds (`np` tokens prefilled; decode step `0` samples from prefill logits without advancing `context_used`, and steps `1..maxn-1` each commit one token).
4. **Compatible Prefix Identification (`cgen-check-reuse`)**:
   - Calls into `cgen-from-tokens-incremental` (`fb-generate-tokens-incremental`) without duplicating any prefix logic in `tools/server/`.
   - Reuses committed state `arch-context-history[0..L-1]` (`L == arch-context-used`) **only when**:
     1. `cgen-reuse-on` is enabled (`--reuse on`, default),
     2. `arch-cache-valid?` is true,
     3. `arch-context-pos0 == 0`,
     4. `L == arch-context-used > 0`,
     5. `on-layer-done` hook XT is unchanged,
     6. `L <= np` and `init-ids[0..L-1] == arch-context-history[0..L-1]`, and
     7. If `L == np` (0 suffix tokens), `cgen-logits-valid?` confirms valid saved logits (`brain-gen-id`, length `L`, and unchanged `op-lm-head`).
   - Otherwise, `cgen-check-reuse` falls back to `arch-reset` + full prefill of `init-ids[0..np-1]` and records one of: `reuse-disabled`, `state-invalidated`, `nonzero-pos0`, `empty-state`, `hook-changed`, `prefix-mismatch`, or `logits-unavailable`.
5. **State Retention & Pending vs. Committed Token Boundaries**:
   - On completion:
     - **`GEN-STOP-EOG`**: The EOG token is sampled from `cgen-logits-buf` (never fed into `arch-step`), `cgen-pending-tok = -1`, `arch-context-used = np + (ng - 1)`.
     - **`GEN-STOP-MAX` (`finish_reason: "length"`)** or **single-token `GEN-STOP-USER` (`stop` string matching at the last token)**: All preceding tokens `out[0..ng-2]` were stepped into KV/SSM state (`arch-context-used = np + ng - 1`), while the final generated token `out[ng-1]` stays uncommitted in `cgen-pending-tok` (never stepped unless continued).
     - When a client sends the next turn containing the complete visible assistant text, either:
       - the serialized token sequence starts with all `L` committed tokens (`L <= np`, e.g., EOG finish, `max_tokens` finish, or single-token stop stripped cleanly at the uncommitted `pending` token) -> **`replayed=false`, `reused_tokens=L`**, or
       - a multi-token stop sequence trimmed inside an already-committed token -> token divergence at index `< L` -> **`prefix-mismatch` full replay (`replayed=true, reused_tokens=0`)**.
6. **Cancellation and Error Safety**:
   - Client TCP disconnect mid-stream (`gq-transport-dead @` in `gq-emit` / `gq-token-hook`) causes `api-chat-impl` to call **`fb-invalidate`** after decode exits cleanly, preventing partial/aborted rollout state from ever being reused (`replay_reason = "state-invalidated"`).
   - Exceptions inside `arch-prefill` or `(cgen-decode-loop)` trigger `arch-invalidate` in `(cgen-run-prefill)` / `(cgen-run-decode)`.
   - Pre-prefill HTTP/JSON/validation/capacity rejections (`400`/`404`) happen before touching engine state and **preserve** existing valid cached state cleanly.

## 2. Qwen3.5-0.8B Template Finding (Native vs. Prefix-Preserving Serialization)

- Under the exact GGUF chat template for Qwen3.5-0.8B (`chat/templates/qwen35-0.8b.txt`, `chat/qwen35-0.8b.fs`), assistant turns are formatted with `<think>\n\n</think>\n\n` **only when `i > lastu`** (no later user message exists).
- Consequently:
  - Identical repeated `max_tokens=1` requests (`L == np`) reuse `100%` of the prompt (`new_prompt_tokens = 0`).
  - Appending an assistant message with no subsequent user message (`i > lastu`) reuses the exact prefix.
  - Sending Turn 2 (`[U1, A1, U2]`) strips `<think>\n\n</think>\n\n` from `A1`, creating an intentional token divergence before `A1`. Because Qwen3.5 has hybrid Gated DeltaNet SSM recurrent layers that cannot be rolled back without state snapshots, `cgen-check-reuse` detects `prefix-mismatch` and replays cleanly.
- Meanwhile, `smollm2` (`chat/smollm2.fs`) and Qwen3.5/3.8 with prefix-preserving serialization (`chat/qwen38-27b.fs`, `qwen38-27b --thinking off --preserve on`) keep historical tokens invariant across turns, yielding `69.4%–71.6%` prompt computation reduction over 5 turns while preserving bit-exact logits (`0.0` max abs diff against fresh direct-engine execution).

## 3. Targeted Corrections Implemented in `010B.3`

All changes are confined to `tools/server/` (`src/`, `chat/`, `forthbrain.fs`, `architectures/`, and `backends/` are unmodified):

1. **`tools/server/signal.fs` — Relative & `~/...` `XDG_CACHE_HOME` Normalization (`(fb-ensure-abs-libcc-dir)`)**:
   - On cold relative `XDG_CACHE_HOME`, Gforth's `libtool --mode=link -rpath <dir>` failed when compiling `fb-server-sig` because `-rpath` requires an absolute path.
   - `(fb-ensure-abs-libcc-dir)` normalizes `c-lib libcc-named-dir` using `get-dir` (or `$HOME` for `~/`), ensures a trailing `/`, creates the directory, updates `>libcc-named-dir`, and adds `<abs>/.libs/` to `libcc-path` before `(fb-load-sig-lib)`.
2. **`tools/server/api.fs` — Four Surgical Fixes**:
   - **`api-apply-strict` stack underflow fix**: Added `dup ... drop` around `find-name 0=` checks for `forthbrain-use-r002-strict` and `forthbrain-parallel-r002-strict`.
   - **Bare trailing `--strict` flag parsing fix**: Handled end-of-argv in `cfg-arg-name` when `next-arg` returns `0` length so trailing `--strict` sets `1 cfg-strict !` without throwing `"server: missing option value"`.
   - **Factored `gq-put-xfb-obj`**: Unified `"x_fb"` emission for both non-streaming JSON (`gq-respond-json`) and streaming usage chunks (`gq-sse-usage-chunk`, emitted only when `stream_options.include_usage: true`), adding `context_used`, `prefill_us`, `decode_us`, `ttft_us`, and `total_us`.
   - **Serializer selection diagnostic & health visibility**: Added optional `FORTHBRAIN_CHAT_SERIALIZER` environment override in `api-apply-chat-template` (defaulting to exact GGUF `fb-chat-template` matching when unset) and added `"chat_serializer"` (`chat-active-id`) to `GET /health`.
