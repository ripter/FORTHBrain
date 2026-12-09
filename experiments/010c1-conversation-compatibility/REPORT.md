# FORTHBrain 010C.1 — Real-World SillyTavern Conversation Compatibility

**Starting Commit:** `15bcc5a0b33c2812c3b1ad00d7dd47bfa702a1b8`
**Model Track:** Gemini 4 (authorized under `AGENTS.md`)
**Target Models Verified:** `Qwen3.5-0.8B`, `SmolLM2-135M`, and bounded `Qwen3.8-27B`
**SillyTavern Target:** Isolated SillyTavern `v1.19.1` (`/Users/<user>/dev/SillyTavern`, unmodified)

---

## 1. Executive Summary

This assignment diagnosed and resolved the real-world conversation compatibility failure encountered when editing a message and clicking **Continue** in SillyTavern against FORTHBrain (`"chat: system/developer message must be leading"`), added opt-in privacy-preserving per-request prompt-processing diagnostics (`--log-stats`), and completed a bounded source-level readiness assessment for `> 4096`-token contexts.

All required editing, continuation, regeneration, deletion, Author's Note, and contextual-injection workflows now pass across streaming and non-streaming requests, with exact bitwise complete-logit equivalence (`max_abs_diff = 0.0`) verified against fresh direct-engine execution on both `Qwen3.5-0.8B` and `Qwen3.8-27B`.

---

## 2. Root Cause & Corrected Behavior

- **Root cause (`message-order-root-cause.md`):**
  1. SillyTavern (`public/scripts/openai.js`, default `continue_prefill: false`) appends `{role: "system", content: "[Continue your last message without repeating its original content.]"}` after the edited assistant message, and likewise splices in-chat Author's Notes, depth prompts, and group nudges after user/assistant turns.
  2. `src/chat-session.fs` (`chat-add`, line 158) threw `"chat: system/developer message must be leading"` whenever `role = 2` arrived after `chat-turn-count > 0`, and `src/qwen-chat.fs` (`qchat-add`, line 123) duplicated the same check. Both also imposed fixed `1024`-byte / `8`-message caps on leading system prompts.
  3. `chat/smollm2.fs` and `chat/qwen35-0.8b.fs` additionally assumed turn roles were binary (`0` vs `1`) inside `chat-turns`, which would have misformatted interspersed `system`/`developer` turns as `assistant`.
- **Corrected behavior:**
  - `src/chat-session.fs` now stores leading `role = 2` messages in dynamically grown, offset-indexed heap buffers (`chat-sys-buf`, `chat-sys-msg-off`, `chat-sys-msg-n`, freed in `chat-init`), removing the 1 KiB / 8-message ceiling, and records non-leading `role = 2` messages in-place in `chat-turn-recs` in exact chronological order.
  - `src/qwen-chat.fs` removes `QCHAT-SYS-CAP = 1024` via dynamic `qchat-sys-buf` (freed in `qchat-init` and `chat/qwen38-27b.fs`), and `chat/smollm2.fs`, `src/qwen-chat.fs`, and `chat/qwen35-0.8b.fs` emit interspersed `role = 2` turns in-place as native ChatML `<|im_start|>system\n...<|im_end|>\n` blocks without relocating or dropping instructions.
  - All leading-only serializations remain 100% byte-for-byte identical to their GGUF Jinja templates, and `qwen35-0.8b` preserves its explicit template diagnostics (`>1` leading system, missing user message, `</think>` in assistant history). See [`serializer-compatibility.md`](serializer-compatibility.md).

---

## 3. Validation Summary

- **Editing & SillyTavern Workflows ([`editing-workflow-validation.json`](editing-workflow-validation.json)):**
  - `Qwen3.5-0.8B` (`--chat-serializer qwen38-27b`): verified >1.2 KiB multi-block synthetic cards, growing multi-turn reuse (`replayed=false`, `reused_tokens=386`), editing earlier user/assistant/latest messages (`replayed=true`, `replay_reason="prefix-mismatch"`), deleting messages, deterministic regeneration, streaming & non-streaming Continue after edited assistant (plus greeting-only Continue), tail contextual system-reminder prefix reuse (`replayed=false`, `reused_tokens=408`), and mid-history Author's Note replay.
  - Isolated SillyTavern `v1.19.1`: verified `/api/backends/chat-completions/status` discovery and `/api/backends/chat-completions/generate` across non-streaming Turn 1, streaming Continue-after-edit (`10` SSE deltas), and streaming Author's Note (`4` SSE deltas).
  - Bounded `Qwen3.8-27B` (`workers=10`, `batch=8`, `context=512`, `thinking=off`, `preserve=on`): verified >1.2 KiB 3-block leading card, growing Turn 2 reuse (`330` reused tokens, `4.5 s` prefill), streaming Continue after edited assistant (`replayed=true`, `replay_reason="prefix-mismatch"`, reply `"3, 4."`), and Turn 4 contextual reminder append reuse (`362` reused tokens, `5.4 s` prefill).
- **Complete-Logit Numerical Equivalence ([`numerical-equivalence-results.json`](numerical-equivalence-results.json)):**
  - `Qwen3.5-0.8B`: `append_ctx`, `edit_continue`, and `mid_an_inject` all match fresh direct-engine FP32 logits (`993,280` bytes) bit-for-bit (`max_abs_diff = 0.0`, identical token IDs).
  - `Qwen3.8-27B`: `edit_continue` (`replayed=1`, `prefix-mismatch`) and `append_ctx` (`replayed=0`, `reused=60`, `new=27`) both match fresh direct-engine FP32 logits bit-for-bit (`max_abs_diff = 0.0`, SHA-256 `747675de...` and `023f13bd...`).
- **Prompt-Processing Diagnostics ([`prompt-processing-diagnostics.md`](prompt-processing-diagnostics.md)):**
  - Added `--log-stats` / `FORTHBRAIN_LOG_STATS` in `tools/server/api.fs` and documented it in `docs/sillytavern.md`. Emits one `[stats]` line per request with `prompt`, `reused`, `new`, `batch`, `prefill_ms`, `prompt_tps`, `ttft_ms`, `gen`, `gen_tps`, `replay`, `ctx` — never logging prompt or card text (verified via canary checks).
- **Larger-Context Readiness ([`larger-context-readiness.md`](larger-context-readiness.md)):**
  - Identified `--context 16384` rejection in `tools/server/api.fs:149-150`, `tools/cli/cli.fs:638-639`, `src/generate-cached.fs:119,154-156`, and `src/kv-cache.fs:203`, plus the critical hidden `TOK-MAX-INPUT = 16384` byte cap in `src/tokenizer.fs` / `src/tokenizer-qwen35.fs` (~4,200 tokens max), `GEN-FMT-CAP = 16384`, `qc-content = 16384`, and `q35-kv-reset` full-buffer zeroing (~2.00 GiB KV at 16K on 27B). Concluded larger contexts require tokenizer/per-arch/reset updates, not merely raising a constant.
- **Focused Regression ([`focused-regression-results.json`](focused-regression-results.json)):**
  - **73/73 tests passed** across 15 modules (`27/27` existing 010B server tests, `4/4` new `test_server_compat_010c1`, and `42/42` engine serialization/usability/pool/incremental/batched/lifecycle tests).

---

## 4. Archive Integrity

Recorded in [`archive-integrity.json`](archive-integrity.json):
- `2,232` historical tracked files under `experiments/` match their `15bcc5a0b33c2812c3b1ad00d7dd47bfa702a1b8` git blobs byte-for-byte.
- R002 worktree `/Users/<user>/dev/.worktrees/FORTHBrain/r002` remains clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- `/Users/<user>/dev/SillyTavern` remains clean (`sillytavern_repo_clean: true`).
- Protected recovery drafts `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` remain untracked and byte-identical.
- `owned_pids_remaining: 0`.
