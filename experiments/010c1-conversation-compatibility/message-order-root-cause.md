# 010C.1 — Message-Order Failure Root Cause (`"system/developer must be leading"`)

## 1. Reported Symptom & Pre-Fix Reproduction

When editing a message and clicking **Continue** in SillyTavern (`v1.19.1`) against FORTHBrain (`15bcc5a0b33c2812c3b1ad00d7dd47bfa702a1b8`), POST `/v1/chat/completions` failed with HTTP `400`:

```json
{
  "error": {
    "message": "chat: system/developer message must be leading",
    "type": "invalid_request_error",
    "param": null,
    "code": "engine_error"
  }
}
```

The identical failure occurred whenever an Author's Note or contextual system reminder was placed after a user/assistant turn (`authors_note_interspersed` in `editing-workflow-validation.json`).

---

## 2. How SillyTavern Constructs These Requests

Inspection of `/Users/<user>/dev/SillyTavern/public/scripts/openai.js` (`v1.19.1`, read-only) shows why non-leading `system` messages are normal in ordinary chat workflows:

1. **Continue after editing (`openai.js` lines 111, 907–927, 1087–1091):**
   - With SillyTavern's default `continue_prefill: false`, clicking **Continue** creates a `continueNudge` collection containing the last message followed by:
     ```json
     {
       "role": "system",
       "content": "[Continue your last message without repeating its original content.]"
     }
     ```
     and appends it at the end of the `messages` array (`chatCompletion.add(continueMessageCollection, -1)`).
2. **In-Chat Injections / Author's Note / Depth Prompts (`openai.js` lines 846–871, 1397–1486):**
   - In-chat `system` or `user`/`assistant` injections (Author's Note at depth `N`, World Info, extension prompts, memory summaries) are spliced directly into the chat history array at the configured depth rather than hoisted to index `0`.
3. **Group Nudges & Post-History Instructions (`openai.js` lines 900–903, 1082–1085, 1485–1513):**
   - `squash_system_messages` defaults to `false` (`openai.js` line 497), so SillyTavern routinely sends multiple leading `system` messages (card main prompt, World Info, character description, personality, scenario, persona, examples) as well as trailing/interspersed `system` messages.

---

## 3. Layer-by-Layer Origin in FORTHBrain

Tracing a `POST /v1/chat/completions` request through FORTHBrain before our fix:

| Layer | File / Lines | Behavior Before Fix | Origin? |
|---|---|---|---|
| **API request validation** | `tools/server/api.fs` (`api-add-msg`, `733–799`) | Maps `"system"` and `"developer"` to role `2`, `"user"` to `0`, `"assistant"` to `1`, and calls `chat-add` in exact message order. | **No** (passes messages faithfully in order). |
| **Shared conversation representation** | `src/chat-session.fs` (`chat-add`, `154–172`) | `role 2 = if chat-turn-count @ 0<> if s" chat: system/developer message must be leading" exception throw then ...` — unconditionally rejected any `role = 2` after any turn! Also capped leading system messages at `1024` bytes (`CHAT-SYS-CAP`) and `8` blocks (`CHAT-MAX-SYS-MESSAGES`). | **Yes — primary failure site** (`"chat: system/developer message must be leading"`). |
| **Qwen text serializer** | `src/qwen-chat.fs` (`qchat-add`, `120–136`) | Duplicated the same guard (`"qchat: system/developer message must be leading"`) and `1024`-byte `QCHAT-SYS-CAP` cap. | **Yes — secondary failure site** (reachable via `chat/qwen38-27b.fs`). |
| **Model-specific template adapters** | `chat/smollm2.fs`, `chat/qwen38-27b.fs`, `chat/qwen35-0.8b.fs` | `smollm2.fs` and `qwen35-0.8b.fs` assumed every turn in `chat-turns` was either `0` (`user`) or `1` (`assistant`), with `if ... user else assistant then` — an interspersed `role = 2` turn would have been misformatted as `assistant` if `chat-session.fs` hadn't thrown first! | **Yes — latent serialization bug** once `chat-session.fs` allowed `role = 2` turns. |
| **Native GGUF Jinja templates** | `chat/templates/*.txt` | `smollm2.txt` natively formats interspersed `system` messages in-place. `qwen38-27b.txt` (lines 109–110) and `qwen35-0.8b.txt` (lines 83–86) both execute `raise_exception('System message must be at the beginning.')` on non-leading `system`/`developer` messages. | **Model-template restriction** (tokenizer/model ChatML supports `<|im_start|>system\n...\n<|im_end|>\n` anywhere, but upstream HuggingFace/Unsloth Jinja templates forbid it). |

---

## 4. Design Correction

1. **Shared conversation representation (`src/chat-session.fs`)**:
   - Replaced fixed `1024`-byte / `8`-slot leading system buffers with dynamically grown heap buffers (`chat-sys-buf`, `chat-sys-msg-off`, `chat-sys-msg-n`) freed on `chat-init` (`chat-sys-free`), while preserving `chat-clear` semantics and `chat-sys-len`.
   - Updated `chat-add`: `role = 2` *before* any user/assistant turn (`chat-turn-count @ 0=`) appends to the leading system block; `role = 2` *after* any turn is stored in-place in `chat-turn-recs` in exact chronological position.
2. **Model-specific serializers (`chat/smollm2.fs`, `src/qwen-chat.fs`, `chat/qwen38-27b.fs`, `chat/qwen35-0.8b.fs`)**:
   - Removed the `1024`-byte `QCHAT-SYS-CAP` cap in `src/qwen-chat.fs` and released `qchat-sys-buf` in `qchat-init` and `chat-qwen38-27b-build`.
   - Emitted interspersed `role = 2` turns in-place as native ChatML `<|im_start|>system\n<content><|im_end|>\n` blocks (trimmed on Qwen, verbatim on SmolLM2) rather than relocating them to the top or discarding them.
   - Preserved 100% byte-for-byte identity with the GGUF Jinja templates on all leading-system conversations, and preserved `qwen35-0.8b`'s genuine template guards (at most 1 leading system message, at least 1 user message, no `</think>` in assistant history).
