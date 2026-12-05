# FORTHBrain — Experiment 009I.4D.1: Conversation History and Streaming Usability

## 1. Executive Summary & Metadata

- **Starting commit:** `fee3357ca0063775954ed61b0c6280b2b3edb26f`
- **Final commit:** recorded in the commit wrapping this archive; see `regression-results.json` and the final Git report.
- **Hardware:** Apple M3 Max (`14` CPU cores: `10` Performance + `4` Efficiency), `128 GB` unified memory, macOS `26.x` (`arm64`)
- **Models:**
  - Comprehensive development/validation Brain: `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`SHA-256: 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
  - Real interactive smoke Brain: `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`SHA-256: af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
  - Existing regression Brain: `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`
- **Agent model:** DeepSeek V4.1 Flash 1017 (`openrouter/deepseek/deepseek-v4.1-flash-1017`). No Claude or Anthropic model/subagent was used.
- **Duration:** approximately one hour wall-clock, including `27.61 min` for the broad repository run.
- **Scope:** Conversation storage, CLI generation limits/feedback, bounded UTF-8 termination handling. No numerical kernels, model architecture execution, numerical contracts, backends, performance optimizations, tokenizer redesign, terminal redesign, summarization, compaction, persistence, or recurrent-state rollback were changed.

### Key outcomes

1. **Conversation history is dynamic:** fixed 16-turn metadata and 4096-byte per-message storage were replaced by growable metadata plus exact-size message allocations. The CLI's separate eight-exchange precheck was removed. A 24-turn (12-exchange) small-Qwen test and a 120 KB / 24-turn serialization test pass; `/new`, `/unload`, and exit release all turn allocations.
2. **Interactive default generation is practical:** CLI default `/max-tokens` is now `512` (engine defaults unchanged). The effective turn limit is clamped to remaining context capacity, and `/stats` distinguishes `stop=eog`, `stop=max_tokens`, and `stop=context_capacity`.
3. **UTF-8 replacement character root cause identified:** the incremental decoder already buffered split multibyte sequences correctly. The observed `U+FFFD` came from the generation-termination path calling `tok-stream-flush`, which intentionally emits a replacement character for an incomplete pending prefix. Generation now calls `tok-stream-finish`, which drops only an incomplete valid UTF-8 tail at termination. Token IDs and model output are untouched; genuinely invalid bytes still resynchronize with `U+FFFD`.
4. **Validation:** comprehensive small-Qwen coverage passed, the real 27B CLI smoke completed ten short exchanges (20 turns, all incremental after the first), focused regressions passed `47/47`, and broad discovery passed `262/262` (`0` failures, `0` errors, `0` skips; up from `258/258`). See Section 5 and the structured JSON files.

---

## 2. Root Causes

### 2.1 Artificial conversation limit

Before this experiment:

- `src/chat-session.fs` stored exactly `CHAT-MAX-TURNS = 16` turns, each in a fixed `CHAT-TURN-CAP = 4096` byte slot.
- The CLI refused any request when `chat-turns + 2 > 16`, producing `chat history full: /new` after eight user/assistant exchanges.
- The Qwen3.8 serializer adapter copied the same turns into a second fixed `QCHAT-MAX-TURNS = 16` / `QCHAT-TURN-CAP = 4096` store.
- The streamed assistant accumulator was also fixed at 4096 bytes, which became a practical risk once the default generation limit rose.

The prompt was only about 394 tokens because the message-count limit, not the 2048-token context capacity, stopped the conversation first.

### 2.2 Restrictive interactive generation limit

`tools/cli/cli.fs` initialized `cli-max-tokens` to `32` and advertised that default in `/help` and the README. The engine itself had no 32-token default; the restriction was purely in the interactive application layer.

### 2.3 UTF-8 replacement character

The tokenizer's incremental stream decoder (`tok-stream-push`) correctly buffers incomplete 1–3 byte prefixes across token pieces. Diagnostic token pieces for the fixture included `F09F`, `9A`, `80`, `E280`, `8D`, etc., and reconstructing them through `tok-stream-push` produced exactly the same bytes as full `tok-decode`.

The defect was at termination: `tok-stream-flush` emitted `U+FFFD` (`EF BF BD`) for a still-incomplete but otherwise valid multibyte prefix. If generation stopped exactly after such a piece, the streamed response showed a replacement character immediately after an emoji or other multibyte text. The tokenizer output and token IDs were sound; this was a generation-termination policy issue.

---

## 3. Implementation Changes

### 3.1 Dynamic conversation storage (`src/chat-session.fs`, `src/qwen-chat.fs`)

- Turn metadata is a growable array of `(role, byte-length, text-address)` records; capacity starts at 8 and doubles (or grows to the requested count).
- Each user/assistant message is allocated at its exact byte length. There is no fixed per-message cap.
- Growth copies the old metadata before freeing it. A failed allocation throws before the turn count changes; existing metadata, message text, and serialized prefixes remain valid.
- `chat-pop` frees only the popped turn. `chat-clear`/`chat-init` free every turn and the metadata array, resetting capacity to zero.
- Added `chat-turn-capacity`, `chat-history-bytes`, and `chat-build-alloc`. The CLI builds prompts in an allocated buffer sized from the complete current conversation and frees it after tokenization.
- Remaining system/developer storage is explicitly bounded: one merged 1 KiB compatibility buffer and at most 8 leading system messages.
- The Qwen3.8 adapter now treats `qchat` as a transient formatting view, clears it after every build (including on error), and always reads from the dynamic generic session.

### 3.2 Interactive CLI (`tools/cli/cli.fs`)

- Default `max_tokens` changed from `32` to `512`; `/help`, `/max-tokens`, README, and the public CLI test were updated.
- Removed the `chat history full` precheck. The complete history is always serialized.
- Prompt tokenization uses a temporary byte-sized ID buffer, so an over-capacity conversation is reported as context exhaustion rather than tokenizer buffer overflow.
- The requested generation limit is clamped to `capacity - prompt_tokens + 1`. Explicit `/max-tokens` remains an upper bound.
- Context rejection reports actual counts, e.g. `context exhausted: prompt=20 tokens, capacity=16 tokens; /new or reduce conversation history`. The rejected user turn is popped; existing history and neural state are unchanged.
- `/stats` adds `stop=eog`, `stop=max_tokens`, or `stop=context_capacity`.
- The streamed assistant accumulator is dynamically grown and freed on reset/unload/exit.

### 3.3 UTF-8 termination (`src/tokenizer.fs`, `src/generate*.fs`)

- Added `tok-stream-finish`: at generation termination, a pending incomplete but valid UTF-8 prefix is discarded rather than rendered as `U+FFFD`.
- `generate.fs` and `generate-cached.fs` now call `tok-stream-finish` instead of `tok-stream-flush`.
- Historical `tok-stream-flush` behavior remains available for direct tokenizer diagnostics; invalid bytes still emit `U+FFFD` and resynchronize.
- Complete split sequences are buffered and emitted exactly once. Generated token IDs, sampler state, and model sequence contents are unchanged.

---

## 4. UTF-8 Investigation Detail

`tests/utf8-streaming-009i4d1.fs` tokenizes `Hello 世界! 😀🚀 Family: 👨‍👩‍👧‍👦` with the small Qwen tokenizer and prints every token piece. Representative pieces:

```text
TOKEN=4  PIECE_HEX=20F09F9880
TOKEN=5  PIECE_HEX=F09F
TOKEN=6  PIECE_HEX=9A
TOKEN=7  PIECE_HEX=80
TOKEN=10 PIECE_HEX=20F09F91
TOKEN=11 PIECE_HEX=A8
TOKEN=12 PIECE_HEX=E280
TOKEN=13 PIECE_HEX=8D
```

`STREAM_HEX` and `FULL_HEX` are byte-identical to the full UTF-8 fixture. Termination cases:

- `F0 9F 98` + `tok-stream-finish` -> empty output (incomplete emoji tail dropped).
- `F0 9F 98 80` + `tok-stream-finish` -> `F0 9F 98 80` (exactly one emoji).
- Invalid byte `80` + `OK` -> `EF BF BD 4F 4B` (`U+FFFDOK`).

This identifies the original replacement character as an incomplete multibyte sequence emitted by the old termination flush, not tokenizer corruption or terminal rendering.

---

## 5. Validation

All commands use the small Qwen Brain unless noted. Detailed logs are under `evidence/`.

| Area | Result |
|---|---|
| Dynamic history: 24 turns, 120 KB text, metadata growth, prefix stability | Pass (`009I4D1_DYNAMIC_HISTORY_OK`) |
| Allocation failure leaves history/serialization unchanged | Pass (`ALLOC_FAILURE_SAFE=1`) |
| Clear/release metadata and message allocations | Pass (`CLEAR_RELEASES=1`) |
| Qwen3.8 transient formatter releases its copies | Pass (`QWEN38_TRANSIENT_RELEASED=1`) |
| 12 small-Qwen exchanges (24 turns) beyond previous limit | Pass (`LONG_TURNS=24`) |
| Exact-prefix reuse and only-suffix prefill on every turn after first | Pass |
| Batched prefill after history growth, no fallback | Pass |
| Synthetic over-capacity request rejected with context/cache preserved | Pass (`EXHAUSTION_SAFE=1`) |
| `/new` reset and empty-state replay | Pass (`RESET_OK=1`) |
| Model unload/reload and empty-state replay | Pass (`RELOAD_OK=1`) |
| Explicit 3-token generation limit | Pass (`EXPLICIT_LIMIT_3_OK=1`) |
| UTF-8 split token pieces and exact stream/full equality | Pass |
| Incomplete UTF-8 at termination and invalid-byte resync | Pass |
| CLI default 512, ten exchanges without history-full, stop labels | Pass |
| CLI context exhaustion + recovery | Pass |
| Existing focused suites: chat sessions, Qwen foundations, incremental, batched prefill, public engine | Pass (`47/47`) |
| Broad repository regression | Pass (`262/262`, `0` skips, `1656.693 s`) |
| Real Qwen3.8-27B interactive smoke, >8 exchanges | Pass: `10` exchanges / `20` turns, all incremental after first, final prompt `187` tokens, `168` reused / `19` new, cache valid |

### 5.1 New tests

- `tests/dynamic-history-009i4d1.fs`
- `tests/conversation-reuse-009i4d1.fs`
- `tests/utf8-streaming-009i4d1.fs`
- `tests/test_conversation_usability_009i4d1.py`

### 5.2 Exact-prefix and batching evidence

The 0.8B long-conversation script uses the Qwen3.8 serializer with the 0.8B Brain, greedy decoding, batch size 8, and 12 short exchanges. After the first turn it requires `fb-last-full-replay? = false`, `fb-last-reused-tokens = previous context used`, `fb-last-new-prompt-tokens = suffix`, `fb-last-effective-batch > 1`, and no batch fallback on every turn.

### 5.3 Real 27B interactive smoke

`Qwen3.8-27B-UD-Q8_K_XL.gguf` was loaded through the opt-in CLI path, with greedy sampling, thinking off, and `/max-tokens 1`. Ten short exchanges were completed. Every turn after the first reported `replay=incremental`; the final `/context` showed:

```text
context_used=187  capacity=2048  turns=20  max_tokens=1  cache_valid=1  state_reuse=1  batch_size=1
```

Each generation stopped on the explicit one-token limit (`stop=max_tokens`) and the raw transcript is in `evidence/27b-smoke.txt`.

---

## 6. Remaining Limits and Non-Goals

- **System/developer prompt:** 1 KiB merged buffer, at most 8 leading system messages. Ordinary user/assistant turns are unbounded except by memory and context.
- **Tokenizer input call:** `TOK-MAX-INPUT` remains 16384 bytes per `tok-encode` call (and pre-token words remain bounded by `TOK-MAX-WORD`). This is an existing tokenizer contract; it was not redesigned. Conversations can grow beyond this, but a single serialized prompt over that limit is rejected clearly rather than truncated.
- **Context capacity:** still 1–4096 tokens; generation is clamped to remaining capacity. Prompt-too-large requests are rejected with counts and leave state valid.
- **Serializer build bound:** `chat-build-alloc` sizes buffers from exact stored text plus 256 bytes per turn and 4096 bytes headroom, sufficient for all registered text serializers. This is an output-buffer estimate, not a message limit.
- **UTF-8 termination:** an incomplete valid sequence at generation termination is omitted from displayed text. The generated token IDs remain in the engine sequence; if that partial character is not in the stored assistant text, the next turn may correctly fall back to a full prefix replay rather than treating invalid text as history.
- **No** summarization, automatic compaction, persistent conversation storage, recurrent-state rollback, tokenizer redesign, terminal redesign, numerical-kernel change, architecture execution change, backend change, or performance optimization was implemented.

---

## 7. Reproduction

```sh
cd /Users/<user>/dev/FORTHBrain

# Fast dynamic-history and UTF-8 tests (small model used by UTF-8 fixture)
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast tests/dynamic-history-009i4d1.fs
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast tests/utf8-streaming-009i4d1.fs

# Long small-Qwen conversation (reuse, batching, context, reset, reload)
FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast tests/conversation-reuse-009i4d1.fs

# New focused Python tests
FORTHBRAIN_LIBDIR="$PWD/build" python3 -m unittest tests.test_conversation_usability_009i4d1 -v

# Broad regression
PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH" \
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-009" OPENBLAS_NUM_THREADS=1 \
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

---

## 8. Git and Archive Integrity

- Starting HEAD matched the expected commit exactly.
- The two pre-existing untracked recovery drafts were not modified:
  - `tests/qwen27b-exec-009i2b.fs`
  - `tests/qwen27b-generate-009i2b.fs`
- Historical experiment archives were verified byte-for-byte against the starting commit; see `archive-integrity.json`.
- Work was committed locally only; nothing was pushed.
