# Experiment 009G.1 — Model-Independent Chat Sessions

**Starting commit:** `352da5cf16bbedb0fe2825dc9d7e5b9084e80de9`  
**Scope:** reusable chat-session state, exact template selection, independently
loadable serializers for SmolLM2, Qwen3.5-0.8B, and Qwen3.8-27B, and CLI
integration. No Qwen neural execution.

**Result: complete.** All three template identities were independently verified
from the actual GGUF files. 19/19 supported serialization cases match Jinja2
rendering of the exact templates byte-for-byte. Unsupported settings are
rejected. Unselected serializers are not loaded.

## Template identity

An independent pure-Python GGUF parser (`tests/gguf_ref.py`) read
`tokenizer.chat_template` directly from each Brain. The 32-bit values reported by
the earlier investigation were reproduced exactly, and a full SHA-256 digest plus
exact byte comparison were added because a 32-bit fingerprint alone is not an
identity test.

| Model | Template bytes | FNV-1a 32 | SHA-256 |
|---|---:|---|---|
| SmolLM2-135M-Instruct-Q4_0 | 368 | `0x09739d7a` | `872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788` |
| Qwen3.5-0.8B-UD-Q8_K_XL | 7816 | `0x84b954b8` | `7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67` |
| Qwen3.8-27B-UD-Q8_K_XL | 9993 | `0x41e4534d` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |

Exact copies are archived as `chat/templates/{smollm2,qwen35-0.8b,qwen38-27b}.txt`.
See `template-identity-results.json`.

## Implementation

`src/chat-session.fs` is a model-independent capability: structured raw turns, a
system prompt, generation settings, capability queries, and exact-byte serializer
selection. It imports no CLI, tokenizer, or neural-execution code.

`chat/catalog.txt` is declarative data. Selection checks the requested length and
FNV-1a 32 value as an accelerator, then requires exact byte equality with the
archived template before loading the matching source with `included`. A one-byte
corruption or truncation is rejected, so the fingerprint is never sufficient by
itself.

Serializers:

- `chat/smollm2.fs` — verified ChatML behaviour and built-in default system.
- `chat/qwen35-0.8b.fs` — the distinct 0.8B template; `enable_thinking` only.
- `chat/qwen38-27b.fs` — adapter around the Experiment 009D validated
  `src/qwen-chat.fs`; thinking, reasoning effort, and preserve-thinking.

The CLI now reads `fb-chat-template` from the open Brain, selects a serializer
through the session interface, and contains no model-specific formatting code.
SmolLM2 CLI output and multi-turn behaviour are unchanged.

A real stack bug in `qchat-system!` (it consumed the length before `move` and then
underflowed on `!`) was found while attaching the 27B adapter and fixed. The
serializer cases below exercise that path.

## Verification

`serializer-correctness-results.json` records 19 supported cases rendered both by
the Forth serializers and by Jinja2 from the exact GGUF template:

- SmolLM2: default system, multiple leading system messages, multi-turn,
  whitespace preservation.
- Qwen3.5-0.8B: thinking on/off, system, historical vs trailing assistant
  behaviour, trimming.
- Qwen3.8-27B: merged system messages, thinking off, xhigh/medium/low effort,
  preserve-thinking on/off, multi-turn, trimming.

Capability queries and rejection are exercised in the same fixture. SmolLM2
rejects thinking; 0.8B rejects effort and preserve-thinking; 27B rejects invalid
effort and thinking values. The 0.8B serializer rejects a no-user conversation
and assistant reasoning-history text.

`tests/chat-session-009g1.fs` loads only `src/chat-session.fs` and confirms that
`cli-main` and `fb-open` are absent, that the Qwen 27B serializer word does not
exist before selection, and that selecting the 0.8B serializer does not load the
27B one.

## Regressions

- New focused session/serializer suite: **8/8 passed** in 0.26 s
  (`evidence/chat-session-tests.log`).
- Experiment 009D accepted set plus the new suite: **78/78 passed** in 232.9 s
  (`evidence/regression-tests.log`; the exact 70 accepted test IDs are archived in
  `accepted-regression-tests.txt`).
- No numerical tolerance or numerical source file was changed.
- `tests.test_public_engine_009b` (16/16) and `tests.test_qwen_foundations_009d`
  (7/7) pass with the final CLI and serializer integration.

- Optional broad `unittest discover` sweep: 123 tests in 420.5 s; **118 passed,
  5 failed** (`evidence/full-discover.log`). All five failures are pre-existing at
  the starting commit and were reproduced in a clean detached worktree
  (`evidence/baseline-*.log`):
  `test_gguf_loader.test_04` (`pool-busy` undefined), three
  `test_interactive_gemv` tests (`matvec-info` and related words undefined), and
  `test_transformer_block.test_03` (`matvec-parallel-on` undefined). None of these
  tests is in the Experiment 009D accepted set, and none touches chat code.

## Historical archives

All **472** experiment files tracked at the starting commit are byte-identical to
that commit (`git hash-object` per path). The aggregate manifest is
`c1ca86a3a3563af97e47b35fb59dbb08466b8c2017f809a5dd5b779d63a43ce7`; the new
`experiments/009g1-chat-sessions/` tree is additive only.

## Known limitations

- Qwen neural execution was not implemented or attempted. Qwen serialization is
  text-only and was tested independently of inference.
- General Jinja, tools/tool calls, image/video content, and assistant
  reasoning-content history are unsupported and rejected rather than guessed.
- The CLI uses one system prompt. The reusable session does retain multiple
  leading system messages: SmolLM2 emits them raw as separate system blocks,
  Qwen3.8-27B trims and merges them, and Qwen3.5-0.8B rejects more than one
  because its template raises.
- Selection requires the archived template files under `chat/templates/`. The
  catalog paths assume the repository root is the working directory, matching the
  existing architecture and tokenizer loaders.
- The 0.8B template does not support `reasoning_effort` or `preserve_thinking`;
  attempts are explicitly rejected.
- No performance claim is made. This experiment adds no numerical kernels.

## Model used

DeepSeek V4.1 Flash 1017 (OpenRouter). No Claude or Anthropic model was used.

## Reproduction

From the repository root:

```sh
# 1. Independently extract identities and compare Jinja2 with the Forth serializers.
python3 experiments/009g1-chat-sessions/tools/collect_evidence.py

# 2. Focused session/serializer tests.
python3 -m unittest -v tests.test_chat_sessions_009g1

# 3. The Experiment 009D accepted set plus the new suite (78 tests).
python3 -m unittest -v \
  $(cat experiments/009g1-chat-sessions/accepted-regression-tests.txt) \
  tests.test_chat_sessions_009g1

# 4. CLI smoke check (SmolLM2).
printf '/load\n/max-tokens 1\nHello\n/quit\n' | gforth cli.fs
```

The Qwen templates are read from the existing local files:

```text
/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
```

No model was downloaded for this experiment, and nothing was pushed or published.
