# Qwen Chat Serialization Contract (Experiment 009D)

Implementation: `src/qwen-chat.fs`.

This is the text-only subset of the `tokenizer.chat_template` embedded in the actual
Qwen3.8-27B-UD-Q8_K_XL Brain. It is reusable by the CLI, a future server, and
independent applications; no CLI dependency is present.

## API

| Word | Contract |
|---|---|
| `qchat-init` | Clear turns/system and restore defaults: thinking on, preserve thinking on, effort xhigh. |
| `qchat-system!` | Set/replace the system prompt (trimmed). |
| `qchat-add` | `( role a n -- )`, role `0=user`, `1=assistant`, `2=system/developer`. System/developer must be leading and is merged with newline. |
| `qchat-turns` | `( -- n )` |
| `qchat-enable-thinking!` | `( flag -- )` |
| `qchat-preserve-thinking!` | `( flag -- )` |
| `qchat-reasoning-effort!` | `( n -- )`, `0=xhigh`, `1=medium`, `2=low`. `high` is not a separate value; the reference maps it to xhigh. |
| `qchat-build` | `( dst max -- len )` serialize system + history + assistant generation prompt. |

## Supported text semantics

- Leading system/developer messages merged with `\n`, trimmed.
- User and assistant turns, trimmed.
- Generation prompt always appended: `<|im_start|>assistant\n`.
- `enable_thinking=false`: closed ` thinking\n\n response\n\n` block.
- `enable_thinking=true`, effort xhigh/low: matching reasoning instruction in the
  system block; assistant prompt opens ` thinking\n`.
- `enable_thinking=true`, effort medium: no reasoning instruction; assistant prompt
  opens ` thinking\n`.
- `preserve_thinking=true` (default): historical assistant turns include a closed
  ` thinking\n\n response\n\n` block. `false` omits it.
- Exact special-token boundaries: `<|im_start|>`, `<|im_end|>`.

## Explicitly unsupported

- Jinja evaluation.
- Tool definitions and tool-call execution.
- Image/video content and vision placeholders.
- Assistant reasoning-content history beyond an empty preserved block.
- Per-model template variation: the serializer matches the 27B target template. A
  different Brain must provide/select its own validated template. For example the
  Qwen3.5-0.8B GGUF publishes a different, smaller template.

## Verification

Eight text cases were rendered both by the Forth serializer and by Jinja2 using the
exact GGUF template extracted from the target Brain:

- system + user with thinking off;
- user only, thinking off;
- xhigh, medium, low reasoning effort;
- multi-turn with preserve thinking on/off;
- multiple system messages;
- leading/trailing whitespace trimming;
- Chinese text.

All eight matched byte-for-byte. See `chat-template-results.json`.

The `qwen-chat-template.txt` in this experiment is the corrected complete extraction
from the target GGUF. The earlier 009C extraction was truncated by its Forth dump;
the historical 009C archive is left unchanged.
