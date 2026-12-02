# Chat Session Contract (Experiment 009G.1)

Implementation: `src/chat-session.fs` plus serializer packages under `chat/`.
Nothing in this capability depends on CLI, tokenizer, neural execution, or model
weights. Applications may load `src/chat-session.fs` directly.

## Session state

| Word | Contract |
|---|---|
| `chat-init` | Clear turns, system prompt, and settings; apply the selected serializer's defaults. |
| `chat-clear` | Clear turns only. |
| `chat-system!` | `( a n -- )` replace all system prompts with one raw prompt. |
| `chat-system$` | `( -- a n )` merged system buffer, for compatibility/display. |
| `chat-system-set?` | `( -- flag )` whether any system prompt was supplied. |
| `chat-system-count` | `( -- n )` number of leading system/developer messages. |
| `chat-system-turn$` | `( i -- a n )` one recorded leading system message. |
| `chat-add` | `( role a n -- )`, `0=user`, `1=assistant`, `2=system/developer`. System/developer must be leading; message boundaries and raw bytes are retained. |
| `chat-pop` | `( -- )` remove the last user/assistant turn. |
| `chat-turns` | `( -- n )` |
| `chat-turn-role` | `( i -- role )`, `-1` when out of range. |
| `chat-turn$` | `( i -- a n )`, a single space when out of range. |

Serializers receive raw session bytes. Each serializer applies the trimming or
merging rules of its own exact template.

## Serializer selection

| Word | Contract |
|---|---|
| `chat-select-template` | `( a n -- changed? )` select from exact `tokenizer.chat_template` bytes. |
| `chat-select-id` | `( a n -- changed? )` select by catalog id (tools/tests). |
| `chat-active-id` | `( -- a n )` selected id, or `none`. |
| `chat-build` | `( dst max -- len )` serialize. Throws when no serializer is selected or the destination is too small. |

Serializer packages assume `src/chat-session.fs` is already loaded; the session is
their loader. They are not standalone programs and do not import CLI code.

Selection reads `chat/catalog.txt` (data only):

```text
id|template|bytes|fnv1a32|source
```

The requested bytes are accepted only if the length matches **and** the archived
template file is byte-for-byte identical. The FNV-1a 32 value is a lookup
accelerator, never the identity test. Only then is the matching `source` loaded
with `included`. Unselected serializer source is never executed or registered.
A one-byte corruption or truncation is rejected.

## Capabilities and settings

Capability ids:

| Id | Constant | Meaning |
|---|---|---|
| 0 | `CHAT-CAP-DEFAULT-SYSTEM` | Serializer supplies a built-in default system prompt. |
| 1 | `CHAT-CAP-THINKING` | `enable_thinking` supported. |
| 2 | `CHAT-CAP-EFFORT` | `reasoning_effort` supported. |
| 3 | `CHAT-CAP-PRESERVE` | `preserve_thinking` supported. |

Setting ids:

| Id | Constant | Values |
|---|---|---|
| 0 | `CHAT-SET-THINKING` | `0`/`1` |
| 1 | `CHAT-SET-EFFORT` | `0=xhigh`, `1=medium`, `2=low` |
| 2 | `CHAT-SET-PRESERVE` | `0`/`1` |

| Word | Contract |
|---|---|
| `chat-setting!` | `( value id -- )`; rejects unknown ids, unsupported settings, and invalid values with an exception. |
| `chat-setting@` | `( id -- value )` |
| `chat-setting-supported?` | `( id -- flag )` |
| `chat-capability?` | `( cap-id -- flag )` |

Selected serializer support:

| Serializer | Default system | Thinking | Effort | Preserve |
|---|---|---|---|---|
| `smollm2` | yes | no | no | no |
| `qwen35-0.8b` | no | yes (default off) | no | no |
| `qwen38-27b` | no | yes (default on) | yes (default xhigh) | yes (default on) |

## Serializer registration

A serializer package implements and registers one build word and one init word:

```forth
: my-build ( dst max -- len ) ... chat-out-begin ... chat-out-len@ ;
: my-init  ( -- ) ... chat-setting! / chat-system! ... ;

s" my-id"  ' my-build  ' my-init  settings-mask  caps-mask  chat-register
```

Output helpers: `chat-out-begin`, `chat-out!`, `chat-out-nl`, `chat-out-len@`.
Trimming helpers: `chat-trim$`, `chat-rtrim$`, `chat-trim`.

## Explicitly unsupported

- General Jinja evaluation or template interpretation.
- Tools, tool calls, and tool responses.
- Image/video/vision content.
- Assistant reasoning-content history. The 0.8B serializer rejects assistant
  text containing `</think>` rather than silently reformatting it.
- A 0.8B conversation with no user message, or with more than one leading system
  message (the template raises in both cases).
- SmolLM2 and Qwen 27B multiple leading system messages are supported; each
  serializer applies its own template rules (SmolLM2 raw, Qwen 27B trims and
  merges).

## Independence

`tests/chat-session-009g1.fs` loads only `src/chat-session.fs`, selects each
serializer, and confirms `cli-main` and `fb-open` are absent. Serializer sources
are formatting packages; they can be reused by a future API server or embedded
application without importing CLI code.
