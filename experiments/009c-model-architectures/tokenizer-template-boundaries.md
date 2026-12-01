# Tokenizer and Chat-Template Boundaries (Experiment 009C)

## Current responsibilities

| Layer | Location | Responsibility |
|---|---|---|
| Application conversation | `tools/cli/smollm2-chat.fs` | Ordered user/assistant turns, system prompt, CLI history limits. |
| Chat serialization | `src/tokenizer.fs` (`chat-put*`, `chat-format-smollm2`) | Verified SmolLM2 `<|im_start|>`/`<im_end|>` byte layout. |
| Tokenizer implementation | `src/tokenizer.fs` | GPT-2 BPE tables, SmolLM2 two-pass pre-tokenizer, special-token partitioning, decoding/streaming. |
| Architecture execution | `architectures/smollm2/` | Neural computation and persistent state. |

The chat formatter is **not CLI code**. It can be called by any application that
loads the tokenizer. The CLI module owns only conversation policy and presentation.

## Boundary problems still present

- The tokenizer is currently validated only for `tokenizer.ggml.model=gpt2` and
  `tokenizer.ggml.pre=smollm`. It rejects other pre-tokenizers instead of selecting
  a compatible implementation.
- The SmolLM2 template is compiled into `src/tokenizer.fs`; no generic structured
  chat-message type or template package exists.
- `generate-chat*` functions are named for the reference architecture even though
  they are convenience wrappers around the generic cached loop.

## Required split for Qwen

The Qwen3.8 GGUF records:

```text
tokenizer.ggml.model = gpt2
tokenizer.ggml.pre   = qwen35
```

The pinned llama.cpp reference uses a Qwen35 pre-tokenizer regex with
`\p{L}\p{M}` letter/mark classes, isolated digits, CR/LF handling, and no
`clean_spaces` behavior. It also uses a much larger vocabulary (248,320 tokens)
and a 10 KB Jinja chat template with system/developer merging, tools, reasoning
markers, image/video placeholders, and a generation-prompt `think` prefix.

A future tokenizer package should provide:

1. a reusable GPT-2 BPE core;
2. selectable pre-tokenizer implementations (`smollm`, `qwen35`);
3. exact special-token tables;
4. a model-specific template serializer exposing structured roles;
5. tokenizer/template conformance tests against pinned token IDs.

This experiment does not implement that split; it records the boundary and keeps
the existing verified SmolLM2 behavior unchanged.

## Rules going forward

- Do not reuse SmolLM2 tokenization for Qwen merely because both use GPT-2 BPE.
- Do not put model templates in CLI history code.
- Keep application conversation state independent of architecture execution.
- Treat tokenizer metadata like architecture metadata: discover, validate, then
  load only the compatible implementation.
