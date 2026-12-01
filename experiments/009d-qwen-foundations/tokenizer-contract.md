# Tokenizer Contract (Experiment 009D)

Implementation:
- shared BPE/tokenizer machinery: `src/tokenizer.fs`
- SmolLM2 pre-tokenizer: retained in `src/tokenizer.fs`
- Qwen35 pre-tokenizer: `src/tokenizer-qwen35.fs`, loaded on demand
- selection: `tok-init` reads `tokenizer.ggml.model` and `tokenizer.ggml.pre`

## Selection

The tokenizer accepts only the verified configuration:

```text
tokenizer.ggml.model = gpt2
tokenizer.ggml.pre   = smollm  -> SmolLM2 path
tokenizer.ggml.pre   = qwen35  -> load src/tokenizer-qwen35.fs and select it
```

The Qwen module is not loaded for a SmolLM2 Brain. `tok-pre-mode` records the
selected pre-tokenizer (`0` SmolLM2, `1` Qwen35).

## Shared BPE

The existing GPT-2 byte tables, merge engine, vocabulary hash tables, special-token
partitioning, and streaming UTF-8 decoder are reused. The open-addressing tables were
raised to `2^20` entries because Qwen35 has 248,320 vocabulary entries and 247,587
merges; the previous `2^17` table would saturate and loop indefinitely.

## Qwen35 pre-tokenizer

Verified against `build/pinned-ggml-source/src/llama-vocab.cpp` and the pinned
tokenizer reference:

```text
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
| [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
| \p{N}
|  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
| \s*[\r\n]+
| \s+(?!\S)
| \s+
```

The Forth implementation adds a Unicode Mark (`M`) range table to
`src/unicode-cats.fs`, handles the optional `\r\n` prefix/suffix cases, and preserves
the regex's trailing-whitespace split (`\s+(?!\S)` can leave one space for the next
word prefix).

## EOG / control tokens

- BOS/EOS/unknown/padding IDs are read from GGUF metadata.
- Qwen35 EOS is `248046` (`<im_end>`), BOS `248044`, padding `248055`.
- `tok-eog?` treats the metadata EOS as EOG for Qwen35; it does **not** apply the
  SmolLM2 special IDs `0` and `4` to Qwen. SmolLM2 behavior is unchanged.
- 27 Qwen control tokens are indexed (within the 64-entry special-token table).

## Verification cases

Exact token IDs and `tok-decode(...false)` bytes matched the pinned
`llama-capture-tok-gen --encode` for:

- English and punctuation;
- multiple spaces, tabs, LF/CRLF;
- English contractions;
- Chinese and Japanese;
- combining marks (`e + U+0301`, stacked marks);
- emoji, skin-tone emoji, ZWJ family, regional-indicator flag;
- source code and JSON;
- 1000-character repeated input;
- ChatML special-token text.

No visual-only comparison was used. See `tokenizer-correctness-results.json`.

## Known limits

- The tokenizer is still one modular capability, not a fully package-registered
  capability: selection is metadata-driven and the Qwen pre-tokenizer is lazy, but
  the shared BPE core remains in `src/tokenizer.fs`.
- A different Qwen template/model may use a different `tokenizer.ggml.pre` or chat
  template. Do not infer compatibility from the `qwen35` architecture alone.
