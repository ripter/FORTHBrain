# Experiment 007B — Independent Tokenizer & Chat-Template Reference Methodology

## 1. Independent Reference Driver (`reference/llama-capture-tok-gen.c`)

Compiled `build/llama-capture-tok-gen` against unmodified isolated pinned `libllama.dylib` (commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, `SmolLM2-135M-Instruct-Q4_0.gguf` SHA256 `bcc3af28...`). Provides four independent verification modes:

1. **`--encode <model> <add_special> <parse_special> <input_file>`**: invokes `llama_tokenize` and prints exact token IDs plus hex-encoded bytes from `llama_token_to_piece` for both `special = 0` and `special = 1`.
2. **`--decode <model> <special> <id0 ...>`**: decodes arbitrary token ID sequences independently of encoding.
3. **`--chat <model> <sys_file|-> <user_file> <add_assistant>`**: invokes `llama_chat_apply_template` and `llama_tokenize` (`parse_special = true`).
4. **`--gen <model> <threads> <max_new> <uncached:0|1> <logits_dir|-> <tok0 ...>`**: runs pinned `llama.cpp` greedy generation (CPU-only, `type_k = type_v = F32`, `flash_attn_type = DISABLED`) and optionally dumps per-step FP32 logits for teacher-forced comparisons.

## 2. Independent Verification Rules

- **Never rely on round-trip agreement alone**: every one of the 24 deterministic fixtures is checked independently on (a) exact token ID list vs `llama_tokenize`, (b) decoded byte sequence (`special = 0`) vs `llama_token_to_piece(..., false)`, and (c) decoded byte sequence (`special = 1`) vs `llama_token_to_piece(..., true)`.
- **Zero mismatches permitted**: all 24 fixtures (`empty`, `english_simple`, `leading_trailing_ws`, `multiple_spaces`, `tabs_and_newlines`, `punctuation`, `contractions`, `numbers`, `forth_code`, `python_code`, `json_payload`, `accented_latin`, `chinese`, `japanese`, `emoji_and_zwj`, `combining_marks`, `mixed_language`, `long_repeated`, `special_literal_unparsed`, `special_parsed`, `special_parsed_add_special`, `control_tokens_all`, `byte_boundaries_low_high`, `unicode_digits_non_ascii`) achieved **24/24 bit-exact agreement** (`tokenizer-correctness-results.json`).
- **Incremental UTF-8 streaming**: tested explicitly with multi-byte emoji + CJK (`"🚀世界!"`, split across multiple 1–2 byte BPE tokens) AND adversarial invalid UTF-8 bytes (`$80` lone continuation, truncated `$e4` at EOF), confirming exact `U+FFFD` emission without corrupting adjacent valid characters.
- **Chat template discrepancy documented**: GGUF `tokenizer.chat_template` explicitly prepends `<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n` when no system message is supplied (`37` tokens on `"What is the capital of France?"`), matching Hugging Face Jinja rendering, whereas `llama.cpp`'s C helper `llama_chat_apply_template` uses a built-in ChatML fallback that omits the default system turn unless supplied explicitly (`16` tokens). Both explicit and default modes match bit-for-bit (`chat-format-results.json`).
