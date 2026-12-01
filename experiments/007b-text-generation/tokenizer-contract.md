# Experiment 007B — Tokenizer & Incremental Decoder Contract (`src/tokenizer.fs`, `src/unicode-cats.fs`)

## 1. Verified Reference Tokenizer Configuration (`SmolLM2-135M-Instruct-Q4_0.gguf`)

Verified against GGUF metadata and pinned `llama.cpp` (`fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, `src/llama-vocab.cpp`, `src/unicode.cpp`):

| Property | GGUF Key / Source | Verified Value |
|---|---|---|
| Tokenizer model | `tokenizer.ggml.model` | `"gpt2"` (byte-level BPE) |
| Pre-tokenizer | `tokenizer.ggml.pre` | `"smollm"` (`LLAMA_VOCAB_PRE_TYPE_SMOLLM`) |
| Vocabulary size | `tokenizer.ggml.tokens` | `49,152` (`49,135` normal `type=1`, `17` control `type=3`, IDs `0..16`) |
| Merge table | `tokenizer.ggml.merges` | `48,900` `"left right"` entries (0-based priority rank; leftmost tie-break) |
| Normalization | `llama-vocab.cpp` | None (raw UTF-8 bytes preserved; no NFKC/NFD/lowercase) |
| Automatic BOS/EOS/space | `add_bos_token`, `add_space_prefix` | All `false` |
| Special token IDs | `bos / eos / unk / pad` | `1` (`<\|im_start\|>`), `2` (`<\|im_end\|>`), `0` (`<\|endoftext\|>`), `2` |
| Control tokens (`type=3`) | `id = 0..16` | `<\|endoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<repo_name>`, `<reponame>`, `<file_sep>`, `<filename>`, `<gh_stars>`, `<issue_start>`, `<issue_comment>`, `<issue_closed>`, `<jupyter_start>`, `<jupyter_text>`, `<jupyter_code>`, `<jupyter_output>`, `<jupyter_script>`, `<empty_output>` |
| End-of-generation (EOG) | `llama_vocab_is_eog` | `0` (`<\|endoftext\|>`), `2` (`<\|im_end\|>`), `4` (`<reponame>`) |
| Unsupported tokenizers | `tok-init` | Explicitly rejected with Forth exception if `model != "gpt2"` or `pre != "smollm"` |

## 2. Exact Two-Pass Pre-Tokenizer & Unicode Classification

Implemented 100% in pure Forth with zero external regex or Unicode library dependencies:
- **`src/unicode-cats.fs`**: compact sorted range table (`2,133` packed 32-bit entries = `8.5 KiB`) generated from the standard Unicode Character Database covering all `0x0000..0x10FFFF` codepoints (`UC-NUM` = `\p{N}`, `UC-LET` = `\p{L}`, `UC-WS` = 25 Unicode `White_Space` codepoints, `UC-DEF` = assigned `!= Cn`), queried via `O(log N)` binary search `ucp-flags` + ASCII fast path.
- **Pass 1 (`\p{N}`)**: isolates every Unicode number codepoint into its own 1-codepoint fragment (explaining why `" 2"` splits into `" "` + `"2"`).
- **Pass 2 (GPT-2 state machine)**: matches `'s|'t|'m|'d|'re|'ve|'ll`, ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`, `\s+(?!\S)`, `\s+`.
- **Byte encoding**: maps raw UTF-8 bytes of each pre-token word via the exact 256-entry GPT-2 printable-range bijection (`0x21..0x7E`, `0xA1..0xAC`, `0xAE..0xFF`, others → `U+0100..U+0143`), then iteratively merges the minimum-rank adjacent pair (leftmost tie-break) using zero-copy FNV-1a open-addressing hash tables (`131,072` slots each; `3.10 MB` total index memory; `4.27 ms` init).

## 3. Public Interface, Ownership & Limits

| Word | Stack Effect | Contract |
|---|---|---|
| `tok-init` / `tok-free` | `( -- )` | Build/free hash indexes pointing directly into mmap'd Brain strings (`tok-bound-map` detects stale Brain mappings). |
| `tok-encode` | `( txt-a txt-u out-ids max-ids parse-sp? add-sp? -- n-toks )` | Bounded by `TOK-MAX-INPUT = 16,384` bytes, `TOK-MAX-WORD = 4,096` bytes. Rejects oversized inputs or output buffer overflow. |
| `tok-decode-piece-bytes` | `( tid dst max-len render-sp? -- nbytes )` | Inverse-maps GPT-2 codepoints to raw bytes; control tokens emit literal bytes only if `render-sp?` is true. Rejects invalid IDs. |
| `tok-decode` | `( ids n dst max-len render-sp? -- nbytes )` | Decodes complete sequence into raw UTF-8 bytes. |
| `tok-stream-reset` / `tok-stream-push` / `tok-stream-flush` | `( -- )`, `( tid render-sp? -- )`, `( -- )` | Buffers trailing incomplete 1–3 byte UTF-8 prefixes across generated token boundaries; emits complete valid UTF-8 via `Defer tok-emit-fn` (default `' type`) and resynchronizes invalid sequences with `U+FFFD` (`EF BF BD`). |
| `chat-format-smollm2` | `( sys-a sys-u user-a user-u add-gen? dst max-len -- out-len )` | Minimal SmolLM2 chat formatter matching verified GGUF `tokenizer.chat_template` (injecting SmolLM2's default system prompt when `sys-u = 0`). |
