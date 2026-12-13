# Chat template identity data

These files are exact copies of the `tokenizer.chat_template` metadata string
from the referenced GGUF files. They are data, not executable source. Do not
edit, reformat, or add a trailing newline: `src/chat-session.fs` uses exact byte
comparison to establish template identity.

| File | Bytes | FNV-1a 32 | SHA-256 |
|---|---:|---|---|
| `smollm2.txt` | 368 | `0x09739d7a` | `872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788` |
| `qwen35-0.8b.txt` | 7816 | `0x84b954b8` | `7f0e529032c25183bcd66c7f238da2d377f43be754a94e2725a58c4e16d2ed67` |
| `qwen38-27b.txt` | 9993 | `0x41e4534d` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |

Sources:

- `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (SmolLM2, Apache-2.0)
- `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (Qwen3.5-0.8B, Apache-2.0; resolved via `FORTHBRAIN_QWEN35_08B` or `FORTHBRAIN_MODELS_DIR`)
- `Qwen3.8-27B-UD-Q8_K_XL.gguf` (Qwen3.8-27B; resolved via `FORTHBRAIN_QWEN38_27B` or `FORTHBRAIN_MODELS_DIR`)

The template text remains under the license of its source model. It is included
here only as the minimal identity/verification data required to select a
serializer without a general template interpreter.
