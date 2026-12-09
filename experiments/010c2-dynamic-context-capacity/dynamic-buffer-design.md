# 010C.2 — Dynamic Text, Formatting, and Token Buffers

## 1. Tokenizer Pre-Tokenization Buffers (`src/tokenizer.fs`, `src/tokenizer-qwen35.fs`)

- **Problem:** `16384 constant TOK-MAX-INPUT` previously sized four static arrays (`pt-cp`, `pt-off`, `pt-end`, `pt-fl`, `13` bytes/byte of input = `208 KiB`) directly in Gforth's dictionary, rejecting any prompt `> 16 KiB` (~`4,000–4,600` tokens on Qwen/ChatML).
- **Design:**
  - `4096 constant TOK-PT-INIT-CAP` (initial byte capacity allocated in `tok-init`).
  - `1048576 constant TOK-MAX-INPUT` (`1 MiB` explicit resource ceiling, matching HTTP request limit `HTTP-MAX-BODY`).
  - `tok-pt-cap` holds the live allocated byte capacity (`0` when freed).
  - `tok-pt-ensure ( need -- )` validates `need <= TOK-MAX-INPUT` (`"tok: input exceeds TOK-MAX-INPUT"`), grows `cap` geometrically by doubling (`2*`, clamped to `TOK-MAX-INPUT`), allocates all four replacement buffers (`cells` for `pt-cp`/`pt-off`/`pt-end`, bytes for `pt-fl`) BEFORE freeing old buffers so any OOM leaves previous valid pointers intact, and updates `tok-mem-bytes` accurately (`13 * cap` delta).
  - `tok-pt-free` releases all four buffers idempotently (called in `tok-free` and re-initialization), returning `tok-pt-cap` and `tok-mem-usage` to `0`.
  - Both `src/tokenizer.fs` and `src/tokenizer-qwen35.fs` share `tok-pt-ensure`.
- **Verification (`tests/dynamic-context-010c2.fs`):** Encoded `65,536`-byte mixed UTF-8 + special-token (`<|im_start|>`, `<|im_end|>`) text (`>5,000` tokens), verified `tok-pt-cap` grew dynamically `>= 65536`, verified exact 65,536-byte decode roundtrip (`compare == 0`), verified rejection of `TOK-MAX-INPUT + 1` cleanly via `catch`, verified `tok-free` leaves `tok-pt-cap == 0` and `tok-mem-usage == 0`, and checked `depth`/`fdepth` balance.

## 2. Server Content Buffer (`tools/server/api.fs`)

- **Problem:** JSON array-formatted message parts (`[{"type":"text","text":"..."}]`) copied text into static `Create qc-content 16384 allot`, throwing `"server: message content too long"` on large SillyTavern character cards (>16 KiB).
- **Design:** Converted `qc-content` to `Create qc-content sbuf allot` (`qc-content sbuf-init`), using `sbuf-reset` per message and `sbuf-append` per text part (`qc-content @ qc-content sbuf-len`). Freed alongside `gq-out` in `api-shutdown`.
- **Verification (`test_dynamic_context_010c2.test_02`):** Submitted an array-formatted `system` character card `> 18 KiB` (`18.5 KiB`) plus `3.6 KiB` user turn (`5,095` prompt tokens total) over HTTP; processed without truncation or error.

## 3. Cached Generation Chat Formatting & CLI ID Buffers (`src/generate-cached.fs`, `tools/cli/cli.fs`, `forthbrain.fs`)

- **`generate-chat-sys-cached` (`src/generate-cached.fs`):** Removed `cgen-fmt-buf` (`GEN-FMT-CAP = 16384`) from `cgen-alloc`/`cgen-free`/`cgen-total-scratch-bytes` and switched to per-call dynamic allocation `su + uu + 512` (512-byte headroom covers `smollm2-default-system` + ChatML tags when `su = 0`, verified by `test_kv_cache`), paired with `catch` cleanup and dynamic `pbuf` (`arch-context-capacity cells`) cleanup on error.
- **`fb-generate-text` (`forthbrain.fs`):** Reduced transient per-call token buffer from `fb-model-context cells` (`2 MiB` on 262K Qwen models) to `tu 16 + cells` with `catch` cleanup.
- **`tools/cli/cli.fs`:** Replaced static `4096 cells` `cli-ids` / `cli-last-prompt` arrays with `cli-ensure-id-bufs` / `cli-free-id-bufs` dynamically sized to `max(cli-context-cap, 4096)` cells and released in `cli-unload`.
