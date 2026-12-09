# 010C.2.R — Dynamic Buffer Verification

Independent verification of the 010C.2 dynamic tokenizer, formatting, chat and
server-content allocations at commit
`9034adb6d423b924353e60c30b7811d1bd31f496`.

Reproduced by `evidence/dynamic-buffer-probe.fs`
(Qwen3.5-0.8B, log `evidence/log-dynamic-buffer-probe.txt`). All input is
synthetic.

## 1. Result summary

| group | property | result |
|---|---|---|
| D1 | 20 000-byte multibyte UTF-8 + ChatML special tokens encode/decode round-trip | PASS |
| D2 | repeated growth and reuse (4 000 → 20 000 → 65 536 → 100 000 → 4 000 bytes) | PASS |
| D3 | rejected input (> `TOK-MAX-INPUT`) followed by valid input | PASS |
| D4 | remaining fixed per-word limit behavior | PASS (see finding) |
| D5 | normal unloading and replacement (`tok-free` / `tok-init` / reopen) | PASS |
| D6 | large leading instructions (12 × 2000 B) + interspersed turns, no truncation | PASS |
| D7 | `fb-generate-text` and `generate-chat-sys-cached` over 16 KiB | PASS |

## 2. Inputs exceeding the previous 16 KiB limit

* **D1** — 20 000 bytes of mixed ASCII + CJK (`Hello 世界! `) with
  `<|im_start|>user` at offset 0 and `<|im_end|>` at the tail:
  `5 713` tokens (byte length 20 000 > token count, as expected for multibyte
  text); `tok-pt-cap` grew from `4096` to `32768`;
  `tok-decode` returned exactly 20 000 bytes and `compare` against the input
  was `0` — **no truncation**.
* **D2** — capacity trajectory `4096 → 32768 → 65536 → 131072`, and after a
  subsequent 4 000-byte encode the capacity was **retained** at `131072`
  (no shrink) and the smaller round-trip was still byte-exact. Growth is
  geometric doubling clamped to `TOK-MAX-INPUT`, and reuse never reallocates
  downward.
* **D7** — `fb-generate-text` over a 20 000-byte text and
  `generate-chat-sys-cached` over a 20 000-byte system + 4 000-byte user
  prompt both generated successfully at capacity 8192.

## 3. Byte lengths versus token counts

Verified explicitly:

* `tok-encode` returns a **token** count (`5 713`) while the input is measured
  in **bytes** (`20 000`); `tok-decode` returns a **byte** length.
* `tok-pt-ensure` is sized by input **bytes** (`need = len`) because the
  pre-tokenizer indexes codepoints, and codepoints ≤ bytes for valid UTF-8, so
  byte-sized scratch is sufficient.
* `fb-generate-text` allocates `tu + 16` **cells** for token IDs. Because
  byte-level BPE emits at most one token per input byte (plus optional
  BOS/EOS), `tu + 16` is sufficient; `enc-emit` bounds-checks against
  `enc-out-max` and throws `"tok: output token buffer overflow"` rather than
  overflowing if the bound were ever exceeded.
* `chat-build-bound` is a **byte** bound
  (`history-bytes + (turns + system-count + 4) × 256 + 4096`), and
  `chat-out!` / `chat-out-nl` bounds-check every write against
  `chat-out-max`.

## 4. Ownership and failure paths

Reviewed and, where reachable, exercised:

* `tok-pt-ensure` allocates all four replacement buffers **before** freeing the
  old ones; a failure in any of the four `allocate` calls frees only the newly
  allocated buffers and rethrows, leaving `pt-cp`/`pt-off`/`pt-end`/`pt-fl`,
  `tok-pt-cap` and `tok-mem-bytes` unchanged. **D3** confirms a rejected
  (> 1 MiB) encode leaves the tokenizer usable and the next valid encode is
  byte-exact.
* `tok-pt-free` is idempotent and returns `tok-pt-cap` and `tok-mem-usage` to
  `0` (**D5**).
* `chat-sys-grow-bytes` / `chat-sys-grow-msgs` / `qchat-sys-grow` allocate the
  replacement before freeing the previous buffer and preserve contents on
  throw; `chat-sys-free` / `qchat-sys-free` release everything.
* `chat-build-alloc` frees its buffer before re-throwing a serializer
  rejection, so a failed build leaves conversation state untouched (**D6**
  confirms `chat-turns` is unchanged after a rejected build).
* `generate-chat-sys-cached` frees `fbuf` on every path and `pbuf` on the
  encode-failure path.
* `sbuf-ensure` (`tools/server/json.fs`) allocates the replacement before
  freeing the old block and leaves `sbuf-a`/`sbuf-cap`/`sbuf-len` untouched if
  `allocate` throws, so a failed growth preserves the buffer.
* `qc-add-content` guards `u 0<=` before `sbuf-append`, so a negative length
  cannot reach the unsigned `u<=` comparison in `sbuf-ensure`.

## 5. No silent truncation

Every reviewed write path bounds-checks and throws rather than truncating:

* `chat-out!` / `chat-out-nl` → `"chat: output buffer overflow"` /
  `"qchat: output buffer overflow"`. **D6** deliberately built into a buffer
  10 bytes shorter than the produced length and confirmed the rejection
  (`qchat: output buffer overflow`) and that conversation state survived.
* `enc-emit` → `"tok: output token buffer overflow"`.
* `tok-decode-piece-bytes` → `"tok: decode buffer overflow"`.
* `tok-bpe-word` → `"tok: pre-token word exceeds TOK-MAX-WORD"`.

## 6. Finding — remaining fixed per-word limit (non-blocking, not a truncation)

`TOK-MAX-WORD = 4096` (`src/tokenizer.fs`) still caps a **single pre-token
word** at 4096 byte-encoded symbols. Verified in **D4**: a 5 000-byte
whitespace-free run is rejected with

```
tok: pre-token word exceeds TOK-MAX-WORD
```

and the tokenizer remains fully usable afterwards (a 2 000-byte word encodes and
decodes byte-exactly).

Assessment:

* This is **not** a silent truncation — it is an explicit, accurate rejection
  with a recoverable state.
* It is, however, a remaining fixed-size limit that is **not listed** in
  `experiments/010c2-dynamic-context-capacity/context-restriction-inventory.md`
  (which itemizes `TOK-MAX-INPUT`, `GEN-FMT-CAP`, `qc-content`,
  `CGEN-MAX-CONTEXT`, `CHAT-SYS-CAP`, `QCHAT-SYS-CAP` and the CLI arrays, but
  not `TOK-MAX-WORD`).
* Practical impact: long-context input containing a single unbroken run longer
  than 4096 bytes (a long URL, a base64 blob, minified JSON without
  whitespace, a long identifier) is rejected even when the requested context
  capacity would accommodate it. Ordinary prose, ChatML, and whitespace-separated
  text are unaffected.

This is recorded as an **observation**, not a defect: no capacity ceiling was
increased during this review, and the behavior is safe (accurate error,
recoverable state, no truncation, no memory unsafety).

## 7. Other fixed-size surfaces reviewed and found adequate

* `HTTP-MAX-BODY = 1048576` matches `TOK-MAX-INPUT = 1048576` — an intentional,
  documented resource bound.
* `cli-msg 32768 allot` in `tools/cli/cli.fs` is retained deliberately for the
  009B byte-compatibility test; interactive turns use `chat-build-alloc`.
* `Q35-MAX-CACHED-LAYERS = 128` is a per-layer tensor-ID cache bounded by the
  architecture's layer count, not by context length.
* `ARCH-MAX-PREFILL-BATCH = 32` batch arenas are `O(1)` in context length.
* `q35-scores` is `cap × 4` bytes and is indexed only up to `nvalid ≤ cap`.

## 8. Conclusion

The dynamic tokenizer, formatting, chat and server-content allocations behave
correctly for representative inputs well beyond the previous 16 KiB limit,
including multibyte UTF-8, ChatML special tokens, large leading instructions,
repeated growth and reuse, rejected-then-valid input, and unloading/replacement.
Allocation and ownership semantics remain correct on the reviewed failure
paths. No supported long-context input is silently truncated. One remaining
fixed per-word limit (`TOK-MAX-WORD`) rejects — but does not truncate —
whitespace-free runs longer than 4096 bytes, and is not listed in the 010C.2
restriction inventory.
