# UTF-8 Streaming Investigation (009I.4D.1)

## Question

Where did the replacement character observed after an emoji in a streamed response originate?

Candidates considered:

1. Tokenizer encoding/decoding.
2. Token-by-token UTF-8 streaming.
3. Incomplete multibyte sequence at the generation limit.
4. Terminal rendering.
5. Other state/decoding defect.

## Evidence

The small Qwen tokenizer was driven token-by-token through `tok-stream-push`. Token pieces were printed in hex, and the streamed bytes were compared with full `fb-decode` output for the same token IDs.

Fixture: `Hello 世界! 😀🚀 Family: 👨‍👩‍👧‍👦`

Representative pieces:

```text
TOKEN=4  PIECE_HEX=20F09F9880
TOKEN=5  PIECE_HEX=F09F
TOKEN=6  PIECE_HEX=9A
TOKEN=7  PIECE_HEX=80
TOKEN=10 PIECE_HEX=20F09F91
TOKEN=11 PIECE_HEX=A8
TOKEN=12 PIECE_HEX=E280
TOKEN=13 PIECE_HEX=8D
```

The pieces include incomplete prefixes and lone continuation bytes. The incremental decoder buffered them across token boundaries. `STREAM_HEX` and `FULL_HEX` were byte-identical, and decoded exactly to the original fixture. Therefore:

- Tokenizer output itself was not corrupt.
- Token-by-token streaming across split sequences was correct.
- Terminal rendering was not the source.

## Root cause

At generation termination, the old path called `tok-stream-flush`. That routine intentionally emits `U+FFFD` (`EF BF BD`) when a pending prefix is still incomplete. If the token limit cut the stream between pieces `F0 9F` and `9A 80`, the user saw the emoji prefix followed by a replacement character. This is an incomplete multibyte sequence at the generation limit, surfaced by the termination flush policy.

## Correction

- `tok-stream-finish` was added for generation termination.
- Pending bytes form a valid incomplete prefix by construction; `tok-stream-finish` discards that truncated tail instead of displaying `U+FFFD`.
- Complete sequences still emit exactly once.
- Invalid bytes still use `U+FFFD` and resynchronize (e.g. `80` + `OK` -> `EF BF BD 4F 4B`).
- `tok-stream-flush` retains its historical diagnostic replacement behavior for direct callers.
- Generated token IDs and model state are not modified.

## Termination behavior

| Input at finish | Output | Meaning |
|---|---|---|
| `F0 9F 98` | empty | incomplete emoji tail omitted |
| `F0 9F 98 80` | `F0 9F 98 80` | complete emoji emitted once |
| `80 4F 4B` | `EF BF BD 4F 4B` | invalid byte replaced and resynchronized |
