# Public Engine Contract (Experiment 009B)

Entry point: `forthbrain.fs` at the repository root. It loads the neural core and
optional instrumentation, but **not** terminal commands, keyboard input, chat,
HTTP, or CLI state.

## Lifecycle

| Word | Stack | Contract |
|---|---|---|
| `fb-open` | `( path-a path-u max-seq -- )` | Opens a GGUF Brain and allocates generation/KV state. Replaces any existing engine state. Throws on missing/invalid model or unsupported architecture/backend. |
| `fb-close` | `( -- )` | Releases generation state and closes the Brain. Safe when already closed. |
| `fb-loaded?` | `( -- flag )` | True after successful `fb-open`. |
| `fb-reset` | `( -- )` | Clears KV/cache state; safe only when loaded. |

`max-seq` is the KV capacity; the CLI uses 2048. Single-controller: one Brain and
one generation state per process. Reentrant generation is rejected by the
underlying engine.

## Execution configuration

- `fb-use-portable ( -- )` — portable contracts, no native numerical libraries.
- `fb-use-native ( -- )` — requires a compatible native backend; throws if unavailable.
- `fb-use-auto ( -- )` — native when available, else portable.

Changing configuration invalidates the KV cache through the existing selector
policy; call `fb-reset`/`fb-rebuild` before reuse.

## Tokenization / decoding

- `fb-tokenize ( text-a text-u ids max-ids -- n-ids )` — chat-template-aware
  (`parse-special=true`, `add-special=false`). Caller owns `ids`.
- `fb-decode ( ids n dst max-len -- n-bytes )` — ordinary text rendering.
- `fb-token-piece ( tok-id -- c-addr u )` — raw GGUF piece string.

## Generation

- `fb-generate-tokens ( ids n max-new -- n-gen )` — resets/re-prefills the KV cache
  from exactly `ids[0..n)` and generates incrementally.
- `fb-continue ( max-new -- n-gen )` — continues from a valid cache.
- `fb-generate-text ( text-a text-u max-new -- n-gen )` — raw text tokenization
  plus generation.
- `fb-set-emit ( xt -- )` — callback `( addr len -- )` for streamed decoded bytes.
- `fb-set-token-hook ( xt -- )` — callback `( tok-id step -- stop? )`.
- `fb-set-stream ( flag -- )` — enable/disable streaming.
- `fb-last-token-count ( -- n )`, `fb-last-token-id ( i -- id )`,
  `fb-stop-reason ( -- n )`.

`fb-generate-tokens` leaves generated IDs in `cgen-out-ids` (application may copy
them before the next call). Generation errors throw; the caller must release state.

## Sampling

- `fb-sampler-greedy ( -- )`
- `fb-sampler-prob ( top-k -- ) ( F: temp top-p -- )`
- `fb-seed ( u64 -- )`

## Context/cache

- `fb-context-used ( -- n )` — committed KV tokens.
- `fb-context-capacity ( -- n )`
- `fb-cache-valid? ( -- flag )`
- `fb-rebuild ( -- )` — rebuilds cache from committed history under current ops.

## Identity

`fb-info`, `fb-model-vocab`, `fb-model-context`, `fb-model-layers`,
`fb-model-width`.

## Activation instrumentation

`forthbrain.fs` also loads `src/act-probe.fs`, exposing the existing activation
observation/intervention words. It does not install hooks until the application
calls `act-obs-enable`/`act-int-*`/`act-install`. Applications that do not need
instrumentation do not need to call those words.

## Exceptions and ownership

All stack buffers are caller-owned. The engine owns the Brain mapping, model/KV
scratch, tokenizer, sampler, and generation state until `fb-close`. Exceptions
leave ownership with the engine; callers should `fb-close` on fatal load errors.
No remote I/O, downloading, or terminal state is performed by the engine.
