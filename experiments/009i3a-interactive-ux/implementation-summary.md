# 009I.3A implementation summary

The change has three separable layers.

## 1. Generic engine progress and timing

`src/progress.fs` defines an optional, application-independent callback:

```forth
progress!    ( xt -- )   xt: ( phase done total -- )
progress-off ( -- )
```

Phase IDs are stable integers: `PROGRESS-LOAD`, `PROGRESS-LOAD-METADATA`,
`PROGRESS-LOAD-TENSORS`, `PROGRESS-TOKENIZE`, `PROGRESS-PREFILL` and
`PROGRESS-DECODE`. The default callback is a no-op; disabled reporting installs
no callback and the engine calls a single variable check per event.

The engine reports actual work at these points:

- `fb-open`: Brain map/parse, architecture selection and generation-state
  allocation stages.
- GGUF parser: metadata records and tensor-directory records as they are read
  and validated.
- Tokenizer: input bytes consumed, including periodic updates during
  special-token scanning.
- Prefill: one callback per prompt token, with an initial `0 / total` event.
- Decode: one callback per sampled token, starting with `0 / max-new`.

`forthbrain.fs` exposes optional measurements for applications:

```forth
fb-last-prompt-tokens ( -- n )
fb-last-encode-us     ( -- us )
fb-last-prefill-us    ( -- us )
fb-last-decode-us     ( -- us )
fb-last-ttft-us       ( -- us )
fb-last-total-us      ( -- us )
fb-last-step-us       ( i -- us )
```

`src/generate-cached.fs` now measures prefill, decode and total windows
separately. The neural kernels, numerical contracts and sampling behavior are
unchanged.

## 2. CLI progress and statistics

`tools/cli/cli.fs` renders all terminal output. It installs the engine callback
only while loading or generating, and only when statistics are enabled and both
stdin and stdout are TTYs. Rendering is throttled to 100 ms; final events are
always drawn.

The prefill line contains processed/total tokens, percentage, a 20-column bar,
elapsed time, throughput and an ETA once at least two tokens and 200 ms of
measurements exist. The completed line is finalized with a newline before
streamed response text, so generation never overwrites the progress line.

`/stats on|off` controls the optional statistics. The same setting can be
initialized with `FORTHBRAIN_STATS=0`, `off`, `1` or `on`. Statistics are on by
default only in an interactive terminal.

## 3. Command registry and line editing

`tools/cli/cli-registry.fs` stores one record per command:

- name, short description and usage;
- handler execution token;
- argument-completion execution token;
- availability execution token;
- help group and hidden flag.

Help, discovery, completion and dispatch all read this registry. `/bye` is a
hidden alias of `/quit`; adding another alias or command does not require a
second inventory.

`tools/cli/cli-lineedit.fs` reuses Gforth's existing line editor:

- `everyline`, `decode`, `ekey`, cursor movement and UTF-8 editing;
- Gforth history (`prev-line`/`next-line`, `write-history`);
- terminal cursor save/restore and ANSI clearing.

The menu only intercepts Tab, Escape and Up/Down while visible. Ordinary text
is passed to Gforth's `decode` unchanged. Enter always submits the text in the
line buffer; selecting a candidate never executes a command. Redirected input
continues to use the standard `accept` path.

Argument completion is registered for `/profile`, `/thinking`, `/stats`,
`/load` and `/load-experimental-27b`. Brain loading also completes filesystem
paths and named reference models.
