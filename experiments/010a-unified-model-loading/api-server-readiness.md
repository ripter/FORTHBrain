# 010A — Future API server boundary

The planned standalone OpenAI-compatible API server must be able to select
and initialize supported brains without simulating CLI input. 010A keeps
every load-relevant capability in reusable engine-level interfaces.

## Engine interface the server can call (loaded by `forthbrain.fs` alone)

- `fb-load ( path-a path-u max-seq -- )` — full unified load (inspection,
  classification, validation, swap) or a throwable diagnostic. The server
  maps requests to this word without any CLI code.
- `fb-load-check ( path-a path-u -- )` — pre-flight inspection for
  "would this load?" checks (returns the same diagnostic classes).
- `fb-close` / `fb-loaded?` — lifecycle.
- Model information (one source of truth, no duplicated inspection):
  `fb-model-config$`, `fb-model-name$`, `fb-model-architecture$`,
  `fb-model-params`, `fb-model-quant$`, `fb-model-bytes`,
  `fb-model-limitations$`, `fb-support-class`, `fb-support-class$`,
  `fb-info`.
- Execution configuration: `fb-use-portable/native/auto`,
  `fb-set-workers`, `fb-set-batch-size`, profiles, `fb-set-state-reuse`,
  `fb-set-emit`, `fb-set-stream`, sampling words — all engine-level,
  application independent.
- Generation: `fb-generate-tokens(-incremental)`, `fb-continue`,
  `fb-generate-text`, `fb-tokenize`, `fb-decode`, `fb-chat-template`,
  statistics words.

## Boundaries honored

- No HTTP, SSE, OpenAI-compatible endpoints, MCP or remote provider
  management were implemented in 010A.
- `luaLLM` is not a dependency.
- The CLI is one application of `forthbrain.fs`; it contains no
  architecture-selection logic (all selection lives in `src/model-load.fs`
  and the architecture packages).
- Structured model information is produced by the same engine words the CLI
  prints, so the server exposes exactly what `forthbrain.fs` reports —
  including the support classification and documented limitations.

## Server-side loading convention

The current single-Brain engine supports one loaded model and one
architecture package per process. A server instance should therefore:
- own one engine process per active Brain (replace within the same package
  works in-process; cross-package switching requires a fresh process —
  `fb-load` reports this with the existing diagnostic), or
- keep a pool of engine processes.

Both options call `fb-load` directly; neither needs the interactive CLI.
The process-lifecycle helpers (`tools/bench-pids.py`) remain available for
server-side inference-process bookkeeping.

## Open items for the API assignment (not done here)

- HTTP/SSE transport, request/response mapping, streaming and
  OpenAI-compatible formats.
- Multi-model concurrency strategy (multiple engine processes vs. an
  in-process redesign).
- Error-code mapping to API error schema (the exception codes from
  `fb-load` need a documented map).
