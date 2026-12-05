# Evidence Index — 009I.4D.1

- `27b-smoke.txt` — raw Qwen3.8-27B interactive CLI transcript (ten exchanges, short responses).
- `dynamic-history.log` — dynamic storage, growth, serialization-prefix, allocation-failure, and cleanup checks.
- `conversation-reuse.log` — small-Qwen 12-exchange exact-prefix reuse, batched prefill, context rejection, reset, reload, and explicit limit.
- `utf8-streaming.log` — token-piece hex, stream/full equality, incomplete termination, and invalid-byte resync.
- `focused-unittest.log` — focused Python regression set.
- `broad-unittest.log` — full repository discovery run (also referenced by `regression-results.json`).

Structured summaries are in the parent directory: `focused-results.json`, `regression-results.json`, `validation-results.json`, and `archive-integrity.json`.
