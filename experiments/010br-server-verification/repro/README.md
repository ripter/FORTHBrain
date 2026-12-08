# 010B.R — Independent Reproduction Evidence Index

This directory holds the raw evidence produced by the 010B.R independent
review. Nothing here is production code; nothing here was used to modify the
server.

## Suites

| File | Script | Result | What it establishes |
|---|---|---|---|
| `protocol-smoke.json` | `protocol_smoke.py` | 70 / 70 | Launcher startup, repeated `/health` and `/v1/models`, non-streaming completion, actual incremental SSE, UTF-8, stop sequences, seeded sampling, usage, validation errors, subsequent inference |
| `parameter-matrix.json` | `parameter_matrix.py` | 47 / 47 | Neutral parameter acceptance (including integer JSON encodings) and documented non-neutral rejections; `/v1/completions` deferred (404) |
| `override-reuse.json` | `serializer_capacity.py` (mode `override`) | 20 / 20 | The documented prefix-preserving override (`--chat-serializer qwen38-27b --thinking off --preserve on`) delivers multi-turn incremental reuse |
| `capacity.json` | `serializer_capacity.py` (mode `capacity`) | 18 / 18 | Exact-capacity case (96-token prompt, capacity 96 → exactly 1 sampled token, `context_used = 96`); overflow diagnostics; recovery |
| `lifecycle.json` | `lifecycle.py` | 22 / 22 | Cold/warm cache startup, single-flight, bounded disconnect, SIGINT, idle SIGTERM, mid-generation SIGTERM, startup-failure diagnostics |
| `qwen27b-smoke.json` | `qwen27b_smoke.py` | 33 / 33 | Qwen3.8-27B supported loading, execution config, committed decode steps, streaming and non-streaming, incremental reuse, incompatible replay, cancellation recovery |
| `state-lifecycle.json` | `state_lifecycle.py` | 38 / 41 | Stop-sequence truncation, isolation, sampling non-leak, cancellation, capacity. **3 non-passing checks were diagnosed as reviewer test-construction errors — see `../REPORT.md` §6.5. Not re-run after diagnosis; raw result preserved.** |
| `reuse-corrected.json` | `reuse_corrected.py` | 30 / 43 | `Qwen3.5-0.8B` **native** serializer behaviour. **12 non-passing checks encode the reviewer's incorrect expectation of native multi-turn reuse (documented limitation, `serializer-behavior.md` row 2); 1 is a reviewer test-construction error. Not re-run after diagnosis; raw result preserved.** |
| `archive-integrity-recomputed.json` | — | — | Independent recomputation of archive manifests, protected-draft hashes, engine-baseline diff, ancestry, R002 state |

## Focused regression

`focused-regression.log` — full output of the independently re-executed 27
focused server test methods: **27 run, 27 passed, 0 failed, 0 errors, 0 skipped,
exit status 0, 124.563 s.**

## Logs

`logs/` — raw stdout of every server instance started by this review
(`server-18731.log`, `server-18732.log`, `server-18733.log`, `server-18751.log`,
`server-18761.log`) plus the lifecycle instances (`life-cold.log`,
`life-warm.log`, `life-sigint.log`, `life-sigterm-idle.log`).

These are the evidence for two claims in `../lifecycle-verification.json`:

- **No engine diagnostic prefix** (`model loading:`, `chat:`, `tok:`, `cgen:`,
  `engine:`, `sampler:`, `brain:`, `arch:`, `ml:`) appears in any log —
  grep-verified.
- The only error-class line in any log is
  `[server] request error (-2049 ): Write to broken pipe`, twice, both in
  `life-warm.log`, both corresponding to client-initiated disconnects. This is
  Gforth's own `broken-pipe-error` constant, not an engine diagnostic. See
  `../REPORT.md` OBS-1.

## Probes

| File | Status | Purpose |
|---|---|---|
| `probe2049.fs` | **Completed** | Confirms throw code `-2049` maps to Gforth's `Write to broken pipe` (`broken-pipe-error`, `share/gforth/1.0.2/errors.fs:137`). |
| `probe_transport_epipe.fs` | **Did not complete** | Attempted to determine whether the real `httpd.fs` transport throws or returns `false` when writing to a peer-closed socket. It failed at `fb-server-bind` with `Invalid memory address` in this standalone harness context. **The question it was meant to answer remains open** and is recorded as such in `../REPORT.md` OBS-1. It is preserved as a failed attempt, not as evidence of any behaviour. |

## Reproduction

Scripts expect a server on the port given as `argv[1]` (or start their own, for
`lifecycle.py`), Gforth 1.0.2 via `tools/server/run-server.sh`, and existing
local weights under `~/dev/localGGUF/`. No additional client libraries are
required. Temporary artifacts belong under `build/tmp/010br/`.
