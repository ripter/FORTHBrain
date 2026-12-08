# 010A.2 — API server readiness of the corrected engine

Scope: assess whether the corrected engine provides the lifecycle capabilities a
**minimal standalone OpenAI-compatible inference server** needs, and separate
required server implementation work from existing engine defects. **No server
was implemented and no HTTP/SSE code was written.**

Initial scope considered: startup with a supported model; model discovery;
standard chat completion requests; streaming generation; token usage reporting;
generation cancellation; consistent error responses; sequential request handling;
internal incremental context reuse where compatible.

Explicitly out of scope: cross-architecture hot switching, concurrent model
execution, tool calling, MCP, remote provider management, Brainware.

## 1. Capability-by-capability assessment

| Capability | Engine support | Verdict |
|---|---|---|
| Startup with a supported model | `fb-load ( path-a path-u max-seq -- )` on `forthbrain.fs` alone; performs its own pre-flight, so a server needs no CLI state. `src/model-load.fs` contains no terminal, keyboard or chat-template code. | **Ready.** Independently exercised by every probe in this assignment. |
| Model discovery | Loaded model: `fb-model-config$`, `fb-model-architecture$`, `fb-model-name$`, `fb-model-quant$`, `fb-model-params`, `fb-model-bytes`, `fb-support-class$`, `fb-model-limitations$`, `fb-model-layers/-width/-vocab/-context`, `fb-info`. Loadable catalogue: `arch-catalog-count`, `arch-package-id`, `arch-package-architecture`, `arch-package-source`, `arch-package-tokenizer-pre`, `arch-package-chat-template`, `arch-package-capabilities` (`src/architectures.fs`, loaded by `forthbrain.fs`). | **Ready**, with one naming caveat: the catalogue accessors are engine-level but not `fb-`-prefixed, so they sit outside the documented public prefix. A minimal `/v1/models` needs only the loaded-model words. |
| Standard chat completion requests | `src/chat-session.fs` is model-independent and CLI-independent: `chat-init`, `chat-clear`, `chat-add ( role a n -- )` (0=user, 1=assistant, 2=system/developer), `chat-turns`, `chat-turn$`, `chat-system!`, `chat-setting!`/`chat-setting@`/`chat-setting-supported?`, `chat-capability?`, `chat-select-template ( a n -- changed? )`, `chat-active-id`, `chat-build ( dst max -- len )`, `chat-build-alloc`. Combined with `fb-chat-template` (exact `tokenizer.chat_template` bytes), `fb-tokenize`, `fb-generate-tokens-incremental`. | **Ready.** Structured messages → prompt rendering exists at engine level; the server only maps JSON to `chat-add` calls. |
| Streaming generation | `fb-set-stream ( flag -- )` and `fb-set-emit ( xt -- )` (`xt: ( addr len -- )`); the cached decode loop pushes each token's decoded UTF-8 bytes through `tok-stream-push` before the user hook runs, and calls `tok-stream-finish` at the end. | **Ready.** An SSE writer is server work. |
| Token usage reporting | `fb-last-prompt-tokens`, `fb-last-new-prompt-tokens`, `fb-last-reused-tokens`, `fb-last-token-count`, `fb-last-token-id ( i -- tok-id )`, `fb-stop-reason`, plus timings (`fb-last-encode-us`, `fb-last-prefill-us`, `fb-last-decode-us`, `fb-last-ttft-us`, `fb-last-total-us`, `fb-last-step-us`). | **Ready.** Mapping to OpenAI `usage` is server work. |
| Generation cancellation | `fb-set-token-hook ( xt -- )` installs `on-gen-token ( tok i -- flag )`; the decode loop calls it once per committed token and, when it returns true, sets `GEN-STOP-USER` and leaves the loop. `fb-stop-reason` then reports the user stop. | **Ready.** A server sets a hook that polls a cancel flag. Note the hook runs *after* the token has already been streamed, so the final streamed token precedes the stop — acceptable for cancellation semantics, but a server should not assume a hard pre-token abort. |
| Consistent error responses | Every failure path throws with a stable, category-prefixed diagnostic reachable through `error$`: `model loading:` (path / GGUF structure / architecture / tokenizer / configuration / package conflict / tensor admission), `brain:`, `cgen:`, `engine:`, `chat:`, `tok:`. Pre-flight failures preserve the loaded model; swap-phase failures leave the documented clean unloaded state. | **Ready with a caveat** — see §3. |
| Sequential request handling | Reentrancy is rejected by the engine: `cgen: reentrant cached generation rejected`, and `?fb-configurable` refuses configuration changes while `cgen-busy` is set. A server serialises requests. | **Ready.** No concurrency primitive is required for the initial scope. |
| Internal incremental context reuse | `fb-generate-tokens-incremental ( ids n max-new -- n-gen )` (exact-prefix reuse) and `fb-generate-tokens` (forced full replay); `fb-set-state-reuse`, `fb-state-reuse?`, `fb-cache-valid?`, `fb-context-used`, `fb-context-capacity`, `fb-last-replay-reason` / `fb-last-replay-reason$`, `fb-reset`. | **Ready.** The engine selects reuse where the prefix matches and reports the reason when it replays. |

## 2. Concrete missing engine interfaces for this initial scope

**None is required.** Every capability in the initial scope has an engine-level
entry point that this assignment exercised or inspected.

One interface that the 010A.R review named as the most valuable addition is
still absent, and 010A.1 deliberately did not add it:

- **A stable, machine-readable load-failure classification.** The engine
  publishes a diagnostic string, not an enumerated failure class. 010A.1's
  position (`api-server-readiness.md` §4, `finding-dispositions.md` residual
  observations) is that the diagnostic-string contract supersedes a numeric
  error-code map.

Independent judgement for the initial scope: **not a blocker.** The diagnostics
are stable, byte-identical across `fb-load` and `fb-open`, and carry
deterministic literal prefixes that a server can map to HTTP status codes and an
OpenAI error object. The real cost is a coupling: the mapping lives in the server
and depends on engine message prefixes, so an engine reword would silently
degrade the mapping unless the server's mapping table is regression-tested. That
is a maintenance obligation for the API assignment, not an engine defect, and
adding an enumerated class word is not required to ship the initial server.

## 3. Server implementation work (not engine defects)

- HTTP/SSE transport, request/response mapping, OpenAI-compatible JSON shapes.
- Streaming chunk framing, `[DONE]` sentinel, and `stream_options` handling.
- Cancellation plumbing: a request-scoped cancel flag consulted by the
  `fb-set-token-hook` hook, plus client-disconnect detection.
- The diagnostic-prefix → HTTP status / error-object mapping table, with a
  regression test that pins the engine prefixes it depends on.
- Sequential request queue and admission of a second request while one is in
  flight.
- One engine process per active Brain (the one-architecture-package-per-process
  restriction is unchanged); process ownership bookkeeping can reuse
  `tools/bench-pids.py`.
- Reporting `fb-model-bytes` correctly: it is the engine-allocated working set
  (state + scratch + batch scratch), excludes the mmap'd weight file, and is
  capacity-dependent for the 27B (165,324,032 B at capacity 64; 425,410,560 B at
  capacity 2048).
- Treating `fb-model-params` 0 as "unknown", not "zero parameters".
- Not conflating `fb-model-context` (GGUF `context_length`) with
  `fb-context-capacity` (allocated capacity).
- Not assuming `fb-model-quant$` (192-byte buffer) or `fb-model-limitations$`
  (512-byte buffer) are complete for arbitrary models; both truncate silently.
- Not claiming vision support from the catalogue for the 27B: the engine executes
  the 64-layer text trunk only.

## 4. Conclusion

The corrected engine is ready for an initial standalone API server
implementation. The F1 and F2 corrections remove the two gaps the 010A.R review
identified as blocking the use of the engine words as an admission gate and an
error-reporting surface: the information words are now consistent and safe in
every state, and `fb-load-check` is a complete structural admission gate for all
three supported configurations while preserving a loaded model.
