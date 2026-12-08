# 010B — Engineering handoff checkpoint

**Assignment**: FORTHBrain 010B — standalone OpenAI-compatible inference
server. This document is the controlled checkpoint for the engineer
continuing the assignment (Gemini Neon). It is deliberately candid about
what does and does not work.

Checkpoint commit: `b159081` (on `main`). Starting commit was `f68af2a2`.

---

## 1. Implementation status

| Component | Status |
|---|---|
| `tools/server/json.fs` (JSON parse/emit) | **Complete, tested** (committed `ec07d00`). Parses objects/arrays/strings/escapes/`\u`+surrogates/int64/double/bool/null; emits RFC 8259 (validated with Python `json`). |
| `tools/server/httpd.fs` (HTTP transport) | **Working primitives, request-path live-tested**. Loopback bind/listen/accept, request reader (headers + Content-Length body, caps, timeouts), response writers, SSE framing, disconnect checks. Reworked after a major engine quirk (see §4). |
| `tools/server/api.fs` (application layer) | **Written, compiles clean**; startup + endpoints implemented. One live bug remains at the request serving boundary (see §4.2). |
| `server.fs` (entry point) | Written; banner + signal handling + clean shutdown implemented. |
| Durable tests (Python) | **Not started** (planned `tests/test_server_*010b*.py`). |
| Real-model validation (Qwen3.5-0.8B / Qwen3.8-27B) | **Not started**. |
| Experiment docs (REPORT, matrices, JSON evidence) | Not started (HANDOFF only). |
| README / user docs | Not started. |

## 2. Architecture

- **Application**: `server.fs` (root entry) → `tools/server/api.fs`
  (config, startup, endpoints, chat pipeline) → `tools/server/httpd.fs`
  (transport) → `tools/server/json.fs` (JSON) → the **unmodified engine**
  (`forthbrain.fs`, `src/chat-session.fs`).
- Single-process, single-threaded, serial request handling (second
  connection waits in the kernel listen backlog — documented bounded
  queue). One active generation at a time.
- Chat completions pipeline: JSON body → validation (roles, content
  types, sampling params, feature rejections) → `chat-add` messages →
  `chat-build-alloc` → `fb-tokenize` → capacity checks → sampler
  snapshot/apply/restore → `fb-generate-tokens-incremental` (exact-prefix
  reuse) with application-level emit hook (accumulate + stop strings +
  SSE deltas) and token hook (stop strings, client-gone) → usage from
  engine counters (`fb-last-promp—tokens`, `fb-last-reused-tokens`,
  `fb-last-token-count`) → SSE or JSON response. Stop strings implemented
  server-side (the engine has none) with across-token matching and
  truncation. Engine-diagnostic → HTTP status mapping centralized in
  `api-map-diag` (the 010A.2 diagnostic-prefix contract).
- Dependencies: Gforth 1.0.2 platform libraries only (`unix/socket.fs`,
  `unix/libc.fs`). No new external dependencies. Engine kept HTTP/JSON
  free.

## 3. Working functionality (actually verified)

All of the following were reproduced live; see `/tmp/*.out` logs
referenced and copied to `build/tmp/010b/evidence/`.

1. **JSON module** — full round-trips, UTF-8 incl. surrogate pairs,
   ints up to 10^18, error paths: `gforth build/tmp/jtest.fs` → all
   assertions pass (includes Python `json` validation of emitted text).
2. **HTTP transport without the engine** (i.e. before `forthbrain.fs`
   load): full request→read→parse→JSON-emit→response with curl and nc;
   SSE chunks with UTF-8 delivered: `gforth build/tmp/httptest1c.fs`
   (port 18750) and `build/tmp/sse.fs` (18755) — both returned correct
   responses.
3. **Engine load + config/startup steps** in one process:
   `gforth /tmp/loaddbg.fs --model smollm2` prints
   `exec ok / loading... / loaded=-1`.
4. **Engine load + FILE*-based request read**: `gforth /tmp/rreqdbg.fs`
   → `method=[GET] target=[/health]` (with the engine loaded, port
   18815). This is the state of the art for the request path.
5. **Engine + FILE* write**: `gforth /tmp/fwdbg.fs` → nc received a full
   `HTTP/1.1 200 OK ... HELLO` response. Engine + SO_RCVTIMEO read
   timeout: `/tmp/rtdbg.fs` → 2 s timeout, ior nonzero.
6. **Server startup**: `gforth server.fs --model smollm2 --port N`
   prints the full readiness banner (model identity, alias, listening
   address/port, backend/profile/workers/batch, context, engine working
   set) — verified repeatedly.
7. **Host-level**: health request is processed quickly when the server
   is up (sub-100 ms measured once) — the response write path is the
   remaining bug (see §4.2).

## 4. Current problems

### 4.1 (RESOLVED but critical to know) libcc socket calls break after the engine maps a model

**Symptom**: with a model loaded (`brain-open` mmap), in the same
process: `poll(2)` never reports readiness, `recv` returns EBADF on a
fresh accepted fd, raw `accept` returns ENOSYS. `bind`/`listen`/
`setsockopt` and Gforth's native `read-file`/`write-file` keep working.
This produced the "every request takes exactly 30 s" and "server read
timeout" symptoms.

**Evidence**: `build/tmp/010b/evidence/polldbg{4,5,6,8,B,f,rtdbg,rdbg4,
rreqdbg,rreqdbg2}.*`. Bisected: `require forthbrain.fs` alone is fine;
`brain-open` (the mmap) is the trigger — even with context=4 (tiny
memory), so it is not allocation size.

**Resolution adopted**: all byte transport uses Gforth's native
FILE* `read-file`/`write-file` on the FILE* returned by
`accept-socket`, with `SO_RCVTIMEO` (via `setsockopt`, which works) for
read timeouts, and a one-byte read-under-timeout for the
disconnect/readiness checks. No `poll` anywhere. Verified working.

**Caveats of the adopted approach**:
- `fd-wait-in` and `afile-gone?` consume one byte when the client
  actually sends unsolicited data (pipelining) — documented; the server
  closes connections after one request anyway.
- `setsockopt` timeval layout is macOS-specific
  (`tv_sec`=8 bytes, `tv_usec`=4, len 16) — pinned in `file-set-rcvtimeo`.
- `fd-poll-in?`/`fd-disconnected?` remain as stubs returning false
  (callers moved to the FILE* words).

### 4.2 (UNRESOLVED) the server accepts and serves one request, then the process exits

Repro:

```
FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME=build/gforth-cache-010b \
  TERM=dumb gforth server.fs --model smollm2 --port 18820 &
sleep 18
curl -s http://127.0.0.1:18820/health
```

Log ends with the banner and then `server shutdown complete` (log
`/tmp/srvE.out`, `/tmp/srvD.out`). The first curl returns
empty/connection issues; subsequent curls get *Connection refused*
because the process exited. The exit path is `server-main`'s
`server-lfd @ ['] api-run catch` → `api-shutdown`. So a throw reaches
`server-main` from the accept loop after the first request; the throw's
`error$` printed nothing useful (see `server.fs`), which suggests the
throw code was -28/-9 (treated as signals) **or** `error$` produced an
empty string for a libcc-ish failure.

With the one-shot harness `gforth /tmp/srvdbg2.fs` the stages
`accepted / serving...` print, `served` eventually appears, and the
first response write happened (a curl 200 response was observed for the
plain `api-health`-body reply in `/tmp/rdbg4.fs`), so the request path
itself is close.

**Most likely next steps to debug**:
1. Print the caught code in `server-main` (it currently hides non-28/-9
   codes' messages only when they are 28/9; the print for others exists
   but produced nothing) — confirm which code arrives.
2. Reproduce the request lifecycle with the staged harness
   `srvdbg2.fs` (already has the phase prints) but with the FILE*-based
   read (it still refers to the old read path's outputs).
3. Check `api-route`/`api-health`/`api-models` for any leftover
   `fd`-based calls or the `afile`/`fd` mismatch: the current
   `api-request`/`api-serve` call `http-read-request ( afile -- hq )`
   and `api-route ( afile hq -- )` — confirm the FILE* is passed
   end-to-end (grep for `fd-write-all`, `fd-poll-in?` in `api.fs`:
   mine shows none; re-verify after the checkpoint).
4. The single-flight loop may be exiting because `api-serve`'s catch
   path calls `api-report-error` with the afile, and
   `api-report-error`'s `code error$` on libcc-derived -9-ish codes may
   misfire; simplest is to print `code` and `error$` length.

### 4.3 Minor known issues

- `s\"` literals that contain no `\` escape compile as **empty strings**
  on this Gforth build (verified). All escape-free literals in
  `httpd.fs`/`api.fs` use `s"`; `\r\n`-bearing ones use `s\"`. Audit any
  new strings with this in mind.
- `s" "` (a single space) compiles empty; `http-respond` writes the
  status-code separator via a fixed byte buffer `fb-space`.
- The Gforth `to`-assignment picks the **top** of the stack first,
  opposite to `{ a b }` locals-block binding (deepest first). Several
  bugs came from this; verified with the micro-probe in the evidence
  (see `argdbg3.fs`/`rdbg` series). Double check any `to a to b` chain.
- Gforth `nip` on this build drops the **top** (reversed from the
  standard) — avoid `nip`.
- `flush-file` faults on piped/redirected stdout on this build — the
  server never calls it (line-buffered stdout is enough for the banner).
- `exit` inside `begin/while/repeat` loops corrupts state; `leave` only
  inside `?do`; no `>r`/`r>` across locals; `<# #s #>` faults with live
  locals; `l!` (32-bit store) faults inside words with live locals
  (workaround: no-locals helpers). All documented in file headers and
  respected in the new code.

## 5. Attempted solutions (what worked / failed)

- **poll request readiness** — failed after engine load (poll never
  reports ready). Replaced with SO_RCVTIMEO + read-file.
- **raw `accept()` with NULL sockaddr** — ENOSYS after engine load.
  Kept Gforth's `accept-socket` (FILE*), which works.
- **hand-built sockaddr (family=2, 127.0.0.1)** for the listener —
  failed to create a reachable listener (connection refused).
  **Gforth's own `port+family`+`sockaddr-tmp` + `sin_addr l!`
  (`fb-server-bind`) works** — bind/accept/connect verified.
- **`nad`-style pollfd setup with local helpers** — `l!`-in-locals
  fault; moved to the no-locals `pfd-set`. Later removed entirely along
  with poll.
- **`read-socket`/`recv`** — broken after engine load. Native
  `read-file` on the accepted FILE* works.
- **Gforth's `create-server` then re-bind for loopback** — the second
  bind fails (EINVAL/EADDRINUSE); `fb-server-bind` builds the sockaddr
  itself with `port+family` and the loopback override.
- **`case`/`endcase` with strings** — avoided (Gforth 1.0.2 hazard from
  010A.2; all switches are if/exit chains).
- **server closed** handling: the very first full-stack attempt ran the
  accept loop, the first request was read with the old poll-based code
  (30 s timeouts); after the FILE* rework, the reader works in the
  isolated harness but the server still exits after ~1 request — see
  §4.2.

## 6. Design concerns / hindsight

- The engine-mmap-breaking-libcc-socket-calls behaviour is surprising
  and **underscores**: any future transport in this process should
  prefer Gforth's native FILE* I/O and avoid `poll`/`recv`/raw
  `accept`. I did not determine the root cause (suspects: mmap address
  layout vs. libcc wrapper state, or macOS libgfsocket dylib
  interactions); that investigation is **not** required to proceed.
- Serial single-flight plus kernel backlog is the simplest compliant
  concurrency story; if the next engineer wants health during
  generation they will need to restructure (out of initial scope).
- The `api.fs` sampler snapshot/restore and per-request globals are
  sound but the file is large; consider splitting if more endpoints
  arrive.
- `chat/catalog.txt` is loaded relative to the CWD — the server
  documents "run from the repository root"; startup already validates
  the file exists.
- Error-message content for `model_not_found` currently uses the
  submitted model id verbatim as the whole message (documented in
  `api-report-error` usage); fine as-is but could be nicer.
- The 0.8B/27B real-model tests and numerical-parity harness will
  need the server fixed first (§4.2), then reuse `loaddbg.fs`-style
  setups.

## 7. Remaining requirements map

| 010B requirement | Status |
|---|---|
| §4 standalone app on the engine (no CLI subprocess) | Implemented (server.fs) |
| §5 startup config (model/host/port/alias/context/workers/batch/backend/strict/profile/sampling) | Implemented (env + args) |
| §5 startup banner + clean failure diagnostics | Implemented; banner verified |
| §6 `GET /health` | Implemented; response code path needs the §4.2 fix verified end-to-end |
| §7 `GET /v1/models` + model validation | Implemented |
| §8 `POST /v1/chat/completions` (system/user/assistant, multi-turn, stream + non-stream) | Implemented in code; not yet live-verified (blocked by §4.2) |
| §9 SSE streaming, UTF-8 deltas, `[DONE]`, flush-while-generating | Implemented (framing proven in sse.fs); end-to-end pending |
| §10 sampling mapping, deterministic configs, request-local restore | Implemented |
| §11 stop strings, token limits, context errors | Implemented (server-side stopping, engine clamp) |
| §12 stateless API, internal reuse, cancellation invalidation | Implemented (reuse via incremental generation; `fb-invalidate` on cancel) |
| §13 token usage (`prompt_tokens`, cached tokens, total) | Implemented (engine counters) |
| §14 error mapping table + regression pin | Centralized `api-map-diag`; pinning tests pending |
| §15 one-active-generation, bounded queue, shutdown, SIGINT/SIGTERM | Implemented |
| §16 loopback default, trust boundary docs | Implemented (default 127.0.0.1) |
| §17 optional `/v1/completions` | Deferred (not implemented) |
| §18 real-model validation (SmolLM2, Qwen3.5-0.8B, Qwen3.8-27B) | Not started |
| §19 numerical parity | Not started |
| §20 curl examples + client compatibility (SillyTavern present at ~/dev/SillyTavern — untested) | Not started |
| §21 README / quick starts | Not started |
| §22 durable regression tests + broad suite re-run | Not started |
| §24 experiment archive + docs | Not started (HANDOFF only) |
| §25 workspace/Git discipline | Followed so far (commits, tagged, no blanket adds, R002 untouched) |

## 8. Validation executed and results

- JSON module jtest: **pass** (all assertions, Python json round-trip).
- HTTP transport no-engine end-to-end (curl + nc): **pass** (health-like
  JSON responses, SSE chunks with UTF-8).
- Engine-loaded request read (FILE* path): **pass**
  (`method=[GET] target=[/health]`).
- Engine-loaded response write: **pass** (nc received full HTTP
  response).
- Server startup banner: **pass**.
- Server request loop after first request: **FAIL** (exits; §4.2).
- Broad regression suite (318 tests): not re-run since no engine
  sources were modified — the engine is untouched; recommended to run
  it once at the next milestone if desired.

## 9. Recommended next steps

1. **Fix §4.2** — instrument `server-main`'s catch to print
   `code` + `error$`, and instrument `api-serve` after
   `api-request` to see where the throw originates; then drive the
   staged harness (`srvdbg2.fs` updated to the FILE* reader) through
   the full first-request lifecycle.
2. Once one request round-trips, verify the second and third requests
   (sequential lifecycle), then streaming.
3. Write the durable protocol tests (SmolLM2 as the light fixture),
   then the Qwen3.5-0.8B real-model suite (multi-turn, edit/reuse,
   isolation, cancellation, error mapping).
4. Numerical parity harness (server vs direct engine, same inputs).
5. Quick starts, README, SillyTavern connection instructions; then the
   experiment archive with all JSON evidence files.

## 10. Workspace and repository state

- Canonical repo `~/dev/FORTHBrain` on `main`:
  starting `f68af2a2...`, checkpoint `b159081` (with `ec07d00`,
  `bd838e8` in between). Working tree clean except the two protected
  untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs`,
  `tests/qwen27b-generate-009i2b.fs`).
- R002 worktree `~/dev/.worktrees/FORTHBrain/r002` unchanged at
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- Modified/created files at the checkpoint: `server.fs`,
  `tools/server/api.fs`, `tools/server/httpd.fs` (all committed),
  `tools/server/json.fs` (committed earlier).
- Evidence: `build/tmp/010b/evidence/` (probe scripts + outputs),
  plus `/tmp/srv{E,D,B,A,9,8,7,6,5,4,3,2,1}.out` and `/tmp/*dbg*`
  logs. `build/tmp/010b/` is gitignored.
- Build env: `FORTHBRAIN_LIBDIR=build`,
  `XDG_CACHE_HOME=build/gforth-cache-010b`, Gforth
  `/Users/<user>/local/gforth-1.0.2/bin/gforth[-fast]`.
  No benchmark/server processes remain running (verified).
- No pushes, no history rewrites, no unrelated files staged.
