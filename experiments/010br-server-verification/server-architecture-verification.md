# 010B.R — Server Architecture & Forth Correctness Verification

**Assignment:** FORTHBrain 010B.R — Independent standalone server verification
**Reviewer model:** MiniMax-M4 (`minimax/minimax-m4`)
**Starting commit:** `107dc4f04a004895eea495b340d9292dc37548d5`
**Scope:** Targeted implementation-closure review. No production code was modified.

---

## 1. Does the server drive the existing engine, or reproduce inference?

**Verified: the server uses the existing FORTHBrain engine directly.**

`server.fs` (49 lines) is a thin entry point:

```
require tools/server/api.fs   →  api.fs requires ../../forthbrain.fs
                                 and ../../src/chat-session.fs
```

`tools/server/api.fs` (1819 lines) builds the chat pipeline on engine words:
`fb-load`, `fb-tokenize`, `chat-add`, `chat-build-alloc`,
`fb-generate-tokens-incremental`, `fb-set-emit`, `fb-set-token-hook`,
`fb-set-stream`, `fb-invalidate`, `fb-last-prompt-tokens`,
`fb-last-reused-tokens`, `fb-last-token-count`, `fb-context-capacity`,
`fb-context-used`, `fb-seed`, `fb-sampler-greedy`, `fb-sampler-prob`.

There is no inference reimplementation, no CLI subprocess (`system`/`popen`
invocation of the CLI), and no C kernel wrapping. The only `system` call in
`server.fs` runs `tools/cli/ensure-gforth-libcc.sh`, which is platform
library setup, not inference.

The engine is loaded once in-process and reused across requests; the
`x_fb` telemetry (`reused_tokens`, `new_prompt_tokens`, `replayed`,
`replay_reason`, `prefill_us`, `decode_us`, `ttft_us`) is read from engine
counters rather than recomputed by the server.

---

## 2. Corrected diagnosis: the 010B handoff's libcc claim

The 010B `HANDOFF.md` §4.1 claimed that `brain-open`'s `mmap` broke `poll(2)`,
`recv(2)` and `accept(2)` through Gforth's libcc bindings, and adopted a
`FILE*`-based workaround with `SO_RCVTIMEO`.

**That claim was disproven in 010B.1 and the corrected investigation is
authoritative.** `experiments/010b1-server-foundation/libcc-interaction-assessment.md`
shows all three failures were Forth coding bugs in probe scripts:

1. `pfd-set` wrote `events` and `fd` in reversed stack order; the accidental
   bit-0 `POLLIN` only worked while the accepted fd happened to be odd (7),
   and broke once the GGUF fd shifted it to 8. A local named `{ fd }` also
   shadowed `pollfd`'s `fd` field word.
2. `recv` was called without `or` between `MSG_PEEK` and `MSG_DONTWAIT`,
   pushing five arguments instead of four and passing a heap pointer as the fd
   (`EBADF`).
3. `accept()` was called with reversed arguments; macOS `errno 38` is
   `ENOTSOCK`, which was misread as Linux `ENOSYS`.

**Confirmed in this review:** the shipped `tools/server/httpd.fs` uses raw
POSIX `poll`/`recv`/`accept`/`write` via `unix/libc.fs` and
`unix/socket.fs` — *not* the `FILE*` workaround. The whole server ran
correctly with a model mapped in the same process, including a 27B model.
The corrected diagnosis is consistent with the shipped code.

---

## 3. Stack contracts, ownership and cleanup

### 3.1 Data-stack / FP-stack contracts

Documented stack effects are present on the public and non-trivial words
(`api-start ( -- lfd )`, `api-serve ( cfd -- )`, `api-shutdown ( -- )`,
`api-close-listen ( -- )`, `gq-utf8-floor ( pos -- pos' )`,
`gq-scan-stops ( -- )`, `gq-emit ( a u -- )`, `gq-token-hook ( tok step -- stop? )`,
`api-require-unit ( root ka ku ma mu -- )`, `gq-sse-error ( fd ma mu ca cu -- ok? )`,
`fb-accept ( listen-fd -- client-fd )`, and the `signal.fs` words).

FP-stack discipline is respected: sampler values live in `FVariable`s
(`cfg-temp`, `cfg-topp`, `cp-temp`, `cp-topp`, `gq-samp-temp`,
`gq-samp-topp`), and validation paths explicitly `fdrop` before throwing
(`api-verify-config`, `api-chat-impl` temperature/top_p branches).

The 010B.2 `?dup` error-path stack-leak fixes are present: the tokenize and
generate calls free `ids` and `pbuf` before rethrowing:

```
pbuf plen ids plen 16 + ['] fb-tokenize catch ?dup if
  >r ids free drop pbuf free drop r> throw
then
```

The focused suite includes an executable stack-balance test
(`test_executable_stack_balance_across_helpers`) which passed independently.

### 3.2 Resource ownership

| Resource | Owner | Release |
|---|---|---|
| `pbuf` (serialized prompt) | `api-chat-impl` | `pbuf free drop` on every path |
| `ids` (token array) | `api-chat-impl` | `ids free drop` on every path |
| `hq` (HTTP request record) | `api-serve` via `gq-hq` | `http-req-free` |
| header buffer | `(http-read-request)` | `http-hdr-cleanup` on throw; transferred to `hq` on success |
| body buffer | `(http-read-request)` | transferred to `hq`; `http-body-tmp` guard on throw |
| client fd | `api-run` | `cfd fd-close` on both normal and error paths |
| listening fd | `api-bind` / `api-lfd` | `api-close-listen` in `api-shutdown` |
| parsed JSON tree | `api-chat-json` | `root json-free` after `api-chat-guarded` |
| model | `api-load-model` | `fb-close` in `api-shutdown` |

I traced each `allocate`/open against its release across the success path, the
`api-throw-err` validation paths (all of which return before allocation), the
capacity-rejection paths (explicit frees before `api-throw-err`), the
transport-dead early exit, and the exception paths. No leak was found.

### 3.3 FILE pointer and descriptor handling

The transport is consistently **raw POSIX descriptors**, never a `FILE*`.
`fd-close`, `fd-poll-in?`, `fd-read-some`, `fd-write-all`,
`fd-disconnected?`, `fd-drain-brief`, `http-respond`, `sse-data` and `sse-done`
all take `sockfd`. `httpd.fs` documents the hazard of naming a local `fd`
(shadowing `pollfd`'s `fd` field) and the shipped code avoids it — locals are
named `sfd`, `cfd`, `lfd`.

`fd-disconnected?` is correctly non-consuming: it uses
`MSG_PEEK | MSG_DONTWAIT` (with `or`) and treats `POLLHUP`/`POLLERR`, a zero
`recv`, and a non-`EAGAIN`/non-`EINTR` error as disconnect.

`fd-drain-brief` drains unread client bytes after an early 400/413/501 so
closing emits a clean FIN rather than RST — a macOS-specific correctness
detail that is implemented.

### 3.4 Exception handling

- `http-read-request` wraps `(http-read-request)` in `catch` and always runs
  `http-hdr-cleanup` before rethrowing, so a malformed request cannot leak the
  header/body buffers.
- `api-chat-guarded` snapshots the sampler, catches `api-chat-impl`, and
  **always** restores the sampler. If SSE headers were already written it calls
  `fb-invalidate` and emits a terminal SSE error instead of a second HTTP
  status line. A dedicated regression test
  (`test_post_header_sse_error_does_not_emit_second_http_header`) pins this and
  passed independently.
- `api-chat-json` catches anything escaping `api-chat-guarded`, frees the JSON
  tree, then reports via `api-report-error`.
- `api-serve` catches transport-level failures and reports them.
- `api-run` catches per-request failures, logs them, closes the client fd, and
  continues. SIGINT (`-28`) is rethrown after closing so `server-main` unwinds
  cleanly.
- `server-main` distinguishes SIGINT (`-28`, clean) from any other throw
  (reported, then `api-shutdown`, then `1 (bye)`).

Engine diagnostics are mapped to HTTP status in exactly one place
(`api-map-diag`, the 010A.2 prefix contract), pinned by
`test_diagnostic_prefix_pinning`, which passed independently.

### 3.5 Request cleanup and sampler restoration

`api-chat-guarded` calls `gq-samp-snapshot` before the request and
`gq-samp-restore` after, unconditionally. The snapshot captures the *mode*
(`action-of op-select-token` compared against `sample-greedy`) plus
`samp-temp`, `samp-top-k`, `samp-top-p`, so both greedy and probabilistic
configurations restore correctly.

Independently verified: greedy → sampled → greedy produces byte-identical
output on the first and third requests, with identical `prompt_tokens`
(`repro/state-lifecycle.json`, `sampling_no_leak_greedy_restored`).

Per-request globals are reset in `api-chat-impl` before generation
(`gq-stop-requested`, `gq-stop-at`, `gq-transport-dead`, `gq-flushed`,
`gq-out sbuf-reset`, `gq-fd`, `gq-stream`) and in `api-chat-guarded`
(`gq-transport-dead`, `gq-headers-sent`). `cp-max-tokens` is request-local and
never mutates `cfg-max-tokens`.

### 3.6 Model lifecycle

`api-start` → `api-verify-config` → `api-apply-exec-config` →
`api-load-model` (`fb-load`, profile, strict, seed, sampler defaults, chat
template) → `fb-loaded?` guard → `gq-install-hooks` → `fb-install-signals` →
`api-bind`. Startup failure prints the diagnostic verbatim and exits 1
(independently verified with `--context 0`).

`api-shutdown` calls `fb-close` then `api-close-listen` and prints
`server shutdown complete`. Model loading happens **before** the listening
socket is bound, so a load failure never leaves a bound port.

### 3.7 Signal handling

`tools/server/signal.fs` installs a C `SIGTERM` handler that only sets a
`volatile sig_atomic_t` flag (`sa_flags = 0`, no `SA_RESTART`); no Forth VM
state, allocation or I/O runs in signal context. If libcc compilation is
unavailable, safe no-op/false `Defer` defaults remain, so startup never throws
for that reason.

`fb-accept` polls in bounded 250 ms slices and checks `fb-term-requested?`
before and after each slice, so SIGTERM and SIGINT unwind at a Forth boundary.
`gq-token-hook` also checks `fb-term-requested?` per token, so a long
generation stops promptly.

Independently verified: SIGINT, idle SIGTERM, SIGTERM during generation, and
cold-cache SIGTERM all exit `rc=0` with `server shutdown complete` and no fatal
error.

---

## 4. Priority classes of mistakes from 010B.1–010B.3

| Class identified in 010B.1–010B.3 | Status in shipped code |
|---|---|
| Reversed `pollfd` field order (`pfd-set`) | Not present; `fds!+` used correctly |
| Local shadowing `pollfd`'s `fd` field | Not present; locals named `sfd`/`cfd`/`lfd` |
| Missing `or` between `MSG_PEEK`/`MSG_DONTWAIT` | Not present; `or` used in `fd-disconnected?` and `fd-drain-brief` |
| Reversed `accept()` argument order | Not present; `lfd 0 0 accept()` |
| `to`-assignment order vs `{ }` locals binding | Not present in reviewed paths; `gq-make-id` binds one local per `to` |
| `nip` reversal | `nip` is not used anywhere in `tools/server/` or `server.fs` |
| Escape-free `s\"` compiling empty | Escape-free literals use `s"`; only CRLF-bearing literals use `s\"` |
| `case`/`endcase` default branch with strings | `api-apply-exec-config` uses `case` but its default branch is the bare word `fb-use-auto` — no compiled strings |
| `exit` inside `begin/while/repeat` | Not present in reviewed paths |
| `>r`/`r>` across locals | Present only in the two `catch` cleanup paths, where the intervening words (`free`, `drop`) do not touch locals; covered by the passing stack-balance test |
| `?dup` error-path stack leaks | Fixed in 010B.2 and present in the shipped code |
| Second HTTP status line after SSE headers | Prevented by `gq-headers-sent`; regression test passes |

---

## 5. Engine independence from networking

**Verified: the portable neural engine has acquired no mandatory networking
dependencies.**

- `git diff --stat f68af2a2cd46d5c3119ce4d0d5b45a7c000746de HEAD -- forthbrain.fs src/`
  is **empty**.
- `forthbrain.fs` requires only engine modules (`src/architectures.fs`,
  `src/model-load.fs`, `src/act-contract.fs`, `src/generate-cached.fs`,
  `src/backends.fs`, `src/progress.fs`).
- The only `unix/` requirement under `src/` is `unix/mmap.fs` in `src/brain.fs`
  — memory mapping, not networking.
- No `require`/`include` of socket, httpd, json or libc networking wrappers
  exists in `forthbrain.fs` or `src/`.
- Textual matches for `json` in `src/` are `src/autotune.fs` profile-file
  handling; matches for `bind` are data binding and native-kernel binding, not
  socket `bind`.

**Verified: production neural engine files are unchanged from the pre-server
baseline.** `forthbrain.fs` and all of `src/` are byte-identical to
`f68af2a2cd46d5c3119ce4d0d5b45a7c000746de`. All server code lives in
`server.fs` and `tools/server/` (application), with durable tests in `tests/`.

---

## 6. Architecture verdict

The standalone server is an application-layer consumer of the unmodified
engine. Resource ownership, descriptor handling, exception paths, request
cleanup, sampler restoration, model lifecycle and signal handling are all
implemented with explicit ownership and are covered by durable tests that pass
independently. The 010B.1 corrected libcc diagnosis is reflected in the
shipped transport. No architecture-level or Forth-correctness defect was found.
