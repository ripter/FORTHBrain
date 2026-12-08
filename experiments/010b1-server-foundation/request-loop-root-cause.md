# 010B.1 — Request-Loop Failure Root Cause Analysis

## Before-Fix Reproduction (`6a3602d`)

Reproduced on unmodified `HEAD` `6a3602d50201125fb5acf449ed6eb12b140f31e3` with:

```sh
FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME=build/gforth-cache-010b TERM=dumb \
  /Users/<user>/local/gforth-1.0.2/bin/gforth server.fs --model smollm2 --port <port>
```

Observed behavior (`build/tmp/010b1/logs/before-fix-repro.json`):
1. Server printed its startup banner (unflushed).
2. First request (`GET /health`) failed immediately with `ConnectionResetError: [Errno 54] Connection reset by peer`.
3. Server exited silently with `returncode: 0` and stdout ending with `server shutdown complete` (no error message printed).
4. Second request (`GET /health`) failed with `URLError: <urlopen error [Errno 61] Connection refused>`.

## Primary Root Cause Chain

1. **Type mismatch at the accept boundary (`tools/server/api.fs:1613-1615` in `6a3602d`)**:
   - `api-run` called `lfd fb-accept-file to afile` (returning a C `FILE*` pointer), then converted it via `afile fileno to cfd` (an integer fd, e.g. `8`), and passed `cfd` to `api-serve`.
   - `api-serve` passed `cfd` (`8`) to `http-read-request ( afile -- hq )` → `file-set-rcvtimeo` → `af fileno`.
   - Calling `fileno()` on integer `8` dereferenced memory address `0x8`, raising `SIGSEGV`, which Gforth caught as Forth throw code **`-9` (`Invalid memory address`)**.
2. **Error suppression in `server.fs:39` in `6a3602d`**:
   - `server-main` caught throw `-9` from `api-run` and checked:
     `c3 -28 = c3 -9 = or 0= if c3 error$ type cr then`
   - DeepSeek misidentified `-9` as POSIX `SIGKILL`/`SIGTERM`. In ANS Forth / Gforth, `-9` is `Invalid memory address` (`-28` is `User interrupt`). Thus `server-main` silenced the crash, called `api-shutdown`, and exited `0`.

## Secondary Bugs Uncovered Behind the Primary Crash

Even once `api-run` was fixed, 8 additional crash/failure bugs blocked the request path:
1. **Reversed `json-finish to ba to bu`** at all 8 JSON emission sites in `api.fs` (`gq-sse-delta`, `gq-sse-final`, `api-respond-error`, `api-health`, `api-models`, `gq-sse-role`, `gq-sse-usage-chunk`, `gq-respond-json`): Gforth `to` pops TOS first, so `to ba to bu` stored `u` (length) into `ba` (address) and `a` (address) into `bu`, causing `SIGSEGV` on every JSON response.
2. **Missing `dup` before `api-status$`** in `api-respond-error`: `fd st api-status$` consumed `st`, shifting all remaining arguments and causing stack underflow / garbage `fd` on every JSON error response.
3. **FP stack underflow in `api-chat-impl`**: `f0<` (temperature) and `1e f>` (top_p) consumed the float before `cp-temp f!` / `cp-topp f!`, throwing `-9 Invalid memory address` on the very first chat completion request.
4. **Reversed `read-file`/`write-file` arguments** in `httpd.fs` (`af buf n read-file` instead of `buf n af read-file`).
5. **Extra `drop` after `api-report-error`** in `api-serve` and `api-chat-json` (`api-report-error` has effect `( fd code -- )`), causing stack underflow (`-4`) to escape `api-serve` and kill `api-run`.
6. **Non-short-circuiting NULL dereferences** (`0 jn-null?` / `0 jn-type@`) on omitted optional JSON fields (`presence_penalty`, `frequency_penalty`, `min_p`, `temperature`, `top_p`, `model`, `role`, `messages`).
7. **Local `i` shadowing `?do` loop index `i`** in 5 `api.fs` words and `httpd.fs` `inet-aton`.
8. **MacOS TCP `RST` race on early `413` responses**: fixed via `fd-drain-brief` on error responses before `fd-close`.

## After-Fix Verification

- `api-run` now runs with raw POSIX `cfd`, logs any unexpected non-`-28` errors without exiting the loop, and closes `cfd` on every path.
- `server.fs` no longer suppresses `-9`; only `-28` (`SIGINT`) exits cleanly (`rc=0`), while fatal errors print code + `error$` and exit `1`.
- Verified live across repeated `/health`, `/v1/models`, valid chat completions, malformed JSON (`400`), unknown model (`404`), malformed HTTP (`400`), oversized body (`413`), abrupt client disconnect, split-packet delivery, and clean `SIGINT` shutdown on both SmolLM2-135M and Qwen3.5-0.8B.
