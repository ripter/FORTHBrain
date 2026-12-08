# 010B.1 — Inherited Implementation Assessment

Scope: line-by-line engineering review of DeepSeek V4 Flash's checkpoint (`6a3602d50201125fb5acf449ed6eb12b140f31e3`) across `tools/server/json.fs`, `tools/server/httpd.fs`, `tools/server/api.fs`, `server.fs`, and `tools/cli/ensure-gforth-libcc.sh`.

## Summary Matrix

| Component | Disposition | Inherited Strengths | Defects Found & Action Taken |
|---|---|---|---|
| `tools/server/json.fs` | **Retained & Hardened** | Sound overall recursive-descent AST, UTF-8 + surrogate pair decoding, int64 + binary64 emitter, clean public API. | Fixed `sbuf-ensure` old-buffer leak & copy size, `sbuf-reset` (avoiding leak on repeated `json-begin`/`jp-parse-string`), `jp->float` `swap c!` SIGSEGV on uppercase `E`, 4-digit `\u00XX` control escaping, `INT64_MIN` division (`s>d`→`0`), nested parse error leaks, `json-free` NULL guard, `f-finite?` redefinition warning, added `jn-absent?`. |
| `tools/server/httpd.fs` | **Transport Replaced, Parser Retained & Fixed** | Clean request record structure, `fb-server-bind` loopback setup via `port+family` + `sin_addr`, case-insensitive header lookup, `HTTP/1.1` framing. | Replaced broken `FILE*` I/O (`file-read-some`/`file-write-all` arg reversals) with clean raw POSIX `fd` I/O (`poll`, `accept()`, `read`, `write`, non-consuming `MSG_PEEK \| MSG_DONTWAIT` disconnect check, `fd-drain-brief`). Fixed `HTTP-HDR-CAP` name collision, `inet-aton` unloop/local `i`, `http-hdr-terminated?` trailing LF check, `http-next-line` CR/LF split, error-path heap leaks, `http-respond` space & zero-body guard, `sse-done` stack order. |
| `tools/server/api.fs` | **Retained & Corrected** | Good OpenAI endpoint structure, sampler snapshot/restore design, `api-map-diag` prefix table, `chat-session.fs` integration, `x_fb` observability. | Fixed `api-run` `fd`-vs-`FILE*` crash, all 8 reversed `json-finish to ba to bu` pairs, missing `dup` before `api-status$`, FP stack underflow (`fdup`) before `cp-temp`/`cp-topp f!`, extra `drop` after `api-report-error`, 5 shadowed `i` locals, NULL derefs via `jn-absent?`, reversed `api-opt-i64` `{ lo hi flag }` unpacking, global `cfg-max-tokens` mutation, `api-apply-sampling` sentinel bug, `gq-samp-snapshot` placement, `cfg-init`/`gq-make-id`/`cfg-env-*`/`cfg-arg-*` stack leaks & `fb-seed` 1-cell fix, `cfg-stop-buf` stride bug, `chat-init` serializer settings wipe, `api-apply-profile` `qwen` prefix match, `api-map-diag` `"json:"`/413/501/408 rules, `api-route` JSON 404/405 & `GET /health` enforcement. |
| `server.fs` | **Retained & Corrected** | Clean entry point, `FORTHBRAIN_LIBDIR` auto-default, `server-main` `catch` structure. | Removed `-9` (`Invalid memory address`) from signal suppression (only `-28 User interrupt` is a clean `SIGINT` unwind); added `stdout flush-file drop` and nonzero exit `1 (bye)` on fatal startup/runtime throws. |
| `tools/cli/ensure-gforth-libcc.sh` | **Retained & Extended** | Clean cache symlink preflight for Gforth `libcc-named` libraries. | Added `libgfsocket` alongside `libgflibc`, `libgfpthread`, `libgfmmap`, eliminating `dlopen` search noise on startup. |

## What Was Not Rewritten

- The overall server architecture (`server.fs` → `api.fs` → `httpd.fs` → `json.fs` → unmodified `forthbrain.fs` + `src/chat-session.fs`) was sound and retained intact.
- The JSON parser/emitter design, `fb-server-bind`, `api-map-diag` diagnostic mapping structure, and OpenAI JSON schema layout were retained and fixed in place rather than rewritten from scratch.
