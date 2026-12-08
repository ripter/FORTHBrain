# FORTHBrain 010B.1 — Server Engineering Takeover and Reliable Inference Foundation

## Summary

Assignment **010B.1** took over the incomplete standalone OpenAI-compatible inference server from the 010B handoff checkpoint (`6a3602d50201125fb5acf449ed6eb12b140f31e3`), assessed all inherited server files, resolved the first-request server exit and underlying transport/API defects, disproved the reported `libcc`/mmap failure myth, and established a reliable standalone server foundation capable of serving repeated HTTP requests and real non-streaming chat inference through the unmodified FORTHBrain engine (`forthbrain.fs`, `src/chat-session.fs`).

- **Original 010B starting commit**: `f68af2a2cd46d5c3119ce4d0d5b45a7c000746de`
- **010B.1 starting commit (handoff HEAD)**: `6a3602d50201125fb5acf449ed6eb12b140f31e3`
- **Foundation fix commit**: `916734b` (on `main`)
- **Production engine modified**: No (`src/` and `forthbrain.fs` untouched; 318/318 broad baseline remains valid and unchanged)

## Key Findings & Fixes

1. **Request-loop crash root cause** (`request-loop-root-cause.md`):
   - Primary crash: `api-run` converted `accept-socket`'s `FILE*` (`afile`) to an integer file descriptor (`afile fileno to cfd`) and passed the integer to `api-serve` → `http-read-request` → `file-set-rcvtimeo` → `af fileno`, causing a `SIGSEGV` (`-9 Invalid memory address`). `server.fs` then suppressed throw `-9` under the mistaken assumption that `-9` meant `SIGTERM`, calling `api-shutdown` and exiting with status `0` after a single connection.
   - Secondary defects blocking any response: reversed `json-finish to ba to bu` in all 8 JSON response emitters, reversed `write-file`/`read-file` argument order in `httpd.fs`, missing `dup` before `api-status$` in `api-respond-error`, FP stack underflow before `cp-temp f!` / `cp-topp f!`, extra `drop` after `api-report-error`, NULL dereferences on omitted JSON fields, shadowed `i` locals inside `?do` loops, and macOS TCP `RST` on early 4xx/5xx responses without draining.
2. **`libcc`/mmap interaction** (`libcc-interaction-assessment.md`):
   - Controlled post-`brain-open` probes (`accept()`, `poll()`, `recv(..., MSG_PEEK|MSG_DONTWAIT)`, `read()`, `write()`, peer-close `POLLHUP`/`recv=0`) all succeeded with exit code `0`.
   - DeepSeek's failing probes were caused by Forth bugs (`pfd-set` reversed `fd`/`events` + local `fd` shadowing `pollfd.fd`; `polldbg8.fs` omitted `or` between `MSG_PEEK` and `MSG_DONTWAIT`; `polldbgB.fs` reversed `accept()` arguments, passing `stdin=0` and hitting macOS `ENOTSOCK=38`).
   - Claimed Gforth 1.0.2 quirks (`nip` reversed, `s\"` empty, `s" "` empty, `flush-file` faulting on piped stdout) were empirically disproven.
3. **Transport & application foundation** (`transport-design.md`, `inherited-implementation-assessment.md`):
   - Replaced the broken `FILE*` transport with clean raw POSIX `fd` transport (`poll`, `accept()`, `read`, `write`, `recv` with `MSG_PEEK | MSG_DONTWAIT`, bounded `fd-drain-brief` on errors, 250ms `fb-accept` poll slices for clean `SIGINT` unwind).
   - Retained and hardened `tools/server/json.fs` (fixed `sbuf-ensure` leak/copy, `sbuf-reset`, `jp->float` uppercase `E`, 4-digit `\u00XX` escaping, `INT64_MIN`, nested parse cleanup, `jn-absent?`, `f-finite?` guard).
   - Fixed `tools/cli/ensure-gforth-libcc.sh` to also symlink `libgfsocket`.

## Validation Summary

- **JSON suite (`tests/test_server_json_010b1.py`)**: **3/3 passed** (UTF-8, surrogate pairs, `\u00XX` control chars, `INT64_MIN`/`INT64_MAX`, floats incl. `1.5E-3`, `NaN`/`Inf`→`null`, malformed rejections with `DEPTH=0`).
- **HTTP & endpoint suite (`tests/test_server_http_010b1.py`, SmolLM2-135M)**: **2/2 test methods (31/31 endpoint/transport checks) passed** (`GET /health`, `GET /v1/models`, 404/405 JSON errors, unknown model 404, validation errors, malformed JSON/HTTP, chunked TE 501, 3× consecutive `413` body-limit checks, abrupt mid-body disconnect, split-packet recovery `200`, clean `SIGINT` shutdown `rc=0`).
- **Real-model inference & numerical parity (`tests/test_server_inference_010b1.py`)**: **2/2 test methods passed**:
  - **Qwen3.5-0.8B** (`--model qwen35-0.8b --context 512 --temperature 0 --max-tokens 16`): repeated `/health` (2×), repeated `/v1/models` (2×), single-turn #1 (`"42"`, 26 prompt / 3 completion tokens), single-turn #2 (`"The planet closest to the Sun is Mercury."`, 23 prompt / 10 completion tokens), multi-turn with `COBALT` recall (`53` prompt / `16` completion tokens), unrelated query immediately after (`x_fb.replayed=true`, `replay_reason="prefix-mismatch"`, `cached_tokens=0`, no bleed), malformed JSON + unknown model + bad HTTP line followed by valid completion (`200`), clean `SIGINT` shutdown (`rc=0`).
  - **Direct-engine numerical parity**: Byte-for-byte identical generated text and exact `prompt_tokens`/`completion_tokens` match across Qwen3.5-0.8B single-turn, multi-turn, and unrelated conversations, plus SmolLM2 smoke parity.

## Exact Startup & Quick Start Commands

Start the server from the repository root:

```sh
FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME=build/gforth-cache-010b \
  /Users/<user>/local/gforth-1.0.2/bin/gforth server.fs \
  --model qwen35-0.8b --port 18632 --context 512
```

Verified `curl` quick start (tested live against `qwen35-0.8b`):

```sh
curl -s http://127.0.0.1:18632/health
curl -s http://127.0.0.1:18632/v1/models
curl -s http://127.0.0.1:18632/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen35-0.8b","messages":[{"role":"user","content":"What is 6 multiplied by 7?"}],"temperature":0,"max_tokens":16}'
```

Run the durable focused regression suite:

```sh
python3 -m unittest \
  tests/test_server_json_010b1.py \
  tests/test_server_http_010b1.py \
  tests/test_server_inference_010b1.py -v
```
