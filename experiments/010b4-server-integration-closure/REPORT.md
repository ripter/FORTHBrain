# FORTHBrain — 010B.4: Real-Model Server Integration, Client Readiness and Final Validation

- **Starting commit:** `84d4f6ad54362a6a0f6f2ab8fd225133111f94b0` (`010B.3`)
- **Checkpoint commit 1 (CLI options, launcher, client tests):** `d3643ef5ad370269aba7d0e917c4d2f385fbfc99`
- **Checkpoint commit 2 (user docs):** `391cf7e64fa723d8c4074e8c060d2dc315c866e5`
- **Hardware & Runtime:** Apple M3 Max, macOS Darwin ARM64, Gforth `1.0.2` (`gforth-fast`), `FORTHBRAIN_LIBDIR="$PWD/build"`, `XDG_CACHE_HOME="$PWD/build/gforth-cache-010b"`, `OPENBLAS_NUM_THREADS=1`

---

## Executive Summary

Milestone **010B.4** completes real-model `Qwen3.8-27B` integration, ordinary HTTP and live SillyTavern compatibility, user-facing documentation, and full regression closure for FORTHBrain's standalone OpenAI-compatible HTTP/1.1 + SSE inference server (`server.fs`, [`tools/server/run-server.sh`](../../tools/server/run-server.sh)) without modifying engine sources (`forthbrain.fs`, `src/`, `chat/`, `architectures/`, `backends/`):

1. **Minimal server polish & launcher ([`tools/server/api.fs`](../../tools/server/api.fs), [`tools/server/run-server.sh`](../../tools/server/run-server.sh)):**
   - Added `--chat-serializer <id>` (with `FORTHBRAIN_CHAT_SERIALIZER`), added `qwen35-27b` shortcut alias alongside canonical `qwen38-27b`, factored `api-require-unit` to validate neutral `repetition_penalty = 1.0` alongside `repeat_penalty = 1.0`, and created a minimal POSIX launcher (`run-server.sh`).
2. **Real-model `Qwen3.8-27B` startup, inference & `--strict 10` ([`qwen27b-server-validation.json`](qwen27b-server-validation.json)):**
   - Validated `Qwen3.8-27B` (`10` workers, batch `8`, `context=512`, `--thinking off --preserve on`, `chat_serializer="qwen38-27b"`), `GET /health`, `GET /v1/models`, non-streaming Turn 1 (`OK.`, `2` committed decode steps), streaming Turn 2 (`42.`, `3` deltas, `reused=38`, `3` committed decode steps) & Turn 3 (`COBALT.`, `7` deltas, `reused=71`), unrelated `prefix-mismatch` replay (`YES.`), rejection recovery (`400, 400` -> `DONE` reusing `22` tokens), streaming disconnect cancellation recovery (`state-invalidated` -> `OK.`), clean `SIGTERM` (`rc = 0`), plus bounded `--strict 10` Turn 1 + Turn 2 incremental reuse (`reused=27`).
3. **Complete-logit FP32 equivalence on `Qwen3.8-27B` ([`numerical-equivalence-results.json`](numerical-equivalence-results.json)):**
   - `5/5` server-driven vs. fresh direct-engine `fb-generate-tokens` comparisons across `248,320` FP32 logits (`993,280` bytes each), all exercising `2–3` committed decode steps (`non_stream_vs_fresh_direct`, `stream_vs_fresh_direct`, `compatible_incremental_t2_vs_fresh_direct`, `incompatible_history_replay_vs_fresh_direct`, `post_cancel_recovery_vs_fresh_direct`): **`max_abs_diff = 0.0`, `0` differing bytes**, identical token IDs and SHA-256 digests.
4. **Bounded 4-turn `Qwen3.8-27B` reuse benchmark ([`qwen27b-reuse-performance.json`](qwen27b-reuse-performance.json)):**
   - `347` logical prompt tokens -> **`220` reused (`63.4%` reduction)** -> `127` newly prefilled tokens (`11` committed decode steps, identical turn outputs, `"COBALT"` recalled).
   - Total client conversation duration dropped from **`31,948.274 ms` (`--reuse off`) to `14,197.708 ms` (`--reuse on`, `2.25x` faster)**; cumulative engine prefill dropped from **`28,685.423 ms` to `10,963.171 ms` (`2.617x` faster)**.
5. **Live isolated SillyTavern `v1.19.1` & ordinary HTTP clients ([`client-compatibility-results.json`](client-compatibility-results.json)):**
   - Verified isolated SillyTavern `v1.19.1` (`/api/backends/chat-completions/status` discovery, non-streaming Turn 1, multi-turn SSE Turn 2 streaming `6` deltas -> `"COBALT"` + `[DONE]`, unsupported `presence_penalty: 0.5` error propagation, SillyTavern repo completely untouched), plus `curl`, Python `requests`, Python `httpx` (sync + streaming), and concurrent single-flight queuing.
6. **Documentation & regression closure:**
   - Added [`docs/sillytavern.md`](../../docs/sillytavern.md) and updated [`README.md`](../../README.md) with copy-ready startup commands and `curl` examples.
   - **Focused server regression ([`focused-regression-results.json`](focused-regression-results.json)):** **`27/27` passed (`111.489 s`)**.
   - **Full broad regression ([`broad-regression-results.json`](broad-regression-results.json)):** **`345/345` discovered, executed, and passed (`0` failed, `0` errors, `0` skipped, exit status `0`, `1983.174 s`) across `62` test modules**.

---

## 1. Copy-Ready `Qwen3.8-27B` Startup Command & SillyTavern Settings

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --port 18632 \
  --workers 10 \
  --batch 8 \
  --context 2048 \
  --thinking off \
  --preserve on \
  --max-tokens 256
```

**SillyTavern (`API Connections` -> `Chat Completion`):**
- **Chat Completion Source:** `Custom (OpenAI-compatible)`
- **Custom Endpoint (Base URL):** `http://127.0.0.1:18632/v1`
- **Custom API Key:** blank or dummy string (e.g. `forthbrain`)
- **Model ID:** `qwen38-27b`
- **Streaming:** `On` · **Context:** `<= 2048` · **Max Response:** `128`–`512`
- **Neutral-only settings:** `frequency_penalty = 0`, `presence_penalty = 0`, `min_p = 0`, `repetition_penalty = 1.0`, `repeat_penalty = 1.0` · **Disabled:** `logit_bias`, `logprobs`, function/tool calling, images.

---

## 2. Qwen3.8-27B Real-Model Validation & Parity Summary

### Bounded 4-Turn Fresh vs. Incremental Reuse (`Qwen3.8-27B`, 10w / b8 / cap 512 / max_tokens 6)

| Turn | Prompt Tokens | Reused (`inc`) | New (`inc`) | Committed Decode Steps | Fresh Client TTFC (ms) | Inc Client TTFC (ms) | Fresh Client Req (ms) | Inc Client Req (ms) | Reply |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `36` | `0` | `36` | `2` | `3009.594` | `3046.373` | `3604.198` | `3639.168` | `OK.` |
| 2 | `74` | `38` | `36` | `3` | `6260.206` | `3174.060` | `7136.883` | `4063.712` | `32.` |
| 3 | `103` | `77` | `26` | `2` | `8435.084` | `2353.191` | `9031.053` | `2947.213` | `Clear blue` |
| 4 | `134` | `105` | `29` | `4` | `10985.993` | `2395.523` | `12175.859` | `3547.327` | `COBALT.` |
| **Total** | **`347`** | **`220`** | **`127`** | **`11`** | — | — | **`31948.274`** | **`14197.708` (`2.25x`)** | **Identical** |

*(Engine prefill cumulative dropped from `28,685.423 ms` to `10,963.171 ms`, **`2.617x`** speedup. Measurement reflects this bounded 4-turn deterministic workload on M3 Max, not a universal hardware claim.)*

### Complete-Logit Equivalence (`248,320` FP32 Logits = `993,280` B Each)

| Comparison | Prompt / Used / Decode Steps | Server Replay State | Token IDs Matched | Max Abs Diff |
|---|---|---|---:|---:|
| `non_stream_vs_fresh_direct` | `32` / `34` / `2` | `replayed=true (empty-state)` | `[3793, 13, 248046]` | **`0.0`** |
| `stream_vs_fresh_direct` | `32` / `34` / `2` | `replayed=true (empty-state)` | `[3793, 13, 248046]` | **`0.0`** |
| `compatible_incremental_t2_vs_fresh_direct` | `63` / `66` / `3` | `replayed=false, reused=34` | `[8023, 33, 34643, 13]` | **`0.0`** |
| `incompatible_history_replay_vs_fresh_direct` | `62` / `65` / `3` | `replayed=true (prefix-mismatch)` | `[50, 1655, 3635, 13]` | **`0.0`** |
| `post_cancel_recovery_vs_fresh_direct` | `62` / `65` / `3` | `replayed=true (state-invalidated)` | `[50, 1655, 3635, 13]` | **`0.0`** |

---

## 3. Client Verification Distinction & Protocol Transcripts

- **Actual client integration exercised directly:** Live isolated **SillyTavern `v1.19.1`** (`/api/backends/chat-completions/status` + `/generate` non-stream and SSE stream against `qwen35-0.8b`), `curl`, Python `requests`, and Python `httpx` (sync + streaming + concurrent single-flight queuing).
- **Not installed locally / protocol-tested via raw HTTP instead:** Official `openai` Python SDK package (`openai_sdk_installed: false`).
- **Directly measured vs. protocol-only:** `Qwen3.8-27B` was tested directly over HTTP/SSE, loopback `api-chat-json` dumps, and `--strict 10`; live SillyTavern was exercised against `Qwen3.5-0.8B` (using the same HTTP/SSE server and `qwen38-27b` serializer), while 27B SillyTavern UI clicking awaits the owner's session.

**Representative SillyTavern SSE Turn-2 Request & Stream (`qwen35-0.8b`, `v1.19.1`):**
- Request to SillyTavern `POST /api/backends/chat-completions/generate`: `chat_completion_source: "custom"`, `model: "qwen35-0.8b"`, `stream: true`, `presence_penalty: 0`, `frequency_penalty: 0`, `top_p: 0.95`, `top_k: 40`.
- Received deltas (`6` SSE chunks): `["CO", "B", "ALT", ...]` -> `"COBALT"`, terminated cleanly by `data: [DONE]`.

---

## 4. Reproduction Commands & Deliverables

```sh
# 1. Focused server regression suite (27/27 tests)
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-010b" OPENBLAS_NUM_THREADS=1 \
python3 -m unittest -v \
  tests.test_server_json_010b1 tests.test_server_http_010b1 \
  tests.test_server_inference_010b1 tests.test_server_streaming_fixtures_010b2 \
  tests.test_server_streaming_010b2 tests.test_server_reuse_010b3 \
  tests.test_server_client_010b4

# 2. Full broad regression suite (345/345 tests across 62 modules)
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-010b" OPENBLAS_NUM_THREADS=1 \
python3 -m unittest discover -s tests -v
```

### Archive Index
- [`REPORT.md`](REPORT.md) · [`original-010b-requirements-disposition.md`](original-010b-requirements-disposition.md)
- [`api-compatibility-matrix.md`](api-compatibility-matrix.md) · [`serializer-behavior.md`](serializer-behavior.md)
- [`verified-quick-start.md`](verified-quick-start.md) · [`sillytavern-connection-guide.md`](sillytavern-connection-guide.md)
- [`remaining-limitations.md`](remaining-limitations.md) · [`archive-integrity.json`](archive-integrity.json)
- [`qwen27b-server-validation.json`](qwen27b-server-validation.json) · [`numerical-equivalence-results.json`](numerical-equivalence-results.json)
- [`qwen27b-reuse-performance.json`](qwen27b-reuse-performance.json) · [`client-compatibility-results.json`](client-compatibility-results.json)
- [`process-lifecycle-validation.json`](process-lifecycle-validation.json) · [`focused-regression-results.json`](focused-regression-results.json)
- [`broad-regression-results.json`](broad-regression-results.json)
