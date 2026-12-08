# FORTHBrain — 010B.3: Stateless Request Semantics and Persistent Neural State Reuse

- **Starting commit:** `2a8e8e6d0f053d1ab651cad38c79e750e15c81df` (completed `010B.2` streaming milestone)
- **Server checkpoint commit:** `a27db64feede2d349257805e70e0ffd035d86a01`
- **Hardware:** Apple M3 Max, Gforth 1.0.2, `FORTHBRAIN_LIBDIR=build`, `XDG_CACHE_HOME="$PWD/build/gforth-cache-010b"`
- **Primary Real-Model Target:** `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`--workers 8 --batch 8`)
- **Additional Baseline Target:** `SmolLM2-135M-Instruct-Q4_0.gguf` (`smollm2`)

---

## Executive Summary

The standalone HTTP API server (`server.fs`, `tools/server/api.fs`, `tools/server/signal.fs`) provides logically stateless OpenAI-compatible `POST /v1/chat/completions` semantics backed by FORTHBrain's single persistent sequential neural-state engine (`fb-generate-tokens-incremental` / `cgen-from-tokens-incremental`) with zero server-side shadow cache and zero modifications to engine files (`src/`, `chat/`, `forthbrain.fs`, `architectures/`, `backends/`):

1. **Targeted `010B.3` server corrections (`tools/server/signal.fs`, `tools/server/api.fs`):**
   - Normalized relative and `~/...` `libcc-named-dir` paths in `tools/server/signal.fs` (`(fb-ensure-abs-libcc-dir)`) so cold-cache `XDG_CACHE_HOME` compiles `libgffb-server-sig.so` and handles `SIGTERM` gracefully on both cold and warm runs.
   - Fixed `api-apply-strict` stack underflow and bare trailing `--strict` argument parsing in `tools/server/api.fs`, factored `gq-put-xfb-obj` across non-streaming and `stream_options.include_usage` streaming responses, exposed `chat_serializer` on `/health`, and added `FORTHBRAIN_CHAT_SERIALIZER` for controlled prefix-stability benchmarking.
2. **Reuse validation matrix (`12/12` cases A–L pass) + native template characterization:**
   - Under `Qwen3.5-0.8B`'s native GGUF template (`qwen35-0.8b`), identical `max_tokens=1` repeats (`reused=18/18, new=0`) and assistant-tail extensions reuse state incrementally, while Turn 2 (`[U1, A1, U2]`) intentionally detects `prefix-mismatch` and replays cleanly because the native template strips `<think>\n\n</think>\n\n` from historical assistant turns.
   - Under prefix-preserving serialization (`qwen38-27b --thinking off --preserve on`) and native `smollm2`, growing multi-turn conversations reuse `100%` of the compatible committed prefix across Turns 2–5, and edited/shortened/regenerated/alternating/diverged/multi-token-stopped/cancelled histories replay or invalidate without cross-conversation leakage.
3. **Complete-logit numerical equivalence (`10/10` cases, `248,320` FP32 logits each = `0.0` max abs diff):**
   - All `9` ordinary native scenarios (`cont_t2`, `cont_t5`, `edit_hist`, `shortened`, `regen`, `alt_conv`, `stop_single`, `stop_multi`, `post_cancel`) plus `--strict 8` (`strict_cont`) matched fresh direct-engine `fb-generate-tokens` execution **bit-for-bit** (`0` differing bytes in `993,280`-byte logit dumps and identical committed `context_used` + token IDs).
4. **Five-turn fresh-vs-incremental performance (`Qwen3.5-0.8B`, 3 alternating pairs, SSE `include_usage`):**
   - Logical prompt tokens: `529` -> Reused: `367` (`69.38%` reduction) -> Newly evaluated: `162`.
   - Median client-visible conversation duration: `6,580.789 ms` -> **`2,357.156 ms`** (**`2.792x` faster**); median Turn-5 client TTFC: `2,063.209 ms` -> **`378.468 ms`** (**`5.451x` faster**); median cumulative engine prefill: `6,124.416 ms` -> **`1,904.730 ms`** (**`3.215x` faster**).
5. **Focused regression suite (`23/23` passed in `91.718 s`):** All `16` existing `010B.1`/`010B.2` tests plus `7` new `010B.3` tests pass with zero failures or skipped assertions.

---

## 1. Directly Measured vs. Inferred Distinction

All quantitative findings in this report are **directly measured** from real `gforth server.fs` HTTP/SSE runs, Gforth binary logit dumps (`cgen-logits-buf`, `993,280` bytes), and live `/health` probes captured during `010B.3`. No throughput extrapolation across unmeasured models (such as `Qwen3.8-27B`) is claimed. The broad `318`-test engine regression baseline was not re-run in `010B.3` because no engine files (`src/`, `chat/`, `forthbrain.fs`, `architectures/`, `backends/`) were altered; that full sweep is scheduled in `010B.4`.

---

## 2. Five-Turn Fresh vs. Incremental Performance Comparison (`Qwen3.5-0.8B`)

Full per-run raw data: [`reuse-performance-results.json`](reuse-performance-results.json).
Configuration: `qwen35-0.8b`, `workers=8`, `batch=8`, `context=512`, `temperature=0`, `max_tokens=12`, `stream=true`, `include_usage=true`, `FORTHBRAIN_CHAT_SERIALIZER=qwen38-27b --thinking off --preserve on`, `3` alternating pairs (`fresh` = `--reuse off` vs `inc` = `--reuse on`).

| Turn | Logical `prompt_tokens` | Reused (`inc`) | New (`inc`) | Fresh Client TTFC (ms) | Inc Client TTFC (ms) | Client TTFC Speedup | Fresh Client Req (ms) | Inc Client Req (ms) | Client Req Speedup | Fresh Engine Prefill (ms) | Inc Engine Prefill (ms) | Engine Prefill Speedup | Text Identical |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | `34` | `0` | `34` | `396.254` | `397.824` | `0.996x` | `419.258` | `421.019` | `0.996x` | `391.961` | `392.336` | `0.999x` | `true` |
| 2 | `72` | `35` | `37` | `825.482` | `432.262` | `1.910x` | `872.360` | `479.708` | `1.819x` | `820.133` | `427.604` | `1.918x` | `true` |
| 3 | `101` | `74` | `27` | `1170.774` | `323.961` | `3.614x` | `1435.377` | `586.111` | `2.449x` | `1165.291` | `318.405` | `3.660x` | `true` |
| 4 | `145` | `112` | `33` | `1691.456` | `398.870` | `4.241x` | `1715.336` | `423.321` | `4.052x` | `1685.279` | `393.601` | `4.282x` | `true` |
| 5 | `177` | `146` | `31` | `2063.209` | `378.468` | `5.451x` | `2138.059` | `450.910` | `4.742x` | `2057.205` | `373.358` | `5.510x` | `true` |
| **Total (5 turns)** | **`529`** | **`367`** | **`162`** | — | — | — | **`6580.789`** | **`2357.156`** | **`2.792x`** | **`6124.416`** | **`1904.730`** | **`3.215x`** | **`true`** |

**Supplementary Native Template Reference Measurements (`1` pair each):**
- **`Qwen3.5-0.8B` native `qwen35-0.8b` GGUF template:** `0/492` reused (`0.0%`), `6,154.850 ms` fresh vs `6,120.794 ms` inc (`1.006x`); Turns 2–5 correctly hit `prefix-mismatch` due to historical `<think>\n\n</think>\n\n` stripping.
- **`SmolLM2-135M` native `smollm2` GGUF template:** `437/610` reused (`71.64%`), `4,680.808 ms` fresh vs `1,509.641 ms` inc (`3.101x` client conversation speedup, `5.683x` Turn-5 client TTFC speedup).

---

## 3. Exact-Prefix Matrix, Isolation, Sampling, Capacity & Numerical Parity

- **12-Case Validation Matrix ([`reuse-validation-matrix.json`](reuse-validation-matrix.json), [`conversation-isolation-results.json`](conversation-isolation-results.json)):**
  - **A (5-turn growing):** Turn 1 `empty-state` (`reused=0, new=34`); Turns 2–5 `replayed=false, reason=none` with `reused=35, 74, 112, 146` matching exact prior `context_used`, recalling `"COBALT"`.
  - **B (Identical repeats):** `max_tokens=1` (`B1`) reuses `100%` (`reused=24/24, new=0, prefill_us=0`); `max_tokens=8` (`B2`) detects `prefix-mismatch` (`hlen=30 > np=29`) and replays identically.
  - **C/D/E (Edited history / Shortened / Regenerated):** All detect `prefix-mismatch` (`reused=0`) and recompute solely from supplied messages.
  - **F/G (Alternating `MARBLE-771` vs `QUARTZ-449` / Shared-prefix divergence):** `F` recalls only its own conversation codeword; `G` reuses Branch 1 (`reused=27, new=25`), then cleanly replays Branch 2 (`prefix-mismatch`, replying `"None."`).
  - **H (Streaming/Non-Streaming alternation):** NS Turn 1 -> SSE Turn 2 (`reused=31`) -> NS Turn 3 (`reused=61`) -> SSE Turn 4 (`reused=93`) preserve exact continuity across transport modes.
  - **I (`stop` continuation):** Single-token stop `"-C"` (`A-B`) leaves `"-C"` uncommitted and reuses `28` tokens (`replayed=false`); multi-token boundary stop `"B-C"` (`A-`) trimmed a committed token and cleanly triggers `prefix-mismatch` replay (`replayed=true`).
  - **J (`max_tokens=4` continuation):** Turn 1 `np=25, ng=4, finish_reason="length"` leaves 4th token pending (`context_used=28`); Turn 2 reuses all `28` committed tokens (`reused=28, new=27`).
  - **K/L (Cancel / Failure recovery):** Raw mid-stream TCP disconnect invalidates state -> next continuation and unrelated request both report `state-invalidated` (`reused=0`) before subsequent turns resume reuse (`reused=22`). Malformed JSON (`400`), unsupported `tools` (`400`), unknown model (`404`), and `context_length_exceeded` (`400`) leave prior valid Turn-1 state (`reused=21`) intact.
- **Complete-Logit Numerical Equivalence ([`numerical-equivalence-results.json`](numerical-equivalence-results.json)):**
  - `9` ordinary native cases (`cont_t2`, `cont_t5`, `edit_hist`, `shortened`, `regen`, `alt_conv`, `stop_single`, `stop_multi`, `post_cancel`) plus `--strict 8` (`strict_cont`): all `10` produce `max_abs_diff = 0.0`, identical token IDs, identical `context_used`, and identical SHA-256 against fresh direct-engine `fb-generate-tokens`.
- **Sampling & `--strict 8` Isolation ([`sampling-isolation-results.json`](sampling-isolation-results.json)):**
  - Sampling-only change on `L == np` reuses `22/22` tokens (`prefill_us=0`); Turn 1 greedy -> Turn 2 probabilistic (`temperature=0.9, top_k=25, top_p=0.9, seed=777`) reuses `32` prefix tokens without leaking into subsequent default-greedy requests. `--strict 8` starts cleanly, reports `strict=8` on `/health`, reuses `32` Turn-2 tokens, and matches ordinary Turn-1 output.
- **Token Accounting ([`token-accounting-validation.json`](token-accounting-validation.json)):**
  - Logical `usage.prompt_tokens`, `completion_tokens`, `total_tokens`, and `prompt_tokens_details.cached_tokens` hold identically across non-streaming JSON and SSE `include_usage` chunks (`cached_tokens == x_fb.reused_tokens`, `reused_tokens + new_prompt_tokens == prompt_tokens`).
- **Context Capacity & Overflow ([`context-capacity-validation.json`](context-capacity-validation.json)):**
  - On `--context 96` (`model_metadata=262144`): fits (`np=72`), near-capacity clamped (`np=92, max_tokens=32 -> 5`), exact capacity (`np=96 -> 1`), overflow (`np=97`) returns pre-header JSON HTTP `400 context_length_exceeded` on BOTH `stream: false` and `stream: true`, and subsequent recovery preserves `reused_tokens=96`.

---

## 4. Representative Request/Response Transcripts

**Turn-5 Compatible Incremental Request (`qwen08b_prefix_inc_1`, Turn 5 SSE final usage chunk):**
```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion.chunk",
  "created": 1765224...,
  "model": "qwen35-0.8b",
  "choices": [],
  "usage": {
    "prompt_tokens": 177,
    "completion_tokens": 4,
    "total_tokens": 181,
    "prompt_tokens_details": {"cached_tokens": 146}
  },
  "x_fb": {
    "replayed": false,
    "replay_reason": "none",
    "reused_tokens": 146,
    "new_prompt_tokens": 31,
    "context_used": 180,
    "exec": "native",
    "workers": 8,
    "batch_effective": 8
  }
}
```

**Streaming Overflow Pre-Header Rejection (`--context 96`, `np=97`, `stream: true` -> HTTP `400 application/json`):**
```json
{
  "error": {
    "message": "prompt longer than the engine context capacity",
    "type": "invalid_request_error",
    "param": null,
    "code": "context_length_exceeded"
  }
}
```

---

## 5. Reproduction Commands

```sh
# 1. Combined focused server regression suite (23/23 tests)
FORTHBRAIN_LIBDIR=build XDG_CACHE_HOME="$PWD/build/gforth-cache-010b" \
python3 -m unittest -v \
  tests.test_server_json_010b1 \
  tests.test_server_http_010b1 \
  tests.test_server_inference_010b1 \
  tests.test_server_streaming_fixtures_010b2 \
  tests.test_server_streaming_010b2 \
  tests.test_server_reuse_010b3

# 2. Relative XDG_CACHE_HOME cold-cache libcc probe
rm -rf build/tmp/010b3/cold-cache-probe && \
XDG_CACHE_HOME=build/tmp/010b3/cold-cache-probe \
  /Users/<user>/local/gforth-1.0.2/bin/gforth -e \
  'require tools/server/signal.fs ." DEPTH=" depth . ." FDEPTH=" fdepth . cr bye'
```

---

## 6. Deliverables Index

- [`request-state-design.md`](request-state-design.md) · [`remaining-010b-requirements.md`](remaining-010b-requirements.md)
- [`reuse-validation-matrix.json`](reuse-validation-matrix.json) · [`conversation-isolation-results.json`](conversation-isolation-results.json)
- [`numerical-equivalence-results.json`](numerical-equivalence-results.json) · [`sampling-isolation-results.json`](sampling-isolation-results.json)
- [`token-accounting-validation.json`](token-accounting-validation.json) · [`context-capacity-validation.json`](context-capacity-validation.json)
- [`reuse-performance-results.json`](reuse-performance-results.json) · [`focused-regression-results.json`](focused-regression-results.json)
- [`archive-integrity.json`](archive-integrity.json) · [`../../tests/test_server_reuse_010b3.py`](../../tests/test_server_reuse_010b3.py)
