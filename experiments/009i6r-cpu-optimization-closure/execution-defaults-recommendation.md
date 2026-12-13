# 009I.6.R — Execution Configuration and Defaults Recommendation

**No production default was changed by this review.** The compiled default remains
`incumbent` for elementwise/normalization and for GEMM. This document records what was
verified, what the evidence supports, and copy-ready commands.

**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic model or subagent.

## 1. Selection mechanisms (verified)

| Surface | Selection | Verification |
|---|---|---|
| CLI | `/elem [incumbent\|native]`, `/gemm [incumbent\|r002]`, `/strict [N]` | `tests.test_009i6_native_elementwise.test_05_cli_elem_selection_and_domain_guards` (focused regression): shows `elem: incumbent`, accepts `/elem native`, restores with `/elem incumbent`, rejects `/elem native` under `/portable` and under `/profile reference`. |
| Server | `--elem incumbent\|native`, `--gemm incumbent\|r002`, `FORTHBRAIN_ELEM`, `FORTHBRAIN_GEMM` | This review's server run (`logs/server-bench-009i6r.log`, `independent-performance-results.json`): `GET /health` reported `elem=incumbent/gemm=incumbent`, `elem=native/gemm=incumbent`, `elem=native/gemm=r002` for the three configurations, and all three produced identical Turn 1 and Turn 2 text. `test_06` covers rejection of `--backend portable --elem native`. |
| Forth | `forthbrain-elem-on` / `forthbrain-elem-off` | `tests/elem-contract-009i6.fs` binding-identity checks (PASS). |
| Composition | elem native composes with `nw ∈ {1, N}`, `--gemm incumbent\|r002`, `--strict` | 0-byte parity in the 0.8B matrix (`nw ∈ {1,8,10}` × 3 GEMM configurations) and in the 27B run (elem, r002+elem, strict+r002+elem, B=1, B=16). |

## 2. Evidence by model configuration

| Model (workers, batch) | Configuration | Prefill (median) | vs incumbent | Decode | vs incumbent | Parity |
|---|---|---:|---:|---:|---:|---|
| Qwen3.5-0.8B (8, 8), card 185 tok | incumbent | 1,048.1 ms | — | 71.6 tok/s | — | reference |
| | `--elem native` | 703.6 ms | **1.490×** | 80.4 tok/s | 1.122× | 0 bytes |
| | `--gemm r002` only | 1,032.5 ms | 1.015× | 71.6 tok/s | 1.000× | 0 bytes |
| | `--gemm r002 --elem native` | 670.6 ms | **1.563×** | 80.4 tok/s | 1.122× | 0 bytes |
| | `--strict 8 --gemm r002 --elem native` | 668.5 ms | 1.568× | 82.8 tok/s | 1.156× | 0 bytes |
| Qwen3.5-0.8B (8, 8), long 330 tok | incumbent | 1,927.8 ms | — | 69.6 tok/s | — | reference |
| | `--elem native` | 1,326.3 ms | **1.453×** | 78.0 tok/s | 1.122× | 0 bytes |
| | `--gemm r002 --elem native` | 1,283.8 ms | **1.502×** | 77.6 tok/s | 1.114× | 0 bytes |
| Qwen3.8-27B (10, 8), W3 55 tok | incumbent | 3,930.9 / 3,955.9 ms (runs A/B) | — | 3.72–3.74 tok/s | — | reference |
| | `--elem native` | 2,987.2 / 3,102.8 ms | **1.316× / 1.275×** | 4.04–4.09 tok/s | 1.09–1.10× | 0 bytes |
| | `--gemm r002 --elem native` | 2,917.3 / 3,028.6 ms | **1.347× / 1.306×** | 4.05–4.10 tok/s | 1.09–1.10× | 0 bytes |
| Qwen3.8-27B (10, 8), card 185 tok | incumbent | 13,528.9 / 13,600.3 ms | — | 3.67–3.69 tok/s | — | reference |
| | `--elem native` | 10,263.5 / 10,845.2 ms | **1.318× / 1.254×** | 3.98–4.04 tok/s | 1.09× | 0 bytes |
| | `--gemm r002 --elem native` | 10,187.0 / 10,573.8 ms | **1.328× / 1.286×** | 4.00–4.04 tok/s | 1.09× | 0 bytes |
| SmolLM2-135M | `--elem native` | not measured | — | not measured | — | 5/5 logit cases, 0 bytes |

Sources: `independent-performance-results.json`; raw logs `logs/small-model-bench-009i6r.log`,
`logs/qwen27b-qualification-009i6r.log`, `logs/server-bench-009i6r.log`.

## 3. Recommendation

1. **`--elem native` is justified as the recommended configuration for both supported Qwen
   configurations** (Qwen3.5-0.8B and Qwen3.8-27B). It is bit-identical to the incumbent in
   598 archived operation cases, a new 106-case / 225,218-element adversarial check, 33
   complete-logit cases on the 0.8B, 5 on SmolLM2 and 14 on the 27B (twice), and it delivers
   1.45–1.49× (0.8B) and 1.25–1.32× (27B) prefill and 1.09–1.12× decode on a clean host.
2. **`--gemm r002` is a small additional gain and should stay opt-in.** On top of native
   elementwise it adds 5.0 % (0.8B card), 3.4 % (0.8B long), 2.4 % (27B W3, run A) and 0.8 %
   (27B card, run A) of prefill and no decode gain. Alone on the 0.8B it is within noise (1.015×).
3. **`--strict` is not recommended as a default.** Its incremental decode gain on the 0.8B
   (82.8 vs 80.4 tok/s) is small and it was not measured on the 27B in this review.
4. **SmolLM2-135M: no performance claim.** Native elementwise is numerically verified there,
   but no benchmark was run; the README must not imply a speedup for that configuration.
5. **On changing the default (owner decision, not made here):** the evidence would support
   making native elementwise the default for the two supported Qwen configurations in the
   developer preview, with `/elem incumbent` and `--elem incumbent` as the opt-out. Arguments
   for waiting: the default path is the most exercised by the 364-test regression, the kernels
   are new, and a default change is a production change that should be followed by a full broad
   regression under the new default. Arguments for changing: the output is bit-identical by
   construction, the speedup is large for the owner's primary usability bottleneck (prefill),
   and every public performance number would otherwise need an opt-in flag in its
   reproduction command. **Recommendation: decide in 011A; if adopted, re-run the broad
   regression with the new default before release.**

## 4. Copy-ready startup commands

Common environment (repository root):

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1
```

### 4.1 SmolLM2-135M — smallest model, no native libraries required (portable)

```sh
./tools/server/run-server.sh \
  --model smollm2 \
  --backend portable \
  --context 512 \
  --max-tokens 64 \
  --port 18632
```

The model file `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` must be downloaded first (URL
and SHA-256 are in `README.md`). For native elementwise on SmolLM2 add `--backend native
--elem native` (numerically verified; performance not measured).

### 4.2 Qwen3.5-0.8B — small native model (about 1.2 GB)

Server (the configuration exercised by this review's server run):

```sh
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 1024 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --chat-serializer qwen38-27b \
  --max-tokens 512 \
  --log-stats \
  --port 18632
```

CLI:

```sh
gforth-fast cli.fs
# fb> /load qwen35-0.8b
# fb> /workers 8
# fb> /batch 8
# fb> /gemm r002
# fb> /elem native
# fb> /ops
```

`--model qwen35-0.8b` resolves through `FORTHBRAIN_QWEN35_08B` or a recorded developer path;
on another machine pass the GGUF path directly.

### 4.3 Qwen3.8-27B — owner's production configuration

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --context 16384 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --max-tokens 512 \
  --log-stats \
  --port 18632
```

This preserves the owner's settings: port 18632, context 16384, 10 workers, batch 8, thinking
off, preserve on, maximum response 512, statistics enabled. Port 18632 was verified free on
this host during the review; the owner's `llama-server` on 8080 was not touched. `--model
qwen38-27b` resolves through `FORTHBRAIN_QWEN38_27B` or the recorded developer path.

### 4.4 Portable execution

```sh
FORTHBRAIN_PORTABLE_CORE=1 gforth-fast cli.fs        # or: /portable inside the CLI
./tools/server/run-server.sh --model smollm2 --backend portable --context 512 --max-tokens 64
```

### 4.5 Native ARM64 execution (explicit)

```sh
gforth-fast cli.fs
# fb> /native
# fb> /load qwen35-0.8b
# fb> /workers 8
# fb> /batch 8
# fb> /gemm r002
# fb> /elem native
# fb> /ops        # shows the active numerical bindings
```

### 4.6 Standalone server (generic)

```sh
./tools/server/run-server.sh --help
./tools/server/run-server.sh --model <name-or-gguf-path> --workers 8 --batch 8 --context 4096 \
  --gemm r002 --elem native --thinking off --preserve on --log-stats --port 18632
curl -s http://127.0.0.1:18632/health
```

## 5. Unverified combinations (explicit)

| Combination | Status |
|---|---|
| 27B with `--context 16384` **and** `--elem native` | Not run in this review (the bounded 27B validation used `--context 4096`). Numerically the capacity does not change logits (010C.2.R verified capacity-independent logits at 512/4096/16384 under the incumbent path). |
| 27B with `--strict` | One W3 prefill case (`strictr002elem.w3.pre`, 0 bytes) in this review; no 27B timing. |
| 27B portable fallback | Not run (impractical); verified on 0.8B and SmolLM2. |
| 27B with `nw = 1` | Not run in this review; covered on the 0.8B. |
| SmolLM2 with `--elem native` performance | Not measured. |
| SmolLM2 with `--gemm r002` | Not exercised. The 009I.6 server change that preloads the native backend when `forthbrain-elem-on` is undefined also applies to strict/gemm-only requests, so `--model smollm2 --gemm r002` may now be accepted where it previously failed closed; this path has no test. |
| Qwen3.5-0.8B at `--context 16384` with `--gemm r002 --elem native` | Not benchmarked (the server run used 1024). |
| `--elem native` on a non-Apple host | Not applicable: the words exist only in `backends/apple-arm64`; the CLI and server reject the selection when the native backend is inactive. |
| Any native selection on a host where the native binding libraries cannot be linked | The CLI and server do not fall back to portable; the load fails (`developer-preview-readiness.md`, RB-1). |
