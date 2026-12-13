# 009I.6.R — Demonstration Readiness

Three short public demonstrations were assessed. For each: existing implementation, required
model, exact commands, expected observable behavior, evidence, and remaining verification.
Small models are preferred so that users without 128 GB can participate.

**Model used for this review:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no
Claude/Anthropic model or subagent.

## 0. Models

| Model | Size | Digest (verified in this review) | Source documented? | Suitable for |
|---|---:|---|---|---|
| SmolLM2-135M-Instruct-Q4_0.gguf | 91.9 MB | `bcc3af28…` (matches README) | Yes — pinned URL in `README.md` | A, B (connection path), C |
| Qwen3.5-0.8B-UD-Q8_K_XL.gguf | 1.19 GB | `167183ae…` (matches README) | No URL in the repository | A, B (recommended) |
| Qwen3.8-27B-UD-Q8_K_XL.gguf | 31.46 GB | `af36ecb6…` (matches README) | No URL in the repository | Owner-class hosts only |

## A. Running a local LLM with FORTHBrain's own inference engine

| Item | Content |
|---|---|
| Existing implementation | `forthbrain.fs` (engine), `cli.fs` + `tools/cli/` (interactive CLI), `src/generate-cached.fs`, `src/chat-session.fs`, `chat/` serializers, `examples/`. |
| Required model | SmolLM2-135M (92 MB). Optional: Qwen3.5-0.8B (1.19 GB). |
| Commands | See below. |
| Expected observable behavior | Banner `FORTHBrain — The programmable neural computer.`; `model loaded: build/models/SmolLM2-135M-Instruct-Q4_0.gguf`; `profile: default  backend: PORTABLE / CPU` or `NATIVE / NEON`; a reply (in the review's clean-clone run: `Hello. I'm a helpful AI assistant`); `/stats` reports prompt tokens, prefill, TTFT and decode rate; `/ops` lists the active numerical bindings (with `/elem native`: `op-rmsnorm -> rms-norm-f32-forth-neon`, `op-silu-mul -> silu-mul-f32-forth-neon`, `op-vec-add -> vec-add-f32-forth-neon`). |
| Evidence | Clean-clone runs `logs/fresh-clone-cli-portable.log`, `logs/fresh-clone-cli-native.log`; `experiments/009g3-qwen-generation-cli/`, `010a-unified-model-loading/`, `010c2-dynamic-context-capacity/`; this review's `independent-performance-results.json`. |
| Remaining verification | (1) The README download URL was not fetched in this review. (2) On a checkout without a native build the default CLI mode fails to load (`developer-preview-readiness.md` RB-1); until that is fixed the demo instructions must either require the complete build or set `FORTHBRAIN_PORTABLE_CORE=1`. |

```sh
mkdir -p build/models
curl -L -o build/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"
shasum -a 256 build/models/SmolLM2-135M-Instruct-Q4_0.gguf   # bcc3af28…

export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" OPENBLAS_NUM_THREADS=1
gforth-fast cli.fs
# fb> /load smollm2
# fb> /temperature 0
# fb> /max-tokens 24
# fb> /stats on
# fb> Hello
# fb> /ops
# fb> /elem native        (after the complete native build; then /ops again)
```

## B. Connecting SillyTavern to FORTHBrain's standalone server

| Item | Content |
|---|---|
| Existing implementation | `server.fs`, `tools/server/run-server.sh`, `tools/server/api.fs` (OpenAI-compatible HTTP/1.1 + SSE), `docs/sillytavern.md`; tests `tests/test_server_compat_010c1.py`, `tests/test_server_reuse_010b3.py`, `tests/test_dynamic_context_010c2.py`. |
| Required model | Qwen3.5-0.8B recommended (1.19 GB). SmolLM2-135M works for the connection path (max context 4096, sequential prefill, weaker output). Qwen3.8-27B for 128 GB hosts. |
| Commands | Server: see below. SillyTavern: API `Chat Completion`; source `Custom (OpenAI-compatible)`; base URL `http://127.0.0.1:18632/v1`; API key empty or any dummy string; model ID `qwen35-0.8b` (or `smollm2`); streaming on; Context Size slightly below `--context`; Max Response 128–512; Temperature ≥ 0; Top P 0.9–0.95; Top K 0–40; Seed any; stop strings allowed; penalties neutral. |
| Expected observable behavior | Banner with `listening: http://127.0.0.1:18632`, backend, workers, batch, context capacity; `GET /health` returns `{"status":"ok","ready":true,…}` with `model.elem` and `model.gemm`; **Connect** succeeds and the model list populates; replies stream token by token; a `[stats]` line per request (`--log-stats`) showing `reused > 0` and `replay=False` on the second turn when the prefix is unchanged; HTTP 400 with a JSON error for unsupported sampler parameters. |
| Evidence | `experiments/010b1-server-foundation/` … `010b4-server-integration-closure/`, `010br-server-verification/`, `010c1-conversation-compatibility/` (validated with SillyTavern 1.19.1), `010c2-dynamic-context-capacity/`; this review's server run (`logs/server-bench-009i6r.log`: identical Turn 1/Turn 2 text across three kernel configurations, `reused=193 new=31 replayed=False`) and the clean-clone smoke test (`logs/fresh-clone-server-portable-fullbuild.log`: `/health` ok, chat completion returned). |
| Remaining verification | (1) The SillyTavern UI itself was not exercised in this review; the 010C.1 validation is the evidence. (2) RB-1: without a native build the portable server fails to start; the demo must use a complete build until that is fixed. (3) A Qwen3.5-0.8B source URL is needed for users to obtain the model. |

```sh
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 4096 \
  --gemm r002 \
  --elem native \
  --thinking off \
  --preserve on \
  --chat-serializer qwen38-27b \
  --max-tokens 512 \
  --log-stats \
  --port 18632
```

Smallest variant (after the complete build): `--model smollm2 --backend portable --context 512 --max-tokens 64`.

## C. Inspecting or intervening in neural activations

| Item | Content |
|---|---|
| Existing implementation | `src/act-probe.fs` (`act-obs-enable`, `act-obs@`, `act-int-set`, `act-int-val!`, `act-int-clear`, `act-restore`, `act-info`), `src/act-contract.fs`. There are no CLI commands; use a script or the `/forth` REPL. The archived example `examples/activation-research-demo.fs` **no longer loads at HEAD** (undefined word `cgen-fmt-buf`). The review's probe `probes/009i6r-activation-feasibility.fs` uses the current engine API and passes. |
| Required model | SmolLM2-135M (the probe observes block 22, element 75 of the SwiGLU intermediate). |
| Commands | `FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" OPENBLAS_NUM_THREADS=1 TERM=xterm-256color gforth-fast experiments/009i6r-cpu-optimization-closure/probes/009i6r-activation-feasibility.fs` (complete native build required). |
| Expected observable behavior (observed in this review) | `ACT_OBSERVED prompt_tokens=3  blk22_elem75=-0.380953341722488`; `act-installed=1 obs_on=0(pos=2) int_on=1(cnt=1)` and `int[0]: blk=22 elem=75 op=1 pol=0 pos=0 val=5.`; `ACT_INTERVENED bytes_differ=151361` (of 196,608 logit bytes); `ACT_RESTORED bytes_differ=0`; `ACT_FEASIBILITY_PASS`. |
| Evidence | `logs/activation-feasibility.log` (this review); `experiments/008-activation-research/` with the 008A–008E reviews and errata. |
| Remaining verification | (1) A polished, current-API example must be written for the demo (RB-4); the feasibility probe is a starting point and uses a 3-token prompt rather than the 008 held-out review prompts. (2) Claim boundary: the supported finding is an unconditional output-label logit bias on the tested prompts — not a "sentiment neuron" and not validated semantic control. (3) The probe was run on the main checkout, not in the clean clone. |

## Summary

| Demo | Capability exists? | Runnable today? | Blocking item |
|---|---|---|---|
| A. Local LLM with the engine | Yes | Yes, after the complete build; portable only with `FORTHBRAIN_PORTABLE_CORE=1` | RB-1 for the no-build case; RB-2 (Gforth acquisition) |
| B. SillyTavern → server | Yes | Yes, after the complete build (HTTP contract verified); UI not re-tested here | RB-1 for the no-build case; Qwen model source |
| C. Activation inspection/intervention | Yes (`src/act-probe.fs`) | Yes via the review's probe; the archived example is broken | RB-4 (port the example) |
