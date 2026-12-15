# FORTHBrain Public Demonstrations

Three reproducible demonstrations exercise FORTHBrain's core capabilities using only the small **`SmolLM2-135M-Instruct-Q4_0.gguf`** quick-start model (`91.9 MB`; no 128 GB host required). All commands below run from the repository root ([https://github.com/ripter/FORTHBrain](https://github.com/ripter/FORTHBrain)) with synthetic inputs only; see also [https://forthbrain.org](https://forthbrain.org).

## Common Prerequisites

1. Install **Gforth 1.0.2** ([`docs/installation.md`](installation.md)).
2. Download **`SmolLM2-135M-Instruct-Q4_0.gguf`** (`91,893,088` B, SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`) into `build/models/` ([`docs/models.md`](models.md)).
3. Optional for faster native ARM64 runs (skip for Portable Forth mode, which requires no FORTHBrain kernel-library build): `sh bench/build-engine.sh`.

---

## Demonstration A: Local Inference (CLI — Portable & Native)

Loads `SmolLM2-135M-Instruct-Q4_0.gguf` and executes greedy inference directly through FORTHBrain's Forth engine (`forthbrain.fs` + `cli.fs`), without `llama.cpp` or GGML.

### Commands (Zero-Build Portable Mode)

```sh
FORTHBRAIN_CONFIG=portable XDG_CACHE_HOME="$PWD/build/gforth-cache" gforth-fast cli.fs <<'EOF'
/load smollm2
/temperature 0
/max-tokens 12
/stats on
Hello
/quit
EOF
```

### Commands (Optional Native Apple ARM64 Mode)

```sh
FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" gforth-fast cli.fs <<'EOF'
/load smollm2
/temperature 0
/max-tokens 24
/stats on
Hello
/quit
EOF
```

### Expected Observable Behavior

![Demo A CLI Capture](../assets/demos/demo-a-cli.svg)

- Portable mode prints `backend: PORTABLE / CPU`, `q4=gemv-q4-q8-scalar`, `attn=causal-gqa-attn-cached-f32`, generates `Hello. I'm a helpful AI assistant named SmolLM` (`prefill_rate ~4.25–4.46/s`, `decode_rate ~3.66–3.75/s` on M3 Max).
- Native mode prints `backend: NATIVE / NEON`, `q4=gemv-q4-q8-forth-fused4`, `attn=causal-gqa-attn-cached-neon-stages`, and generates the identical prefix continuing `I'm here to help you with your questions about the` (`prefill_rate ~304–323/s`, `decode_rate ~252–267/s`).
- Clean shutdown prints `/quit unloaded`.

### Resource Requirements & Limitations

- **Resources:** ~`92 MB` GGUF file + `188,802,084 B` (~`180 MiB`) engine working set at default CLI capacity `2048`. Runs on CPU only.
- **Limitations:** SmolLM2 supports sequential prefill only (`batch=1`); larger `Qwen` models (`0.8B`, `27B`) require native mode for practical interactive speed.

---

## Demonstration B: Standalone Inference Server (OpenAI Client, Streaming, Prefix Reuse & SillyTavern)

Starts the standalone loopback HTTP/1.1 + SSE server (`server.fs`), connects via standard OpenAI Chat Completions JSON (`curl` or Python), streams UTF-8 token deltas, demonstrates exact-prefix KV cache reuse on Turn 2, and works with SillyTavern `Custom (OpenAI-compatible)`.

### Commands

1. Start the server (native or pass `--backend portable` for Portable Forth mode):

```sh
./tools/server/run-server.sh \
  --model smollm2 \
  --port 18633 \
  --context 512 \
  --max-tokens 24 \
  --temperature 0 \
  --log-stats
```

2. Wait for `listening: http://127.0.0.1:18633`, then in a second terminal inspect health/discovery, stream Turn 1, and send Turn 2 reusing Turn 1's prefix:

```sh
curl -s http://127.0.0.1:18633/health
curl -s http://127.0.0.1:18633/v1/models

# Turn 1 (SSE streaming)
curl -N -s http://127.0.0.1:18633/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smollm2",
    "messages": [
      {"role": "system", "content": "Reply concisely."},
      {"role": "user", "content": "Say hello in one sentence."}
    ],
    "temperature": 0,
    "max_tokens": 20,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'

# Turn 2 (non-streaming, extending Turn 1 conversation prefix)
curl -s http://127.0.0.1:18633/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "smollm2",
    "messages": [
      {"role": "system", "content": "Reply concisely."},
      {"role": "user", "content": "Say hello in one sentence."},
      {"role": "assistant", "content": "Hello."},
      {"role": "user", "content": "What color is the sky?"}
    ],
    "temperature": 0,
    "max_tokens": 16,
    "stream": false
  }'
```

3. Press `Ctrl-C` in the server terminal for graceful shutdown (`server shutdown complete`).

### Connecting SillyTavern

Configure **API Connections** -> **API:** `Chat Completion`, **Source:** `Custom (OpenAI-compatible)`, **Custom Endpoint:** `http://127.0.0.1:18633/v1` (or default `18632` when `--port` is omitted), **Model ID:** `smollm2` (or `qwen35-0.8b` / `qwen38-27b`), **Streaming:** `On`. Keep unsupported penalties (`frequency_penalty=0`, `presence_penalty=0`, `repetition_penalty=1.0`, `min_p=0`) neutral — see [`docs/sillytavern.md`](sillytavern.md).

### Expected Observable Behavior

![Demo B Server Capture](../assets/demos/demo-b-server.svg)

- `/health` returns `{"status":"ok","ready":true,...,"chat_serializer":"smollm2","engine_bytes":47207460}`.
- Turn 1 streams per-token `chat.completion.chunk` SSE events (`Hello.`), closing with `[DONE]` and `usage` (`reused_tokens: 0, new_prompt_tokens: 46`).
- Turn 2 completes `"The sky is blue."` while reusing Turn 1's cached KV state: `"replayed": false`, `"reused_tokens": 48`, `"new_prompt_tokens": 17` (and server `[stats] prompt=65 reused=48 new=17 replay=none ctx=70/512`).

### Resource Requirements & Limitations

- **Resources:** ~`92 MB` GGUF + `47,207,460 B` (`~45 MiB`) engine working set at `--context 512`.
- **Limitations:** Loopback-only HTTP, no authentication, single-flight concurrency (no parallel multi-user batching), no `/v1/completions` or tool calling, and HTTP `400` fail-closed errors on unsupported sampler/request parameters.

---

## Demonstration C: Programmable Neural Computation (Live Activation Inspection & Intervention)

Runs [`examples/activation-research-demo.fs`](../examples/activation-research-demo.fs) in a single Gforth session using public engine + `src/act-probe.fs` APIs (`fb-open`, `act-obs-enable`, `act-obs@`, `act-int-set`, `act-int-val!`, `act-int-clear`, `act-restore`, `fb-reset`).

### Commands

```sh
# Native ARM64 (completes in ~2 seconds when build/*.dylib is compiled):
FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache" \
  gforth-fast examples/activation-research-demo.fs

# Zero-build portable mode (same code & outputs; takes ~90 seconds on pure Gforth):
FORTHBRAIN_CONFIG=portable XDG_CACHE_HOME="$PWD/build/gforth-cache" \
  gforth-fast examples/activation-research-demo.fs
```

### Expected Observable Behavior

![Demo C Intervention Capture](../assets/demos/demo-c-intervention.svg)

1. Loads `SmolLM2-135M-Instruct-Q4_0.gguf` (`ctx=256`, `work=23608356 B`) and evaluates baseline sentiment review logits (`logit_pos=24.596`, `logit_neg=24.332`, `diff=+0.265`).
2. Enables `act-obs-enable`, captures `blk.22 elem=75` (`-2.2986`), and verifies zero logit perturbation (`obs_preserves_logits_bytes_differ=0`).
3. Applies additive `ACT-OP-ADD` interventions at `blk=22, elem=75`:
   - `-2.5653`: shifts `diff` up to `+0.773` (`148,172` bytes differ across the captured review's logit buffer — `49,152` logits × 8 binary64 bytes = `393,216` bytes total).
   - `+2.5653`: shifts `diff` down to `-0.142` (`149,901` bytes differ, same buffer).
4. Evaluates a neutral factual meeting statement (`diff=-0.388` baseline -> `+0.074` at `-2.5653` -> `-1.131` at `+2.5653`), illustrating that **both** prompts shift in the same direction.
5. Clears intervention (`act-int-clear`), restores hooks (`act-restore`), resets state (`fb-reset`), and verifies bit-exact restoration of the captured review's logit buffer (`|restored - baseline| = 0.`, `restored_bytes_differ=0`, `ACT_DEMO_PASS`) — this proves restoration of that buffer after observation/reset/re-evaluation, not reversal of previously generated text and not equality of all internal state.

### Resource Requirements & Limitations

- **Resources:** ~`92 MB` GGUF + `23,608,356 B` (`~22.5 MiB`) engine working set at `ctx=256` (~`2 s` native, ~`90 s` portable).
- **Interpretive limitation (008B/008D errata, 012B wording):** Both displayed prompts shifted the positive-minus-negative margin in the same direction under each dose. Observation and reset/re-evaluation restored identical review logits. This does not isolate sentiment or train weights — a consistent label-margin shift within this task frame, not a dedicated semantic "sentiment neuron" or general semantic control. A development-fitted constant offset closely predicts the binary decisions on this sample (63/64), which limits claims of contextual selectivity.
