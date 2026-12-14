# FORTHBrain

**The programmable neural computer.**

FORTHBrain is an embeddable, programmable neural computing engine written in
Forth. It is not merely a Gforth script, a chatbot, a `llama.cpp` clone, or a
conventional LLM inference application. Large-language-model inference is its
first major application.

The broader objective is to make neural computation accessible, inspectable,
modifiable, extensible, and portable. Gforth is the current execution
environment, not the intended permanent limit of hardware or runtime
compatibility.

> Load a Brain. Talk to it. Examine it. Modify it. Experiment.

FORTHBrain is in active research and pre-public development. It is not
production-ready, has not had a security or hostile-input audit, and does not
yet provide GPU acceleration, training, vision, tool calling, MTP execution,
speculative decoding, Brainware, or concurrent multi-Brain execution. It now
includes an experimental standalone OpenAI-compatible HTTP inference server
(`server.fs`) alongside the interactive CLI (`cli.fs`). This README distinguishes
what is implemented, what is experimentally validated, what is planned, and what
remains an open research question.

## Why FORTHBrain?

Most inference engines present a fixed pipeline: load a model, submit a prompt,
receive text. FORTHBrain exposes the numerical operations, model architecture,
activation boundaries, and execution configuration as ordinary programmable
Forth words.

That makes it possible to:

- inspect and replace numerical operations at runtime;
- run a complete model through portable Forth or through Forth-authored native
  kernels;
- observe and intervene on neural activations during a forward pass;
- compare numerical contracts against independent mathematical oracles;
- add model architectures and hardware backends as separate packages without
  forking the engine;
- embed the engine in another application without loading the CLI.

The intended audience includes researchers and engineers who want to understand
or change how a neural network computes, not only what text it produces. It is
also for people interested in small, composable numerical systems, interactive
Forth development, and eventual deployment on constrained or unusual hardware.

## Why Forth?

Forth is useful here for reasons beyond familiarity:

- **Interactive programming.** Numerical experiments can be built, inspected,
  and changed in a live session.
- **Small, composable operations.** A model is assembled from words with explicit
  stack contracts rather than a large opaque framework.
- **Replaceable numerical operations.** Deferred operation boundaries allow a
  different implementation to be selected without rewriting the model.
- **Direct inspection.** Intermediate buffers, activations, bindings, and
  execution profiles can be examined from the same environment that runs the
  model.
- **Rapid experimentation.** Numerical contracts and activation interventions can
  be tested in the same environment; native kernels can be added as backend
  packages without forking the inference engine.
- **Extensibility.** Model architectures, numerical backends, chat serializers,
  and applications are separate loadable components.
- **Hardware-specific implementations.** Native ARM64 NEON/SDOT kernels are
  written in Forth-authored assembly generators and exposed through the same
  operation contracts as portable Forth.
- **Potential portability.** The portable path is not tied to Apple numerical
  libraries. Gforth is the current runtime; other Forth environments and
  hardware targets are future work, not current claims.

Forth is not universally faster or better than other languages. Performance is
workload-, model-, and hardware-specific. On the tested Apple ARM64 host,
Forth-authored native kernels are substantially faster than the portable Forth
path for several operations; portable Forth is often much slower. The project
reports measured results with their configuration and does not claim general
superiority over other inference engines.

## Quick start

### Requirements

The currently tested platform is Apple Silicon macOS (CPU-only) with:

- **Gforth 1.0.2** (`gforth`, `gforth-fast`), built with GCC rather than Clang (standard `brew install gforth` `0.7.3` is insufficient; see [`docs/installation.md`](docs/installation.md));
- **Optional native Apple ARM64 build prerequisites:** Xcode Command Line Tools (`clang`) — no external BLAS/GGML dependencies required;
- **Optional research/regression tooling:** Python 3 with `numpy` and `requests` (`requirements.txt`), plus Git, CMake, and Make for optional pinned `llama.cpp` reference comparisons.

The portable Forth core starts cleanly and runs inference **without** any compiled native `.dylib` libraries (`FORTHBRAIN_CONFIG=portable` or automatic fallback). Other operating systems, CPU architectures, and Forth runtimes have not been validated. Model weights are not committed to Git; `build/` is ignored.

See [`docs/installation.md`](docs/installation.md) for verified setup steps, [`docs/models.md`](docs/models.md) for model downloads, and [`docs/demonstrations.md`](docs/demonstrations.md) for reproducible quick starts.

### Launch the CLI

From the repository root (zero-build portable mode works immediately; native libraries in `build/` are auto-detected if compiled):

```sh
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
export OPENBLAS_NUM_THREADS=1

gforth-fast cli.fs
```

Use `gforth cli.fs` if `gforth-fast` is unavailable. The CLI starts without a
Brain and presents an `fb>` prompt. `/help` lists commands, `/quit` exits.

When optional native libraries under `FORTHBRAIN_LIBDIR` are absent, CLI and server startup cleanly select the `portable` backend with an explicit informational notice rather than failing. To force portable mode even when native libraries are built:

```sh
FORTHBRAIN_CONFIG=portable gforth-fast cli.fs
```

### Build the optional native Apple ARM64 engine

Build only FORTHBrain's 16 native ARM64 libraries (does **not** fetch or build `llama.cpp`/GGML):

```sh
sh bench/build-engine.sh
```

To optionally build the pinned `llama.cpp` reference competitors used only by research/validation tests (`test_009i*`, benchmarks):

```sh
sh bench/build-all.sh
```
(Or pass `LLAMA_SOURCE=/path/to/llama.cpp sh bench/build-all.sh`.)

`backends/apple-arm64/build.sh` builds only the standalone backend FP16/BF16/recurrent libraries; `bench/build-engine.sh` produces the complete 16-library native engine set.

### Supported models and /load

Every supported model is loaded with the same command — no parameter counts,
architecture implementation details or experiment identifiers needed:

```text
fb> /load <name-or-path>
```

| Name | Resolves to | Configuration |
|---|---|---|
| `smollm2` | `FORTHBRAIN_SMOLLM2` -> `FORTHBRAIN_MODELS_DIR` -> `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` | SmolLM2-135M (llama, 30 layers), Q4_0 quick-start Brain |
| `qwen35-0.8b` | `FORTHBRAIN_QWEN35_08B` -> `FORTHBRAIN_MODELS_DIR` -> `build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | Qwen3.5-0.8B (qwen35, 24 layers) |
| `qwen38-27b` (`qwen35-27b`) | `FORTHBRAIN_QWEN38_27B` -> `FORTHBRAIN_MODELS_DIR` -> `build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf` | Qwen3.8-27B text trunk (qwen35, 64 trunk layers) |

See [`docs/models.md`](docs/models.md) for verified Hugging Face download URLs, SHA-256 digests, and licenses.

A complete session:

```text
fb> /load qwen35-27b
fb> /workers 10
fb> /max-tokens 16
fb> /thinking off
fb> Hi

fb> /info
fb> /unload
fb> /quit
```

Support classification is per configuration: the three configurations above
are **supported** (each with documented limitations); other `qwen35` or
`llama` GGUFs and unknown architectures are refused during loading with an
understandable diagnostic. Architecture and support status are separate
concepts — `qwen35` identifies the implementation package, not a blanket
support claim. See
[`experiments/010a-unified-model-loading/supported-model-matrix.md`](experiments/010a-unified-model-loading/supported-model-matrix.md).

### SmolLM2-135M (small, for quick experiments)

Download the pinned Q4_0 reference Brain and verify its digest:

```sh
mkdir -p build/models
curl -L -o build/models/SmolLM2-135M-Instruct-Q4_0.gguf \
  "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_0.gguf"
shasum -a 256 build/models/SmolLM2-135M-Instruct-Q4_0.gguf
# Expected: bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03
```

```text
fb> /load smollm2
fb> /temperature 0
fb> /max-tokens 24
fb> Hello
```

The model is a dense 30-layer Llama-style transformer used as the primary
reference Brain. Batched prefill is not supported for this configuration;
requesting `/batch N` falls back to sequential per-token prefill.

### Qwen3.5-0.8B

Downloaded separately from [`unsloth/Qwen3.5-0.8B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (revision `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`; `1,186,443,520` bytes, SHA-256 `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`; Apache-2.0; see [`docs/models.md`](docs/models.md)). Set `FORTHBRAIN_QWEN35_08B` or `FORTHBRAIN_MODELS_DIR`:

```sh
export FORTHBRAIN_QWEN35_08B=/path/to/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
gforth-fast cli.fs
```

```text
fb> /load qwen35-0.8b
fb> /workers 8
fb> /batch 8
fb> /gemm r002
fb> /elem native
fb> /max-tokens 8
fb> /temperature 0
fb> Hi
```

The registered configuration validates the exact 24-layer, width-1024,
FFN-3584, 8/2-head, full-attention-interval-4 hybrid configuration before
allocation; batched prefill is validated to an effective batch of 8 at 8
workers. Under `--gemm r002 --elem native`, 0.8B measured ~`44–45 tok/s` prefill and ~`68–70 tok/s` decode on tested M3 Max (`009I.6.R`; note pinned `llama.cpp` is ~`3.4×` faster on 0.8B prefill).

### Qwen3.8-27B (supported text trunk; opt-in `--gemm r002 --elem native`)

The 27B text trunk graduated to a supported configuration in 010A (`qwen38-27b` or `qwen35-27b`). Acquire `Qwen3.8-27B-UD-Q8_K_XL.gguf` from [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) (revision `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`, `31,457,991,680` bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`; Apache-2.0; see [`docs/models.md`](docs/models.md)):

```sh
export FORTHBRAIN_QWEN38_27B=/path/to/Qwen3.8-27B-UD-Q8_K_XL.gguf
gforth-fast cli.fs
```

```text
fb> /context 4096
fb> /load qwen38-27b
fb> /workers 10
fb> /batch 8
fb> /gemm r002
fb> /elem native
fb> /thinking off
fb> Hi
```

Compiled defaults remain the conservative incumbent kernels (`--gemm incumbent --elem incumbent`). Passing `--gemm r002 --elem native` enables the R002 batched GEMM and native elementwise/norm kernels (using scalar `libm expf` loops for SiLU/sigmoid).

Bounded CPU-only benchmark summary (`Apple M3 Max`, 16 cores `12 P + 4 E`, `ctx=4096`, `55`-token W3 & `185`-token CARD prompts, greedy `8` tokens, identical generated token sequences across both engines — see [`experiments/011a-public-release-engineering/public-benchmark-results.md`](experiments/011a-public-release-engineering/public-benchmark-results.md)):

- **Matched 10 threads:** FORTHBrain (`r002 + elem`, `B=8`) `19.40` / `18.31` prefill tok/s and `4.04` / `4.00` committed-step decode tok/s (`27.72 GiB` max RSS) vs pinned `llama.cpp` `fe14cad5` (`repack=1`) `8.19` / `8.62` prefill tok/s and `2.50` / `2.50` decode tok/s (`52.47 GiB` max RSS).
- **Best measured per engine (`8, 10, 12, 16` threads):** FORTHBrain `20.43` / `19.25` prefill (`12` threads) and `4.04` / `4.00` decode (`10` threads) vs `llama.cpp repack=1` `10.82` / `11.58` prefill (`16` threads) and `2.73` decode (`12` threads) — a bounded `1.66–1.89×` prefill and `1.47–1.48×` decode ratio on these two prompts under CPU-only `F32` KV settings.

Documented limitations: the engine executes the 64-layer **text trunk only**
(the trailing MTP block and vision tensors are not executed); the process is
large (`~27.7 GiB` peak RSS on the tested host, mostly mmap); engine working set at default context capacity `2048` is `425,410,560 B` (`165,324,032 B` at capacity `64`; `662 MiB` at `4096`). Keep workloads bounded. `/load-experimental-27b` remains as a deprecated alias.

One architecture package can be active per process: switching between the
SmolLM2 and Qwen families requires a restart (loading another Qwen
configuration, or unloading and reloading, works in-process).

### Native versus portable execution

| Selection | Meaning |
| --- | --- |
| `/native` | Select the compatible native backend when available. |
| `/portable` | Select portable Forth numerical operations. |
| `/strict [N]` | Use the **qualified strict-parity BF16/FP16 kernels** (009I.5B) at N workers (1 = single). An explicit, reversible execution choice; the stock defaults remain unchanged otherwise. `/workers N` while strict is active re-applies it at the new count. |
| `/profile precision` | Ordinary Qwen numerical defaults; can use native or portable. |
| `/profile reference` | R001 reference-compatible operation bindings; requires portable execution and is much slower. |
| `/ops` | Show the active numerical bindings — including the live pool kernels (`pool-f16-kernel` etc.) so the qualified strict-parity selection is distinguishable from the incumbent pool in the pooled form. |
| `/info` | Show the loaded Brain, profile, backend, workers, state, support class, configuration, quantization summary and working set. |

`/profile` is Qwen-specific. Applying a profile resets numerical state; chat
history remains and is replayed on the next turn.

### Context and sampling

| Command | Effect |
| --- | --- |
| `/context` | Show used tokens, allocated capacity, architecture `max_supported`, `model_metadata`, and cache validity. |
| `/context N` | Set the next load's context capacity (per-model cap: `1`–`4096` SmolLM2, `1`–`32768` Qwen3.5); reload to apply. |
| `/temperature N` | Sampling temperature; `0` selects greedy sampling. |
| `/top-k N` | Probabilistic top-k. |
| `/top-p N` | Probabilistic top-p. |
| `/seed N` | RNG seed. |
| `/max-tokens N` | Per-response generation limit. |
| `/stats on\|off` | Enable or disable progress and performance statistics. |

Defaults are temperature `0.8`, top-k `40`, top-p `0.95`, seed `12345`, and
max tokens `512`. A model end token can stop generation before the limit. The
effective per-turn limit is clamped to the remaining context capacity; `/stats`
reports `stop=eog`, `stop=max_tokens`, or `stop=context_capacity`.

### The Forth REPL

`/forth` enters a live Gforth session using the same engine state. Type
`chat-resume` to return to the conversation. `chat-resume` resets the numerical
cache because arbitrary Forth evaluation may have changed state.

### CLI interaction

On an ANSI terminal the CLI provides a colored, in-place interface:

- `/` opens command discovery; typing filters the list.
- Up/Down move the menu selection when the menu is visible and recall history
  when it is hidden.
- Ctrl-P/Ctrl-N always recall history, even while the menu is visible.
- Tab or Enter accepts the highlighted command or argument.
- Enter submits when the menu is hidden, or when the input already exactly
  matches the highlighted suggestion.
- Escape dismisses the menu without changing the line.
- Ctrl-U clears the line.
- Command history is persistent through Gforth's history file.
- `/load` shows live Brain loading progress; chat turns show prompt-processing
  progress.
- `/stats` reports prompt tokens, tokenization, prefill, time to first token,
  decode throughput, and total engine time.

piped or redirected input and `TERM=dumb` stay plain text. `NO_COLOR=1`
suppresses color while preserving the in-place menu on a real terminal.

## API server quick start

FORTHBrain includes a standalone OpenAI-compatible HTTP/1.1 + SSE inference
server ([`server.fs`](server.fs), launcher [`tools/server/run-server.sh`](tools/server/run-server.sh),
implementation under `tools/server/`). It embeds the unmodified engine
(`forthbrain.fs` + `src/chat-session.fs`) without launching the interactive CLI.

- **Default listen address:** `127.0.0.1:18632` (loopback only; port `18632`
  avoids `8080` for `llama.cpp`, `5000`/`8081` for `luaLLM`, and `11434` for
  `Ollama`; configurable with `--host` / `--port`).
- **Requirements:** Gforth 1.0.2 (`gforth-fast` or `gforth`), optional compiled native libraries in `build/` via `sh bench/build-engine.sh` (not required for `smollm2` portable execution; recommended for native `Qwen`), and a writable `libcc` cache (`XDG_CACHE_HOME`, defaulted to `build/gforth-cache-010b` by `run-server.sh`).
- **Execution options:** Compiled server defaults match the CLI (`--gemm incumbent --elem incumbent`). Pass `--gemm r002 --elem native` for the opt-in native Qwen optimization path, or `--backend portable` / `FORTHBRAIN_CONFIG=portable` for pure-Forth portable serving.

### Start and stop the server

**A. Primary large-model server (`Qwen3.8-27B`, M3 Max representative 16K config with opt-in R002+native):**

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --workers 10 \
  --batch 8 \
  --gemm r002 \
  --elem native \
  --context 16384 \
  --thinking off \
  --preserve on \
  --max-tokens 512 \
  --log-stats
```

*(For lower-memory 8K runs on 27B, pass `--context 8192` — engine allocation drops from `2.15 GiB` to `1.15 GiB` alongside the mmap'd weights.)*

**B. Lightweight real-model server (`Qwen3.5-0.8B`, 8K / 16K tested):**

```sh
# Uses native qwen35-0.8b GGUF template by default (replays on historical <think> strip);
# pass --chat-serializer qwen38-27b --thinking off --preserve on for prefix-stable multi-turn KV/SSM reuse.
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --workers 8 \
  --batch 8 \
  --context 16384 \
  --thinking off \
  --preserve on \
  --chat-serializer qwen38-27b \
  --max-tokens 512 \
  --log-stats
```

*(Pass `--context 8192` for 8K runs or `--context 32768` for stretch 32K testing on `Qwen3.5-0.8B`.)*

**C. Qualified strict-parity native execution (R002 BF16/FP16 kernels, explicit opt-in):**

```sh
./tools/server/run-server.sh \
  --model qwen38-27b \
  --backend native \
  --strict 10 \
  --batch 8 \
  --context 512 \
  --thinking off \
  --preserve on \
  --max-tokens 64
```

**D. Portable execution (SmolLM2-135M, no native backend required):**

```sh
./tools/server/run-server.sh \
  --model smollm2 \
  --backend portable \
  --context 512 \
  --max-tokens 64
```

Override defaults with `--host`, `--port`, `--alias`, `--model`, `--context`
(`1`–`4096` SmolLM2; `1`–`32768` Qwen3.5), `--workers`, `--batch`, `--temperature`,
`--top-k`, `--top-p`, `--seed`, `--max-tokens`, `--stop`, `--thinking on|off`,
`--effort xhigh|medium|low`, `--preserve on|off`, `--chat-serializer <id>`,
`--reuse on|off`, `--log-stats`, or the corresponding `FORTHBRAIN_*`
environment variables. Press `Ctrl-C` (`SIGINT`) or send `SIGTERM` for graceful
shutdown (`server shutdown complete`).

### Endpoints and curl examples

Implemented endpoints:
- `GET /health` — server readiness, model identity/limitations, `model_metadata`
  vs. `allocated_capacity` vs. architecture `max_supported`, active `chat_serializer`,
  execution backend, and strict flag.
- `GET /v1/models` — OpenAI model discovery object (`"id"` matches `--alias` / model shortcut).
- `POST /v1/chat/completions` — text-only `system`/`developer`/`user`/`assistant`
  messages, `stream: false|true`, `stream_options: {"include_usage": true}`,
  `temperature`, `top_k`, `top_p`, `seed`, `max_tokens`/`max_completion_tokens`,
  and `stop` (string or array up to 8 strings of `1`–`64` bytes).

```sh
# 1. Health check & active serializer
curl -s http://127.0.0.1:18632/health

# 2. Model discovery
curl -s http://127.0.0.1:18632/v1/models

# 3. Non-streaming chat completion
curl -sS -X POST http://127.0.0.1:18632/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen38-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is 6 multiplied by 7?"}
    ],
    "temperature": 0,
    "max_tokens": 16
  }'

# 4. Streaming chat completion (SSE with usage)
curl -sS -N -X POST http://127.0.0.1:18632/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen38-27b",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "temperature": 0,
    "max_tokens": 16,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'

# 5. Multi-turn stateless continuation (send full history each turn)
curl -sS -X POST http://127.0.0.1:18632/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen38-27b",
    "messages": [
      {"role": "system", "content": "Brief."},
      {"role": "user", "content": "Remember the codeword COBALT. Reply only OK."},
      {"role": "assistant", "content": "OK"},
      {"role": "user", "content": "What was the codeword?"}
    ],
    "temperature": 0,
    "max_tokens": 12
  }'
```

### Semantics, reuse, and compatibility boundaries

- **Logically stateless requests:** Clients always send the full intended
  `messages` array (no session IDs). Internally, the engine reuses committed
  KV/SSM state (`x_fb.replayed = false`, `usage.prompt_tokens_details.cached_tokens > 0`)
  when the serialized prompt starts with all committed cached tokens and falls
  back cleanly to full replay on edited, shortened, regenerated, or unrelated
  conversations. `usage.prompt_tokens` always reports the full logical prompt length.
- **Serializer behavior:** Under `qwen35-0.8b`'s native GGUF template, historical
  `<think>\n\n</think>\n\n` markers are stripped once a later user turn arrives,
  triggering safe `prefix-mismatch` full replay on Turn 2+; `qwen38-27b` (with
  `--preserve on`) and `smollm2` keep historical prefixes identical across turns.
  Users can inspect `model.chat_serializer` on `GET /health` and override it
  explicitly with `--chat-serializer <id>` (`--thinking off --preserve on`).
- **Single-flight execution & cancellation:** One generation executes at a time;
  concurrent connections wait serially in the kernel listen backlog (up to
  `--backlog`). Disconnecting mid-stream halts decode on the next token and
  invalidates incomplete neural state (`fb-invalidate`).
- **Context capacity, qualification ranges & memory:** `--context` sets engine
  KV/SSM `allocated_capacity`, bounded by per-architecture `max_supported` (`4096`
  for `SmolLM2-135M`; `32768` for `Qwen3.5`), distinct from GGUF `model_metadata`
  (`8192` SmolLM2; `262144` Qwen3.5). Prompt tokenization and chat formatting scale
  dynamically up to the `1 MiB` (`1,048,576` B) input guard.
  - **Qualified ranges:** `SmolLM2-135M`: `1`–`4096`; `Qwen3.5-0.8B`: `1`–`16384`
    (verified with >5,000- and >8,200-token actual execution, long-position
    reuse/edit replay, and `512`–`32768` capacity-independent logits) plus `32768`
    stretch allocation & bounded turns; `Qwen3.8-27B`: `1`–`16384` startup,
    allocation, multi-turn reuse, edit/Continue streaming, and `512`/`4096`/`16384`
    capacity-independent logits verified (`32768` is allocation-only; multi-thousand
    initial CPU prefills on 27B take minutes at ~`18–20 tok/s` opt-in / ~`14 tok/s` incumbent).
  - **Engine memory vs. RSS (`fb-model-bytes` / KV+recurrent, excluding GGUF mmap):**
    `Qwen3.5-0.8B` uses `115 MiB` (4K), `211 MiB` (8K), `404 MiB` (16K), `788 MiB`
    (32K); `Qwen3.8-27B` allocates `662 MiB` (4K), `1.15 GiB` (8K), `2.15 GiB`
    (16K), `4.15 GiB` (32K) virtually (only populated KV slots are zeroed on
    reset, so untouched capacity stays un-faulted at ~`196 MiB` initial RSS until
    inference faults mmap weights to ~`27.7 GiB`).
  - **Accounting & overflow:** `allocated_capacity` must hold both `prompt_tokens`
    and committed generated tokens; `max_tokens` is clamped to `allocated_capacity - np + 1`
    (reported as `finish_reason: "length"`). Prompts exceeding `allocated_capacity`
    are rejected pre-generation with HTTP `400 context_length_exceeded` without
    truncating history, and existing valid cached state remains intact for the next
    compatible request.
  - **Prompt-processing observability:** Pass `--log-stats` (or `FORTHBRAIN_LOG_STATS=1`)
    for one `[stats]` summary line per completed or cancelled request (`prompt`,
    `reused`, `new`, `batch`, `prefill_ms`, `prompt_tps`, `ttft_ms`, `gen`,
    `gen_tps`, `replay`, `ctx=used/allocated`) without logging message text.
- **Unsupported parameters & features:** Non-neutral penalties
  (`presence_penalty != 0`, `frequency_penalty != 0`, `min_p != 0`,
  `repeat_penalty != 1.0`, `repetition_penalty != 1.0`), `logit_bias`, `logprobs: true`,
  `n != 1`, `response_format != {"type": "text"}`, `tools`/`tool_choice`,
  multimodal `content`, and assistant reasoning-content history return HTTP `400`
  with JSON errors instead of silently ignoring them. `/v1/completions` and
  `/v1/embeddings` are deferred/unsupported.
- **SillyTavern:** See [`docs/sillytavern.md`](docs/sillytavern.md) for exact UI
  and sampler configuration.
- **Native stability caveats:** The historical intermittent worker-slice mismatch
  and wider-module SIGILL caveats remain documented in the research archives.

## Current capabilities

### Established and validated

- GGUF model loading, metadata validation, tensor access, and mmap-backed
  weights.
- Conventional dense transformer execution for SmolLM2-135M.
- Hybrid recurrent Gated DeltaNet execution for Qwen3.5-0.8B.
- Unified model loading through `/load` (`fb-load`): metadata-driven
  architecture selection, per-configuration support classification,
  understandable failure diagnostics, and failed-load recovery with the
  previous model preserved (010A).
- Portable Forth numerical execution without Apple numerical libraries.
- Forth-authored ARM64 NEON/SDOT native kernels for tested operations.
- Independently loadable numerical backends and model architecture packages.
- Parallel numerical execution through a Forth worker pool.
- Replaceable numerical operations through deferred boundaries.
- Precision-preserving and reference-compatible numerical profiles.
- Activation observation, intervention, and bit-exact restoration.
- An embeddable public engine interface, `forthbrain.fs`.
- Persistent KV, recurrent matrix, convolution, and token history.
- Dynamically sized multi-turn chat history with exact GGUF chat-template
  selection and explicit context/token-limit feedback.
- Live terminal progress, command discovery, argument completion, path
  completion, history, and performance statistics.
- Standalone OpenAI-compatible HTTP/1.1 + SSE inference server (`server.fs`)
  with exact-prefix neural-state reuse, request-local sampling, disconnect
  cancellation, per-architecture dynamic context capacities (up to `32768` Qwen3.5
  and `4096` SmolLM2), dynamic tokenizer/chat buffers, dirty-slot KV reset,
  `--log-stats` telemetry, and SillyTavern compatibility (`010B.1`–`010C.2`).
- Reproducible numerical research archives with independent oracles and
  negative results.

### Experimental

- Multi-token 27B numerical agreement beyond position zero. The reference-
  compatible profile establishes position-zero byte identity for the recorded
  configuration; multi-token behavior remains under investigation.

### Not implemented

- Vision or multimodal inference.
- MTP or speculative decoding.
- GPU acceleration.
- Training or fine-tuning.
- Tool calling, `logit_bias`, `logprobs`, or `/v1/completions` (explicitly deferred/rejected by the HTTP server).
- Brainware persistence or sharing.
- Multiple concurrent Brains or concurrent multi-stream HTTP inference.
- Core Brain orchestration.
- Validated support for Raspberry Pi, other Forth runtimes, or non-Apple
  hardware.

## Architecture

FORTHBrain separates the engine from its applications and its numerical
implementations:

- **Public engine** (`forthbrain.fs`): lifecycle, tokenization, generation,
  sampling, context state, chat-template metadata, and identity.
- **Numerical operations** (`src/`): portable and native implementations of
  GEMV, quantization, attention, normalization, activations, FP16/BF16, and
  recurrent operations.
- **Architecture packages** (`architectures/`): selectively loaded model
  implementations and validators.
- **Hardware backends** (`backends/`): declarative packages that register
  compatible numerical candidates.
- **Chat serializers** (`chat/`): exact-template conversation formatting,
  selected from GGUF metadata.
- **Applications** (`tools/cli/`, `examples/`): CLI, embedding examples, and
  interactive demonstrations.
- **Research experiments** (`experiments/`): immutable evidence, reports,
  oracles, and reproduction scripts.

```mermaid
flowchart TD
  A[Applications: CLI, examples, future API and robotics] --> B[Public engine: forthbrain.fs]
  B --> C[Generation and chat: src/generate-cached.fs, src/chat-session.fs]
  B --> D[Architecture packages: architectures/]
  B --> E[Numerical operations: src/nn-ops.fs and format modules]
  D --> E
  E --> F[Backends: backends/portable, backends/apple-arm64]
  F --> G[Gforth and POSIX runtime]
  H[Research experiments] -.-> B
```

The CLI is an application of the engine, not the engine itself. Applications can
load `forthbrain.fs` without terminal, keyboard, chat, or CLI code. See
[`docs/architecture.md`](docs/architecture.md) for the repository map, engine
interface, extension points, and runtime boundaries.

## Research highlights

These are representative results, not a complete history. Each claim is bounded
by the tested model, hardware, numerical configuration, and workload. The
archives preserve failed and corrected results alongside successful ones.

- **Native numerical kernels.** Forth-authored ARM64 NEON/SDOT kernels for
  quantized GEMV, FP16/BF16 projections, cached attention, Gated DeltaNet, and
  causal convolution were validated against portable Forth and independent
  references. On the tested Apple M3 Max, native kernels reduced Qwen3.5-0.8B
  decode from seconds per token in portable Forth to tens of milliseconds per
  token, with bit-exact agreement to the portable path for the tested kernels.
  See [`experiments/007a-model-optimization/`](experiments/007a-model-optimization/),
  [`experiments/009h-qwen-native-acceleration/`](experiments/009h-qwen-native-acceleration/),
  and [`experiments/009h1-native-recurrent/`](experiments/009h1-native-recurrent/).

- **Parallel GEMV execution.** A pure-Forth persistent worker pool scaled
  quantized GEMV across CPU workers. On the tested shapes it saturated the
  measured DRAM read bandwidth and matched persistent multithreaded GGML within
  about 1% on one large streaming workload. This is not a general performance
  parity claim. See [`experiments/003a-parallel-gemv/`](experiments/003a-parallel-gemv/).

- **Activation intervention.** Experiment 008 demonstrated a reproducible causal
  shift on a defined two-token sentiment-choice logit in SmolLM2-135M and
  restored baseline behavior bit-for-bit. Later review corrected the original
  attribution and withdrew the preregistered `all_5_criteria_met` claim. The
  supported finding is an unconditional output-label logit bias on the tested
  prompts, not a dedicated sentiment neuron or validated semantic control. See
  [`experiments/008-activation-research/`](experiments/008-activation-research/),
  the [scientific erratum](experiments/008b-review-remediation/scientific-erratum.md),
  and the [reporting erratum](experiments/008d-release-blocker-closure/reporting-erratum.md).

- **Hybrid recurrent execution.** Qwen3.5-0.8B executes its full 24-layer hybrid
  text trunk in portable Forth, including 18 Gated DeltaNet recurrent layers and
  6 full-attention layers, with persistent recurrent, convolution, and KV state.
  Greedy generation and teacher-forced logits were compared with pinned
  `llama.cpp`; a bounded six-token completion matched token-for-token. See
  [`experiments/009g2-qwen-model-execution/`](experiments/009g2-qwen-model-execution/)
  and [`experiments/009g3-qwen-generation-cli/`](experiments/009g3-qwen-generation-cli/).

- **Independent mathematical oracles.** R001 used exact rational arithmetic and
  high-precision decimal evaluation to compare FORTHBrain's precision-preserving
  kernels with pinned GGML on tested operations. Across the `43` archived
  comparisons that have both a FORTHBrain and a pinned-GGML result against the
  exact oracle, FORTHBrain's portable binary64 kernels were closer to exact
  arithmetic in `31`, `10` were ties within 1%, and `2` were marginal losses; the
  winning comparisons range from about `1.04x` to `54,988x`. The often-quoted
  `1.96x` (SwiGLU) and `43,300x` (BF16 GEMV Regime A) figures are individual
  real-27B comparisons, not a range covering the suite. The native `fused2`
  Q8_0 GEMV that production binds is not established as more accurate than
  pinned GGML unrepacked. This is a local mathematical-accuracy result on
  isolated operations; it is not a claim about model behavior, complete-model
  accuracy, or superiority over any other engine. See
  [`experiments/r001-numerical-fidelity/`](experiments/r001-numerical-fidelity/)
  and the
  [numerical accuracy erratum](experiments/r002e-research-errata/numerical-accuracy-erratum.md).

- **Reference-compatible numerical contracts.** R001's opt-in reference-
  compatible profile made 48/48 representative 27B block outputs bit-identical
  and achieved 100% byte identity for all 64 text-trunk layers, final hidden
  state, and full-vocabulary logits at position zero for the recorded token under
  that configuration. Multi-token agreement remains unresolved. Pure Forth F03
  remains unresolved at 16/19 positions; the 19/19 host-`libm` result is
  diagnostic only. See
  [`experiments/r001m-research-integration/`](experiments/r001m-research-integration/)
  and [`experiments/r001r-independent-verification/`](experiments/r001r-independent-verification/).

- **Complete experimental 27B inference and chat.** The experimental 27B driver
  generated “Hello! How can I help you today?” from `Hi` and matched pinned
  `llama.cpp` for that bounded prompt; the interactive CLI held a multi-turn
  conversation with the actual 27B Brain. These are bounded usability results,
  not multi-token numerical equivalence. See
  [`experiments/009i2b4-qwen27b-experimental-generation/`](experiments/009i2b4-qwen27b-experimental-generation/)
  and [`experiments/009i3-qwen27b-interactive-chat/`](experiments/009i3-qwen27b-interactive-chat/).

## Research vision

The following directions are research goals, not implemented features. See
[`docs/vision.md`](docs/vision.md) for detail.

| Direction | Long-term goal | Status |
| --- | --- | --- |
| **Brainware** | Persistent, shareable numerical profiles, neural modifications, activation interventions, learned state, hardware optimization profiles, and Brain-specific configuration. Users should be able to save, restore, exchange, and experiment without necessarily modifying the original model file. | Exploratory |
| **Core Brain** | Investigate whether a small, approximately one-billion-parameter, tool-capable model can act as an always-resident coordinator that delegates to larger specialist Brains, local and remote models, vision systems, deterministic tools, memory, hardware controllers, and external services. MiniCPM is a potential future architecture candidate, not currently supported. | Exploratory |
| **Neural mapping** | Systematically explore activations and their behavioral effects: candidate behavior-associated neurons, intervention effects, reproducibility, interactions, and shareable intervention profiles. Individual neurons are not assumed to have universal semantic functions. | Exploratory |
| **Numerical research and self-optimization** | Study whether local mathematical accuracy improves behavior, alternative numerical contracts, automated operation selection, hardware-specific optimization, self-optimization, and performance/precision trade-offs. Existing profiles and the autotuner are early steps. | Early research |
| **Continual learning and training** | Explore whether Brains can incorporate corrections, experiences, and new information through ordinary interactions. This is distinct from inference-time activation intervention, which does not change model weights. | Exploratory |
| **Embedded systems and robotics** | Develop and experiment with Brains on powerful hardware, then transfer appropriate learned state, modifications, and hardware-specific profiles to smaller systems. Raspberry Pi and alternative Forth environments are potential targets, not current support claims. | Exploratory |

Core Brain research questions include whether a small coordinator can accomplish
tasks normally requiring a much larger standalone model, how reliably it selects
tools and delegates work, whether it can reduce specialist-model usage and
resource consumption, whether it remains useful when disconnected, and whether
orchestration improves through training and experience.

## Roadmap

Engineering milestones and longer-term research projects are distinct.

| Priority | Item | Type | Status |
| ---: | --- | --- | --- |
| 1 | Complete-model performance engineering | Engineering | Completed (`009I.4`–`009I.6.R`, bounded CPU verification in `011A`; opt-in via `--gemm r002 --elem native`) |
| 2 | Incremental conversation state reuse | Engineering | Completed (009I.4C, 009I.4D.1) |
| 3 | OpenAI-compatible API server | Engineering | Completed (010B.1–010B.4) |
| 4 | Brainware persistence and sharing | Research/engineering | Exploratory |
| 5 | Advanced self-optimization | Research | Exploratory |
| 6 | Additional hardware and runtime targets | Engineering/research | Exploratory |
| 7 | Training capabilities | Research | Exploratory |
| 8 | Multiple concurrent Brains | Engineering | Planned |
| 9 | Core Brain orchestration and specialist delegation | Research | Exploratory |

## Experimental evidence

The [`experiments/`](experiments/) directory is the scientific record. It
contains successful results, negative results, corrected claims, independent
reviews, raw measurements, and reproduction instructions. Historical archives are
preserved; corrections are issued as new documents rather than silent rewrites.

Representative entry points:

- Foundations and native kernels:
  [`001-dot-product`](experiments/001-dot-product/),
  [`003a-parallel-gemv`](experiments/003a-parallel-gemv/),
  [`007a-model-optimization`](experiments/007a-model-optimization/).
- Activation research and correction:
  [`008-activation-research`](experiments/008-activation-research/),
  [scientific erratum](experiments/008b-review-remediation/scientific-erratum.md),
  [reporting erratum](experiments/008d-release-blocker-closure/reporting-erratum.md).
- Engine modularity:
  [`009a-backend-modularity`](experiments/009a-backend-modularity/),
  [`009a1-backend-independent-core`](experiments/009a1-backend-independent-core/),
  [`009b-public-engine-cli`](experiments/009b-public-engine-cli/),
  [`009c-model-architectures`](experiments/009c-model-architectures/).
- Qwen hybrid execution and native acceleration:
  [`009g2-qwen-model-execution`](experiments/009g2-qwen-model-execution/),
  [`009g3-qwen-generation-cli`](experiments/009g3-qwen-generation-cli/),
  [`009h-qwen-native-acceleration`](experiments/009h-qwen-native-acceleration/),
  [`009h1-native-recurrent`](experiments/009h1-native-recurrent/).
- Experimental 27B:
  [`009i2b4-qwen27b-experimental-generation`](experiments/009i2b4-qwen27b-experimental-generation/),
  [`009i3-qwen27b-interactive-chat`](experiments/009i3-qwen27b-interactive-chat/).
- Numerical fidelity:
  [`r001-numerical-fidelity`](experiments/r001-numerical-fidelity/),
  [`r001m-research-integration`](experiments/r001m-research-integration/),
  [`r001r-independent-verification`](experiments/r001r-independent-verification/).
- CLI interaction:
  [`009i3a1-terminal-rendering`](experiments/009i3a1-terminal-rendering/),
  [`009i3a2-autocomplete-keyboard`](experiments/009i3a2-autocomplete-keyboard/).

See [`docs/research.md`](docs/research.md) for methodology, claim boundaries, and
a guided reading list.

## Status and limitations

- Tested primarily on Apple M3 Max, macOS 27.2.1, Gforth 1.0.2 ARM64.
- The native backend currently targets ARM64 Darwin only. Other targets are not
  validated.
- Portable execution is slower than the native backend on the tested host.
- One Brain and one generation state are active per process; reentrant
  generation is rejected.
- One architecture package can be active per process; switching between the
  llama and qwen35 families requires a restart.
- The 27B configuration is text-only and excludes the trailing MTP block and
  vision; it is supported with those documented limitations.
- The historical intermittent worker-slice mismatch during pooled invocation
  and the wider-module native SIGILL limitation remain separately documented
  and unresolved; they were not reopened in 010A.
- Historical 27B Stage D and Gate E criteria remain failed under their original
  definitions. The position-zero reference-compatible result does not extend to
  arbitrary multi-token agreement.
- Pure Forth F03 remains unresolved at 16/19 positions. The 19/19 host-`libm`
  result is a diagnostic, not an engine profile.
- No universal `llama.cpp` performance, numerical, or behavioral superiority is
  claimed.
- No security review, hostile-input audit, or cross-platform compatibility audit
  has been completed.
- Source is MIT-licensed ([`LICENSE`](LICENSE)). Gforth is a separately
  installed GPL-3.0-or-later runtime. Reference model weights have their own
  licenses. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); licensing
  questions for packaged distribution remain unresolved.
- FORTHBrain has not been publicly released.

## Documentation

- [`docs/installation.md`](docs/installation.md) — Gforth 1.0.2 setup, portable prerequisites, engine-only native build (`bench/build-engine.sh`), and optional reference tools.
- [`docs/models.md`](docs/models.md) — supported models, pinned Hugging Face download URLs, SHA-256 digests, and configuration environment variables.
- [`docs/demonstrations.md`](docs/demonstrations.md) — three reproducible demonstrations (local CLI, OpenAI/SillyTavern server, and live activation intervention).
- [`docs/research-index.md`](docs/research-index.md) — chronological milestone map, additive errata, and claim boundaries.
- [`docs/architecture.md`](docs/architecture.md) — engine layers, repository map,
  public interface, and extension points.
- [`docs/research.md`](docs/research.md) — research method, representative
  results, qualifications, and evidence guide.
- [`docs/vision.md`](docs/vision.md) — project identity, research vision,
  architectural principles, and roadmap.
- [`docs/architectures.md`](docs/architectures.md) — adding model architecture
  packages.
- [`docs/backends.md`](docs/backends.md) — adding numerical backend packages.
- [`docs/development-workspace.md`](docs/development-workspace.md) — development
  workspace layout: canonical repository, worktrees, temporary-artifact
  conventions, and cleanup procedures.
- [`docs/sillytavern.md`](docs/sillytavern.md) — SillyTavern `Custom (OpenAI-compatible)` connection and sampler guide.
- [`experiments/011a-public-release-engineering/public-benchmark-results.md`](experiments/011a-public-release-engineering/public-benchmark-results.md) — bounded 27B CPU comparison across `8, 10, 12, 16` threads.
- [`experiments/`](experiments/) — immutable experiment archives and
  reproduction material.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — licensing and provenance.
