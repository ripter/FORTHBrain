# FORTHBrain Architecture

**The programmable neural computer.**

This document describes the current architecture. It is a map of what exists, not
a proposal for future modules. Planned capabilities are listed in
[`vision.md`](vision.md).

## 1. Design goals

FORTHBrain separates five concerns that are often fused in inference engines:

1. the public engine interface;
2. neural model architectures;
3. numerical operations;
4. hardware backends and runtime adapters;
5. applications and research harnesses.

The boundaries are intentionally small. An application should not be required to
use the CLI. A model architecture should not contain Apple-specific kernel names.
A numerical backend should be loadable without rewriting the engine. A research
experiment should be able to replace an operation and measure the result without
forking the project.

The current runtime is Gforth 1.0.2 on POSIX. Native ARM64 code is generated from
Forth-authored assembly and loaded through Gforth's `libcc` mechanism. That is a
current implementation choice, not a permanent compatibility limit.

## 2. Layers

![FORTHBrain System Architecture](../assets/diagrams/architecture.svg)

```mermaid
flowchart TD
  A[Applications<br/>CLI, OpenAI/SSE server, examples] --> B[Public engine<br/>forthbrain.fs]
  B --> C[Generation and chat<br/>src/generate-cached.fs, src/chat-session.fs]
  B --> D[Architecture packages<br/>architectures/]
  B --> E[Numerical operations<br/>src/nn-ops.fs and format modules]
  D --> E
  E --> F[Hardware backends<br/>backends/portable, backends/apple-arm64]
  F --> G[Gforth and POSIX runtime]
  H[Research experiments<br/>experiments/] -.-> B
```

### Public engine

[`forthbrain.fs`](../forthbrain.fs) is the application-independent entry point. It
contains no terminal, keyboard, HTTP, chat-template formatting, or CLI state. It
provides:

- Brain lifecycle: `fb-load` / `fb-load-check` / `fb-load-swap` (010A unified
  loading: metadata-driven architecture selection, per-configuration support
  classification `fb-support-class$`, complete tensor-layout admission at
  pre-flight (010A.1), failed-load recovery with the previous model
  preserved at pre-flight and a consistent unloaded state after a failed
  swap), `fb-open`, `fb-open-experimental-27b` (deprecated alias),
  `fb-close`, `fb-reset`, `fb-loaded?`.
- Model information (engine-level, CLI-independent; safe and consistent in
  the loaded, unloaded and failed-loading states): `fb-support-class`,
  `fb-support-class$`, `fb-model-config$`, `fb-model-name$`,
  `fb-model-architecture$`, `fb-model-params`, `fb-model-quant$`,
  `fb-model-bytes`, `fb-model-limitations$`, `fb-model-info-reset`,
  `fb-load-check-count`.
- Execution configuration: `fb-use-portable`, `fb-use-native`, `fb-use-auto`,
  `fb-use-precision`, `fb-use-reference`, `fb-profile$`, `fb-worker-count`.
- Tokenization and decoding: `fb-tokenize`, `fb-decode`, `fb-token-piece`.
- Generation: `fb-generate-tokens`, `fb-continue`, `fb-generate-text`,
  streaming, token hooks, and timing counters.
- Sampling: greedy and probabilistic samplers, seed control.
- Context and cache: `fb-context-used`, `fb-context-capacity`,
  `fb-cache-valid?`, `fb-rebuild`.
- Chat metadata: `fb-chat-template` exposes the exact GGUF template bytes.
- Identity: `fb-info`, vocabulary, context, layer count, and width.

The engine currently supports one Brain and one generation state per process.
Reentrant generation is rejected by the underlying implementation.

### Generation and chat

[`src/generate-cached.fs`](../src/generate-cached.fs) owns the
architecture-neutral cached generation loop. It dispatches through the selected
architecture package for allocation, prefill, step, rebuild, reset, context
history, and execution kind.

[`src/chat-session.fs`](../src/chat-session.fs) is a model-independent
conversation capability: structured turns, a system prompt, generation settings,
capability queries, and serializer selection. It has no CLI, tokenizer, or neural
execution dependency.

Chat serializers live under [`chat/`](../chat/). Selection reads the exact
`tokenizer.chat_template` bytes from the open GGUF, checks the declarative catalog,
and requires an exact template match before loading a serializer. The CLI does not
contain model-specific chat formatting logic.

### Architecture packages

[`architectures/`](../architectures/) contains selectively loadable model
implementations:

- `smollm2` — the dense Llama-style SmolLM2-135M reference package;
- `qwen35-0.8b` — the complete Qwen3.5-0.8B hybrid text trunk;
- `fixture` — a non-production registration/dispatch fixture.

Discovery reads `architectures/catalog.txt` as data. Package source is not
executed until selection or an explicit load. Selection is driven by GGUF
metadata and package validation. The qwen35 package also exposes an explicit
experimental selector for the validated Qwen3.8-27B text trunk.

### Numerical operations

[`src/`](../src/) contains the operation implementations and deferred boundaries.
Representative modules include:

- `nn-ops.fs` — normalization, RoPE, softmax, SwiGLU, and activation operations;
- `q4_0-q8_0.fs`, `quantize.fs` — quantized formats and quantizers;
- `f16.fs`, `bf16.fs` — FP16 and BF16 decode, dot, and GEMV operations;
- `attn-cached.fs`, `attn-cached-native.fs` — cached attention;
- `qwen35-block.fs`, `qwen35-recurrent.fs`, `qwen35-model.fs` — Qwen hybrid
  blocks and whole-model state;
- `act-probe.fs`, `act-contract.fs` — activation observation and intervention;
- `backends.fs` — backend catalog, compatibility gate, and candidate registry;
- `architectures.fs` — architecture catalog, selection, and contract dispatch.

Operations are bound through `DEFER` boundaries such as `op-matvec-q8_0`,
`op-matvec-f16`, `op-matvec-bf16`, `op-attn-cached`, `op-rmsnorm`,
`op-silu-mul`, `op-ssm-delta`, and `op-ssm-conv`. A replacement can be selected
without editing the model code. State-validity signatures invalidate persistent
state when a binding changes.

### Hardware backends

[`backends/`](../backends/) contains declarative packages:

- `portable` — portable Forth implementations, compatible with any supported
  Gforth target;
- `apple-arm64` — Forth-authored ARM64 NEON/SDOT implementations for quantized
  GEMV, FP16/BF16, cached attention, Gated DeltaNet, and causal convolution.

`backend.meta` is non-executable metadata. Compatibility is checked before the
backend source is loaded. Registration does not activate an operation; activation
is explicit.

### Applications

[`tools/cli/`](../tools/cli/) is the standalone interactive CLI. It is an
application of the engine, not the engine itself. It owns terminal rendering,
the slash-command registry, the line editor, chat display, progress rendering,
and statistics formatting.

[`server.fs`](../server.fs) and [`tools/server/`](../tools/server/) implement
the standalone loopback OpenAI-compatible HTTP/1.1 + SSE inference server,
embedding `forthbrain.fs` and `src/chat-session.fs` directly without loading
the CLI.

[`examples/`](../examples/) contains noninteractive embedding examples and
interactive demonstrations. `examples/embed-engine.fs` loads `forthbrain.fs`
without the CLI.

### Research experiments

[`experiments/`](../experiments/) is the immutable scientific record: reports,
raw measurements, independent reviews, corrections, oracles, and reproduction
scripts. Active build, benchmark, and test entry points write under ignored
`build/` by default. Historical scripts stored inside `experiments/` are
preserved verbatim and should be run only in a disposable export.

## 3. Repository map

| Path | Role |
| --- | --- |
| `forthbrain.fs` | Public engine interface. |
| `cli.fs` | Standalone CLI entry point. |
| `server.fs` | Standalone OpenAI-compatible HTTP/1.1 + SSE server entry point. |
| `src/` | Engine, numerical operations, generation, tokenization, state, and registries. |
| `src/arm64/` | Forth-authored ARM64 assembly generators. |
| `architectures/` | Selectively loadable model architecture packages. |
| `backends/` | Declarative hardware backend packages. |
| `chat/` | Chat serializer packages and exact template copies. |
| `tools/cli/` | Terminal UI, command registry, theme, and line editor. |
| `tools/server/` | Loopback HTTP/1.1 + SSE transport, JSON parser, and API handler. |
| `examples/` | Embedding examples and interactive demonstrations. |
| `bench/` | Build scripts, benchmark runners, and reference tooling. |
| `reference/` | Independent C/GGML/llama.cpp validation tools. |
| `tests/` | Focused correctness, numerical, terminal, and regression suites. |
| `docs/` | Introductory and contributor documentation. |
| `experiments/` | Historical research archives and evidence. |

## 4. Extension points

### Add a model architecture

Create a package under `architectures/<name>/`, add a catalog entry, implement
the `arch-*` contract, and validate the exact GGUF metadata and tensor inventory
before allocation. See [`architectures.md`](architectures.md).

### Add a numerical backend

Create a package under `backends/<name>/` with declarative `backend.meta` and a
source file that registers candidates against existing operation contracts.
Compatibility is checked before source loading; registration does not activate.
See [`backends.md`](backends.md).

### Add an application

Load `forthbrain.fs` and use the public engine interface. Do not depend on CLI
internals. `examples/embed-engine.fs` is a minimal example.

### Add a research experiment

Create a new directory under `experiments/`, record the starting commit,
environment, hypotheses, raw measurements, failures, and reproduction commands.
Do not rewrite earlier archives; issue corrections as new documents.

## 5. Runtime and portability boundaries

- The portable path is the baseline. It does not require Apple numerical
  libraries.
- The native path is optional and currently validated only on Apple ARM64
  Darwin with Gforth 1.0.2.
- Gforth supplies locals, deferred words, file I/O, `libcc`, mmap, and POSIX
  threads. These are runtime dependencies, not claims of portability to every
  Forth.
- Other operating systems, CPU architectures, and Forth environments require
  separate validation. They are research targets, not current support claims.
- The engine is single-controller: one Brain and one generation state per
  process. Multiple concurrent Brains are planned, not implemented.

## 6. Related documentation

- [`../README.md`](../README.md) — project introduction and quick start.
- [`vision.md`](vision.md) — research vision, principles, and roadmap.
- [`research.md`](research.md) — research method and representative evidence.
- [`architectures.md`](architectures.md) — architecture package guide.
- [`backends.md`](backends.md) — numerical backend guide.
