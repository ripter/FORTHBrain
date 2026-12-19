# FORTHBrain

**The programmable neural computer.**

## Vision and roadmap

FORTHBrain is an embeddable, programmable neural computing engine written in
Forth. It is not fundamentally a CLI application, HTTP server, chatbot, or
language-model-specific inference engine. LLM inference is its first major
application.

The broader objective is to make neural computation accessible, inspectable,
modifiable, extensible, and portable. Gforth is the current execution
environment, not the intended permanent limit of hardware or runtime
compatibility.

This document describes the long-term direction and the architectural principles
that guide it. It distinguishes current capabilities from research goals. See the
[README](../README.md), [`architecture.md`](architecture.md), and
[`research.md`](research.md) for what is implemented and validated today.

## 1. Positioning

FORTHBrain exposes neural networks as programs rather than black boxes. Its
operations, activations, state, and execution configuration are available for
direct inspection, replacement, and experimentation.

The intended experience is:

> Load a Brain. Talk to it. Examine it. Modify it. Experiment.

The project is for researchers and engineers who want to:

- understand how a model computes, not only what it outputs;
- replace numerical operations and measure the consequences;
- inspect and intervene on activations;
- compare numerical contracts against independent oracles;
- add model architectures or hardware backends without forking the engine;
- embed neural execution in another application or, eventually, a smaller
  device.

FORTHBrain is in active research and early public development: it has been
published as pre-release alpha tags (`v0.1.0-alpha.1`, followed by the `v0.1.0-alpha.2` correction cycle) for inspection and
experimentation, but it is not production-ready.

## 2. Architectural principles

- **An embeddable engine, not an application.** Applications consume a public
  engine interface. The core must not depend on application code, and application
  code must not be required to use the core.
- **Applications are independently loadable.** CLI, future API server, GUI,
  robotics, and other integrations should not require one another.
- **Model architectures are independently loadable.** Architecture packages are
  discovered declaratively and loaded only after metadata validation.
- **Numerical backends are independently loadable.** Backend metadata is data;
  executable source is loaded only after compatibility checks. Registration does
  not activate an operation.
- **Load only what is needed.** A target should load the runtime facilities,
  numerical implementations, model architectures, and application components it
  actually uses.
- **Replaceable operations.** Numerical work crosses explicit deferred
  boundaries. A replacement must preserve the operation contract and invalidate
  persistent state when necessary.
- **Profiles are data.** Optimization and numerical profiles use stable
  implementation identifiers and compatibility metadata, never execution-token
  addresses or native pointers.
- **Portability is demonstrated, not assumed.** Forth code is not automatically
  portable across Gforth, POSIX, Apple ARM64, Raspberry Pi Linux, or other Forth
  environments. Each target claim must be measured and documented.
- **Preserve the record.** Experiments, negative results, corrections, and
  independent reviews are archived. Claims are narrowed or withdrawn by new
  documents, not silent rewrites.
- **Separate the dimensions.** Mathematical accuracy, reference compatibility,
  execution performance, and model behavioral quality are different claims.

## 3. Research directions

None of the following are implemented unless explicitly stated. They are research
directions, not a product roadmap promise.

### 3.1 Brainware

Persistent and shareable:

- numerical profiles;
- neural modifications;
- activation interventions;
- learned state;
- hardware optimization profiles;
- Brain-specific configurations.

The long-term goal is for users to save, restore, exchange, and experiment with
changes to Brains without necessarily modifying the original model file. A
Brainware artifact should be inspectable and portable across compatible
configurations, not an opaque binary patch.

### 3.2 Core Brain

Investigate whether a small, approximately one-billion-parameter, tool-capable
model can serve as an always-resident coordinating intelligence. A Core Brain
could delegate work to:

- larger specialist Brains;
- local and remote language models;
- vision models;
- deterministic tools;
- persistent memory;
- hardware controllers;
- external services.

Potential research questions:

- Can a small coordinating Brain accomplish tasks normally requiring a much
  larger standalone model?
- How reliably can it select tools and delegate work?
- Can it minimize specialist-model usage, latency, memory consumption, and
  energy consumption?
- Can it retain useful functionality when disconnected from larger models?
- Can orchestration behavior improve through training and experience?

MiniCPM is a potential future architecture candidate. It is not currently
supported.

### 3.3 Neural mapping

Systematic exploration of neural activations and their effects on model behavior.
Potential experiments include:

- identifying candidate behavior-associated neurons;
- measuring intervention effects;
- testing reproducibility;
- mapping activation interactions;
- creating shareable neural intervention profiles.

Individual neurons are not assumed to have universal or exclusively defined
semantic functions. Experiment 008 is a bounded activation-intervention study, not
a complete neural map.

### 3.4 Numerical research and self-optimization

Investigate:

- whether greater local mathematical accuracy improves model behavior;
- alternative numerical execution contracts;
- automated operation selection;
- hardware-specific optimization;
- self-optimization of neural execution;
- performance versus precision trade-offs.

The existing numerical profiles and autotuner are early steps. Experiment 009
preserved a negative autotuning result: the selected profile was slower than the
static native default on the independent workload. That result is part of the
record.

### 3.5 Continual learning and training

Explore whether Brains can incorporate corrections, experiences, and new
information through ordinary interactions. This is distinct from existing
inference-time activation intervention, which changes a forward pass without
changing model weights. Training capabilities are not implemented.

### 3.6 Embedded systems and robotics

The long-term goal is to develop and experiment with Brains on powerful hardware,
then transfer appropriate learned state, modifications, and hardware-specific
execution profiles to smaller systems.

Potential targets include Raspberry Pi and alternative Forth environments. These
targets are not currently supported or validated. The portable path is a
foundation, not a portability guarantee.

## 4. Roadmap

The current engineering priorities are listed below. Engineering milestones are
distinct from longer-term research projects.

| Priority | Item | Type | Current status |
| ---: | --- | --- | --- |
| 1 | Complete-model performance engineering | Engineering | Completed (`009I.4`–`009I.6.R`, bounded CPU benchmark `011A`; opt-in via `--gemm r002 --elem native`) |
| 2 | Incremental conversation state reuse | Engineering | Completed (`009I.4C`, `009I.4D.1`, `010B.3`) |
| 3 | OpenAI-compatible API server | Engineering | Completed (`010B.1`–`010C.2`) |
| 4 | Brainware persistence and sharing | Research/engineering | Exploratory |
| 5 | Advanced self-optimization | Research | Exploratory |
| 6 | Additional hardware and runtime targets | Engineering/research | Exploratory |
| 7 | Training capabilities | Research | Exploratory |
| 8 | Multiple concurrent Brains | Engineering | Planned |
| 9 | Core Brain orchestration and specialist delegation | Research | Exploratory |

The ordering reflects current engineering priorities, not a commitment to dates
or a claim that later research projects will succeed.

## 5. Current status

Implemented and validated today includes:

- portable Forth neural execution;
- Forth-authored ARM64 native kernels;
- GGUF loading and selective architecture packages (`fb-load`);
- SmolLM2-135M, Qwen3.5-0.8B, and Qwen3.8-27B text-trunk execution;
- standalone OpenAI-compatible HTTP/1.1 + SSE inference server (`server.fs`) with exact-prefix state reuse;
- replaceable numerical operations and independent backends;
- precision-preserving and reference-compatible numerical profiles;
- activation observation, intervention, and restoration;
- persistent recurrent and attention state;
- an embeddable public engine and an interactive CLI;
- reproducible numerical research archives.

Not implemented:

- vision or multimodal inference;
- MTP or speculative decoding;
- GPU acceleration;
- training;
- Brainware;
- multiple concurrent Brains;
- Core Brain orchestration;
- validated Raspberry Pi or alternative-Forth support.

See [`research.md`](research.md) for the evidence behind current claims and
[`architecture.md`](architecture.md) for the implemented boundaries.
