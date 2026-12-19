# FORTHBrain Roadmap

FORTHBrain separates **completed/active engineering milestones** from **exploratory long-term research directions**. Dates are intentionally omitted; exploratory items are research hypotheses, not delivery promises.

---

## 1. Completed Engineering Foundations (Through `v0.1.0-alpha.1`, with `v0.1.0-alpha.2` Corrections Prepared)

| Area | Status | Evidence |
|---|---|---|
| Portable Forth Core (`SmolLM2-135M`, `Qwen3.5-0.8B`, `Qwen3.8-27B` text trunk) | **Implemented** | `forthbrain.fs`, `architectures/`, `007`–`009I.3`, `010A` |
| Forth-Authored Native Apple ARM64 Kernels & Pthread Worker Pool | **Implemented (opt-in `--gemm r002 --elem native` for Qwen)** | `src/arm64/`, `backends/apple-arm64/`, `003A`, `009H`, `009I.6`, `011A` |
| Live Activation Observation, Intervention & Bit-Exact Restoration | **Implemented** | `src/act-probe.fs`, `examples/activation-research-demo.fs`, `008`–`008D` |
| Incremental KV/SSM Prefix State Reuse | **Implemented** | `009I.4C`, `009I.4D.1`, `010B.3` |
| Standalone OpenAI-Compatible HTTP/1.1 + SSE Server | **Implemented (loopback, single-flight)** | `server.fs`, `tools/server/`, `010B.1`–`010C.2` |
| Public Release Engineering & Presentation Prep | **Prepared for review / alpha.2 preparation** | `011A`, `011B`, `012C`–`012E` |

---

## 2. Near-Term Engineering Priorities (Post-`v0.1.0-alpha.2`)

1. **Owner release sign-off for alpha.2:** Finish the release-preparation checks and publish `v0.1.0-alpha.2` from the verified correction cycle; `v0.1.0-alpha.1` remains the published initial preview.
2. **Metal GPU acceleration research:** Evaluate Forth-orchestrated Apple Silicon GPU execution after the CPU correction release is published.
3. **Expanded architecture & model coverage (e.g., Qwen4, MoE):** Not yet started; deferred until after `v0.1.0-alpha.2`.
4. **Multi-Brain concurrency:** Currently single-Brain / single-generation-state per process.
5. **Security & hostile-input hardening:** Fuzzing GGUF parsing and HTTP request boundaries.

---

## 3. Exploratory Research Directions

- **Brainware:** Persistent, shareable numerical profiles, neural interventions, and learned state decoupled from base `.gguf` weights.
- **Neural mapping:** Systematic characterization of activation behaviors without assuming universal single-neuron semantics.
- **Advanced numerical research & self-optimization:** Precision/performance contracts beyond R001 and `src/autotune.fs`.
- **Continual learning / training:** Weight or persistent-state updates beyond inference-time forward-pass interventions.
- **Additional targets & Core Brain:** Linux/Raspberry Pi validation, alternative Forth runtimes, and small-model orchestration (`Core Brain`).

See [`docs/vision.md`](vision.md) for architectural principles and detailed research questions.
