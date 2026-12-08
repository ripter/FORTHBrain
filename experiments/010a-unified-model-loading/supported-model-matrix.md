# 010A — Supported model matrix

Model architecture identifiers, configurations, support classification and
documented limitations as of 010A. Classification is decided by the engine's
declarative supported-configuration table (keyed by the catalog package id
and the package's own validation probe result), **not** by file name.

Legend: **supported** = validated configuration in the supported set;
**experimental** = validated by the package but not yet in the supported set
(none today); **unsupported** = refused with a diagnostic.

| Configuration | Architecture (GGUF) | Package id | Config probe result | Class | Quantization summary (recorded files) | Limitations |
|---|---|---|---|---|---|---|
| SmolLM2-135M (30 layers, width 576, FFN 1536, 9/3 heads, vocab 49152) | `llama` | `smollm2` | `smollm2-135m` | **supported** | `f32=61 q4_0=207 q4_1=3 q8_0=1` | sequential prefill only (requested batched prefill falls back to per-token); validated on the recorded SmolLM2-135M-Instruct-Q4_0 reference Brain |
| Qwen3.5-0.8B (24 layers, width 1024, FFN 3584, 8/2 heads, full-attention interval 4) | `qwen35` | `qwen35-0.8b` | `qwen35-0.8b` | **supported** | `f32=133 f16=94 q8_0=93` (Q8_K_XL) | validated on the recorded Qwen3.5-0.8B-UD-Q8_K_XL GGUF; the reference profile is portable-only; batched prefill validated to effective batch 8 at 8 workers |
| Qwen3.8-27B text trunk (64 trunk layers, width 5120, vocab 248320; graduated in 010A) | `qwen35` | `qwen35-0.8b` | `qwen35-27b` | **supported** | `f32=360 q8_0=453 bf16=53` (Q8_K_XL) | text trunk only (the trailing MTP block and vision tensors are not executed); large footprint (about 28 GiB process RSS on the tested host, mostly mmap); native decode about 1 token/s on the tested M3 Max; validated at 10 workers; keep workloads bounded |
| any other `qwen35` GGUF (e.g. other sizes, unvalidated variants) | `qwen35` | — | — | **unsupported** (fails closed at validation; diagnostic lists the supported configurations) | — | — |
| any other `llama` GGUF (non-SmolLM2-135M dims) | `llama` | `smollm2` | — | **unsupported** (fails closed; never validated) | — | — |
| any other architecture (e.g. `qwen2`, known future ids) | varies | — | — | **unsupported** (no catalog package; diagnostic lists registered architectures) | — | — |

## Model architecture vs support status

- The **architecture identifier** (e.g. `qwen35`) identifies the
  implementation package, not support status. Both the 0.8B and the 27B
  share the `qwen35` package; supporting the 27B does **not** imply every
  `qwen35` GGUF is supported — the configuration probe gates on the exact
  validated profiles.
- **Support status is separate from numerical experimentation**: a
  supported model may use experimental numerical operations (reference
  profile, strict-parity kernels) when explicitly requested, and a model's
  loadability never depends on which kernels are selected.

## Model information reported at load (recorded files)

| Field | SmolLM2-135M | Qwen3.5-0.8B | Qwen3.8-27B |
|---|---|---|---|
| class | supported | supported | supported |
| config | smollm2-135m | qwen35-0.8b | qwen35-27b |
| layers / width / vocab | 30 / 576 / 49152 | 24 / 1024 / 248320 | 64 / 5120 / 248320 |
| general.parameter_count | absent (reported unknown) | absent | absent |
| working set (state+scratch+batch) | 188,802,084 B (cap 2048) | 70,582,272 B (cap 2048) | 165,324,032 B (cap 2048) |

(The working-set figure is the engine-allocated state; the mmap'd weight
file is separate — about 0.26 GB / 1.19 GB / 31.46 GB respectively.)
