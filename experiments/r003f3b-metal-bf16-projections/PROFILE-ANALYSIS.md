# R003.F.3B — Profile Analysis (Qwen3.8-27B on Apple M3 Max)

## 1. Per-Operation Profile (`evidence/profile-27b-r003f3b.json`)

> **Instrumentation note**: `pf-install` temporarily wraps `op-matmul-q8_0` to time Q8_0 calls, which intentionally fails `q35m-ops-batch-compatible?` and causes `prefill176` inside the profiler to run sequentially at `B=1`. Production benchmarks (`bench-27b-raw.json`, `bench-27b-long-raw.json`) do **not** wrap ops and run at full `eff_b=32`.

### Pure 16-Step Decode Breakdown (`p16_plus_d16 - p16_only`, ms)

| BF16 Mode | `grp` | Decode Wall | Q8_0 GPU | BF16 `output` | BF16 Q/K/V | DeltaNet+Conv | Attn+Norm+Elem+Q | GPU Wait | `cmds` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` (CPU BF16) | 1 | 4,669.6 | 1,425.7 | 321.4 | 317.6 | 97.3 | 117.1 | 3,696.6 | 3,840 |
| **`auto` (default)** | **1** | **2,901.1** | **924.6** | **149.6** | 330.7 | 118.7 | 144.6 | **2,343.6** | 3,856 |
| `output` | 1 | 2,964.1 | 934.0 | 154.6 | 320.9 | 99.3 | 124.2 | 2,381.8 | 3,856 |
| `strict` | 1 | 2,988.9 | 856.2 | 131.4 | 1.4* | 115.6 | 153.3 | 2,717.5 | 4,112 |
| `strict` | 0 | 3,152.1 | 799.6 | 133.3 | 597.5 | 102.4 | 140.3 | 2,604.9 | 4,624 |
| `dd_exp` (research) | 1 | 2,745.4 | 876.1 | 115.0 | 1.4* | 121.2 | 158.4 | 2,426.4 | 4,112 |
| `f32_exp` (research) | 1 | 3,430.6 | 1,070.7 | 108.3 | 1.4* | 124.8 | 152.9 | 2,938.4 | 4,112 |

*\*In grouped modes (`strict grp=1`, `dd_exp`, `f32_exp`), BF16 Q/K/V dispatches execute inside the shared command buffer, so their execution time appears inside `GPU Wait` / `Wall` rather than the per-call `bf16_qkv` timer.*

### Key Finding 1 — Why `bf16=off` Hurt Q8_0 Decode by +66%

Offloading `output.weight` from CPU R002 (`20.1 ms/tok`) to GPU `a6_cert_s8` (`9.35 ms/tok`) saves **171.8 ms** over 16 decode steps (~**10.7 ms/tok**). Yet total 16-step decode dropped by **1,768.5 ms** (**110.5 ms/tok** — `4,669.6 → 2,901.1 ms`)!

The profiler isolates the cause: **Q8_0 GPU execution itself dropped from `1,425.7 ms` (`bf16=off`) to `924.6 ms` (`auto`) and `856.2 ms` (`strict`)** — a **+501 to +570 ms (+54–66%) penalty on Q8_0 alone** when 10-core CPU `output.weight` bursts interleave with Metal command buffers. On Apple M3 Max's shared package power/memory fabric, running `output.weight` on Metal both accelerates the BF16 projection by `2.15×` *and* avoids GPU P-state downclocking / unified-memory-controller contention during Q8_0 decode.

### Key Finding 2 — QKV Command-Buffer Grouping Isolation (`strict grp=1` vs `grp=0`)

Grouping BF16 Q, K, and V projections into a single command buffer per full-attention layer (deduplicating input activation uploads):

| Metric | `strict grp=1` | `strict grp=0` | Grouping Delta |
|---|---:|---:|---:|
| Profile `prefill176` (`B=1` fallback) | 40,169.9 ms | 43,439.6 ms | **−7.5%** (`−5,632` cmds) |
| Profile `p16_only` | 3,430.7 ms | 3,816.5 ms | **−10.1%** (`−512` cmds) |
| Profile `decode16` | 2,988.9 ms | 3,152.1 ms | **−5.2%** (`−512` cmds) |
| Bench `w3_short` decode (median) | **5.27 tok/s** | 5.08 tok/s | **+3.7%** (`−1,536` cmds) |
| Bench `card185` decode (median) | **5.16 tok/s** | 4.94 tok/s | **+4.5%** (`−1,536` cmds) |
| Bench `w3_short` prefill (median) | **25.60 tok/s** | 25.52 tok/s | +0.3% (`−1,536` cmds) |
| Bench `card185` prefill (median) | **25.37 tok/s** | 25.23 tok/s | +0.6% (`−1,536` cmds) |

Grouping unambiguously reduces command-buffer overhead by **1,536 command buffers** per 48-token request and improves decode throughput by **3.7%–4.5%** on short/medium prompts.

## 2. Long-Context Behavior & DVFS / Power-Budget Cliff (`long512` and `long1200`)

Whole-model 27B medians (`evidence/bench-27b-raw.json`, `evidence/bench-27b-long-raw.json`):

| Engine | `w3_short` (55t) | `card185` (166t) | `long512` (547t) | `long1200` (1,352t) |
|---|---:|---:|---:|---:|
| `fb-cpu-r002` | 18.11 / 4.07 | 16.81 / 4.01 | 15.88 / 3.84 | 14.02 / 3.45 |
| `fb-metal-f2-b32` (`off`) | 23.39 / 3.54 | 23.52 / 3.36 | 17.57 / 2.21 [2.18–3.16] | 17.10 / 2.80 |
| **`fb-metal-bf16-auto-b32`** | **25.73 / 5.46** | **25.45 / 5.05** | 19.14 / 2.15 [2.13–2.15] | 9.95 / 2.02 |
| `fb-metal-bf16-output-b32` | 23.84 / 5.41 | 23.57 / 5.03 | **21.24 / 4.67** [2.14–4.68] | 13.81 / 2.99 [2.02–3.97] |
| `fb-metal-bf16-strict-b32` | 25.60 / 5.27 | 25.37 / **5.16** | 18.94 / 3.22 | 9.62 / 1.68 |
| `fb-metal-bf16-strict-nogrp-b32` | 25.52 / 5.08 | 25.23 / 4.94 | 19.07 / 3.24 [3.15–4.03] | — |

Observations:
1. On **short and medium prompts (`w3_short`, `card185`)**, `auto` and `strict` are rock-solid across all 3 reps (`5.45–5.49` / `4.98–5.19` decode tok/s, `25.34–25.79` prefill tok/s).
2. On **long sustained prompts (`long512`, `long1200`)**, **all Metal configurations show a bimodal ~2× GPU latency shift** (e.g., `output` hit `2.14` in r0 then `4.68/4.67` in r1/r2 on `long512`, and `2.02` in r0 then `3.97` in r1 on `long1200`; `strict-nogrp` hit `4.03` in r0 then `3.24/3.15` in r1/r2). Notice `auto` and `strict` stayed in the slower state on `long1200` (`9.95 / 2.02` and `9.62 / 1.68`).
3. This is **consistent with Apple M3 Max GPU clock/DVFS throttling** or memory-controller power-budget transitions during long un-pipelined Metal command streams (`15,000–24,000` synchronous `waitUntilCompleted` command buffers per request — **500+ sync waits per token**!). Notice `cpu_r002` exhibits zero bimodality (`15.88/3.84` on `long512`, `14.02/3.45` on `long1200`).
4. **Even in `auto` and `strict`**, CPU-side operations and GPU synchronization (`sync_waits = 11,840–24,432`) still account for **~80–85% of decode wall time** (e.g., `auto` `decode16`: `2,343.6 ms` wait vs `2,901.1 ms` wall), because DeltaNet, full attention, RMSNorm, RoPE, SiLU/sigmoid gating, residual adds, and Q8_0 activation quantization still execute on the CPU between synchronous GPU command buffers!

## 3. Memory Ownership (`evidence/memory-ownership.json`)

All Metal runs operate zero-copy on the read-only `mmap` GGUF (`copied_bytes = 0`):

| Model / Engine | `mapped_bytes` | `copied_bytes` | `peak_rss_mib` (CPU-faulted mmap) | `peak_footprint_mib` |
|---|---:|---:|---:|---:|
| 27B `fb-cpu-r002` | 0 | 0 | 28,442.19 | 278.30 |
| 27B `fb-metal-f2-b32` (`bf16=off`) | 31,458,000,896 | 0 | 4,976.75 | 5,137.29 |
| 27B `fb-metal-bf16-auto-b32` | 31,458,000,896 | 0 | 2,551.00 | 2,710.30 |
| 27B `fb-metal-bf16-output-b32` | 31,458,000,896 | 0 | 2,550.62 | 2,709.99 |
| **27B `fb-metal-bf16-strict-b32`** | **31,458,000,896** | **0** | **310.83** | **469.07** |
| 0.8B `fb-cpu-r002` | 0 | 0 | 1,201.77 | — |
| 0.8B `fb-metal-bf16-auto-b32` | 1,186,443,520 | 0 | 852.09 | — |

`peak_rss` reflects **CPU-faulted mmap pages** (not duplicate VRAM). Moving `output.weight` (~2.5 GB) to Metal halves CPU RSS (`4,977 → 2,551 MiB`); moving all 49 BF16 projections (~4.89 GB) to Metal cuts CPU RSS by **16×** (`4,977 → 311 MiB`, `peak_footprint = 469 MiB`)!

## 4. What Governs the Remaining Gap to `llama.cpp` Metal?

BF16 projections are **no longer the primary bottleneck** for short/medium decode:
- `auto` hits **5.46 decode tok/s** on `w3_short`, matching R003.F.3A's conditional projection (**5.46–5.56 decode tok/s**) under strict `TIER-FUSED2`!
- In `strict` `decode16` (`2,989 ms`), BF16 `output.weight` is only `131 ms` (**4.4%** of decode!), while **GPU-to-CPU synchronization (`2,717 ms` wait across `4,112` synchronous command buffers)** and CPU-side **DeltaNet / attention / RMSNorm / RoPE / elementwise / quantization** dominate.
- Closing the remaining gap to `llama.cpp` Metal requires **GPU-resident graph execution** (moving DeltaNet, attention, norms, RoPE, elementwise ops, and quantization onto Metal and collapsing ~245 sync waits per token down to ~1 per token).
