# R003.E Milestone 5 — Cross-Engine 27B Benchmark Methodology

## Verified Model & Host

- **Model:** `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- **Host:** Apple M3 Max (12P+4E, 128 GiB unified memory)
- **Order & isolation:** Strictly sequential execution, rotated engine order across 3 repetitions (`Rep 0: cpu, metal-stock, metal-r002, llamacpp`; `Rep 1: metal-stock, metal-r002, llamacpp, cpu`; `Rep 2: metal-r002, llamacpp, cpu, metal-stock`). Owner services (`acestep`, `llama-server` port 8081) left untouched.

## Exact Workloads (`evidence/workloads.json`)

All three engines received **identical integer token-ID arrays** (cross-checked against `llama-server` `/tokenize`: **exact match on all 3 workloads**):

| Workload | Tokens | Serialized Bytes | Tokenizer Match vs `llama-server` |
|---|---:|---:|---|
| `w3_short` | 55 | 272 | Exact (`55/55`) |
| `card185` | 166 | 800 | Exact (`166/166`) |
| `long512` | 547 | 2,869 | Exact (`547/547`) |

- Context capacity: `4096`
- Sampling: greedy (`temperature=0.0`, `top_k=1`)
- Requested generation budget: `max_new=48` (`48/48` generated on all 36 runs; zero early EOG)
- Warm-up: excluded from steady-state measurements (`FORTHBRAIN`: 2-token warm-up pass; `llama-server`: unrelated `[999, 1000]` 2-token pass to avoid LCP cache overlap)

## Engine Configurations & Coverage

| Config | GPU Coverage | CPU Coverage | Workers / Batch | Context / KV | Extra Notes |
|---|---|---|---|---|---|
| `fb-cpu-r002` | None (0%) | All 497 projections + attn + SSM + norms | `nw=10`, `B=8` | `4096`, F32 KV | R002 BF16 GEMM + native NEON elementwise; `reuse=off` |
| `fb-metal-stock-b16` | 448 Q8_0 projections (`24.62 GB`, 83.43% proj bytes) | 49 BF16 projections (`4.89 GB`) + attn + SSM + norms | `nw=10`, `B=16` | `4096`, F32 KV | Fixed default Metal (`nocopy`, `grouped`, `b1`, stock CPU base); `reuse=off` |
| `fb-metal-r002-b16` | 448 Q8_0 projections (`24.62 GB`, 83.43% proj bytes) | 49 BF16 projections (`4.89 GB`) + attn + SSM + norms | `nw=10`, `B=16` | `4096`, F32 KV | Best tested hybrid Metal (`nocopy`, `grouped`, `b1`, R002 BF16 GEMM + native NEON elem); `reuse=off` |
| `llamacpp-metal` | Full (`66/66` layers offloaded to `MTL0`) | `token_embd` row lookup (`CPU_Mapped 1,288 MiB`) | `t=10`, `b=2048`, `ub=512` | `4096`, F16 KV, `fa=on` | `/opt/homebrew/bin/llama-server` `1.2.0 (build 13368, commit 7b923e60a)`, `ggml 1.3.0`, `REPACK=1`, `load_mode=mmap` |

*Coverage disclosure:* `fb-metal-*` is a **hybrid** backend (Q8_0 projections only on GPU; BF16 projections, attention, recurrent DeltaNet, and norms on CPU), whereas `llamacpp-metal` is **fully GPU-offloaded**. That coverage gap is the primary object of this baseline.

## Timing & Memory Metric Definitions

- **Decode throughput denominator:** Both engines match! FORTHBrain reports `decode_steps = n_gen - 1 = 47` committed forward passes after prefill logits (`decode_us / 47`). `llama.cpp` `timings.predicted_ms / predicted_per_second` likewise divides `eval time` by `predicted_n - 1 = 47` (verified on `w3_short`: `1237.75 ms / 15 = 82.52 ms/tok = 12.12 tok/s`).
- **Engine vs client timing:** FORTHBrain metrics are driver-internal timings (`prefill_us`, `ttft_us`, `decode_us`, `total_us`); `llama-server` reports both engine-internal (`timings.prompt_ms`, `timings.predicted_ms`) and client-observed SSE timings (`client_ttft_ms`, `client_total_ms`).
- **Peak RSS scope:** macOS `/usr/bin/time -l` whole-process `maximum resident set size` (child `llama-server` signaled directly with `SIGTERM` so `/usr/bin/time -l` captures its real RSS). As documented in [`MEMORY-OWNERSHIP.md`](MEMORY-OWNERSHIP.md), `fb-metal-*` CPU RSS (`~4.9 GiB`) does **not** include the `24.62 GB` of zero-copy Q8_0 file-backed weights wired into GPU page tables (`MTLDevice.currentAllocatedSize = 31.46 GB`).

## Token Agreement

- **All FORTHBrain configs × 3 reps:** `100%` identical 48-token sequences on `w3_short`, `card185`, and `long512`.
- **`llamacpp-metal` vs FORTHBrain:** `w3_short` **48/48 exact match**, `card185` **48/48 exact match**, `long512` matches first **21/48 tokens** identically (divergence at token 21 due to F16 flash-attention vs F32 causal attention rounding).

## Reproduce

```bash
python3 experiments/r003e-metal-qwen27b/tools/run_27b_benchmark.py \
  --workloads w3_short,card185,long512 --reps 3 --max-new 48 --context 4096
python3 experiments/r003e-metal-qwen27b/tools/recalc_summary.py
```
