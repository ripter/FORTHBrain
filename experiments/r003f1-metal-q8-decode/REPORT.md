# R003.F.1 — Metal Q8_0 Decode Optimization

Assignment: R003.F.1  
Branch: `feature/metal-q8-decode-optimization`  
Starting commit (`main`): `da67b5f60fe6890f687792cf55ae77d30e98f038`  
Models:
- `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B)  
Hardware: Apple M3 Max (12P+4E, 128 GiB unified memory, Gforth 1.0.2 ARM64)  
Status: **COMPLETE — VALIDATED & QUALIFIED**

## Summary

R003.F.1 optimizes FORTHBrain's experimental Forth-controlled hybrid Metal Q8_0 projection kernels (`TIER-METAL-FUSED2-EXP`) while preserving **100% byte-identical complete-logit equivalence** with incumbent `b1` and native CPU `cpu_r002`.

Replacing the naive scalar 1-thread-per-row kernel (`b1`: `q8_0_projection_fused2`) with a qualified SIMD-group vectorized exact-`fused2` pair (`opt`):
- **`B = 1` (decode):** `q8_0_projection_fused2_s32_r1` (`tg_x = 128`, 32 threads/row, 272 B contiguous 8-block reads, exact even/odd FMA & pairwise reduction order).
- **`B >= 2` (prefill):** `q8_0_projection_fused2_t8_r4` (`tg_x = 64`, 8 threads per 4 rows, zero inner-loop shuffles, 4× activation reuse).

Key measured results:
- **27B Q8_0 GPU execution (16-step profile):** `139.89 ms/tok` (**`176.03 GB/s`**) → **`79.95 ms/tok` (`308.01 GB/s`)** — **`1.75×` faster GPU execution (`-59.94 ms/tok`, `+75.0%` bandwidth)**!
- **27B single-token decode (uncontended `Rep 0 w3_short`):** `3.86 tok/s` (`b1`) / `4.01 tok/s` (CPU R002) → **`5.05 tok/s` (`opt`)** — **`1.31×` faster than `b1`, `1.26×` faster than CPU R002**, and faster total request duration (`14.32 s` vs CPU's `14.87 s` and `b1`'s `17.56 s`)!
- **27B single-token decode (3-rep medians, Reps 1–2 overlapped unrelated `OrbStack Helper` ~8-core CPU spike):** `w3_short` `4.27 tok/s` (`1.19×` vs `b1`, `1.45×` vs CPU), `card185` `4.26 tok/s` (`1.16×` vs `b1`, `1.49×` vs CPU), `long512` `4.08 tok/s` (`1.30×` vs `b1`, `1.46×` vs CPU).
- **0.8B single-token decode (quiet host, 3-rep medians):** `w3_short` `32.69 → 36.83 tok/s` (`1.13×`), `card185` `31.90 → 36.48 tok/s` (`1.14×`), `long512` `31.14 → 34.55 tok/s` (`1.11×`).
- **Numerical correctness:** **306/306** real-tensor sweep rows byte-identical to `b1`, **111/111** projection-level adversarial/edge-case checks PASS, **232/232** complete `248,320`-float whole-model logit comparisons byte-identical (`max_abs = 0.0`, `nonfinite = 0`) across BOTH `Qwen3.5-0.8B` (116/116) and `Qwen3.8-27B` (116/116), and **10/10** fault/debug-layer tests PASS (`MTL_DEBUG_LAYER=1` clean, `live_bufs=0`, `live_grps=0`).
- **Rejected alternative:** `simd_fast_r4` (free-order `simd_sum`) reached `329.4 GB/s` in microbenchmarks but **FAILED** the fixed R003.B/C whole-model gates on both models (0.8B: `max_abs = 0.3437`, `max_srel = 0.2995`; 27B: `max_abs = 0.5972`, `max_srel = 0.4342`) and remains strictly unqualified.

## How to Try It

Interactive CLI chat (27B optimized Metal + R002 CPU overlay, default `METAL_KERNEL=opt`):
```bash
cd ~/dev/FORTHBrain-public
make metal-chat \
  METAL_MODEL=qwen38-27b \
  METAL_WORKERS=10 \
  METAL_BATCH=16 \
  METAL_CONTEXT=4096 \
  METAL_GEMM=r002 \
  METAL_ELEM=native
```
For reproducible comparison/recovery with the incumbent kernel:
```bash
make metal-chat METAL_MODEL=qwen38-27b METAL_KERNEL=b1 METAL_WORKERS=10 METAL_BATCH=16 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
```

OpenAI-compatible server for SillyTavern (endpoint `http://127.0.0.1:18632/v1`, model `qwen38-27b`):
```bash
./tools/server/run-server.sh \
  --model qwen38-27b \
  --backend metal \
  --workers 10 \
  --batch 16 \
  --context 4096 \
  --thinking off \
  --preserve on \
  --gemm r002 \
  --elem native \
  --port 18632 \
  --log-stats
```
Verified live in [`evidence/server-smoke.json`](evidence/server-smoke.json) (`turn1='OK'`, `turn2='COBALT-9'`, `metal_kernel=opt`) and [`evidence/cli-smoke.log`](evidence/cli-smoke.log) (`kernel=opt`).

## Whole-Model Benchmark Results

Chart: [`evidence/cpu-metal-performance-chart.png`](evidence/cpu-metal-performance-chart.png) ([`SVG`](evidence/cpu-metal-performance-chart.svg)).  
Raw data: [`evidence/bench-27b-raw.json`](evidence/bench-27b-raw.json), [`evidence/bench-08b-raw.json`](evidence/bench-08b-raw.json).  
Independent recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py) → [`evidence/performance-summary.json`](evidence/performance-summary.json).

### Qwen3.8-27B (Exact R003.E token IDs, `ctx=4096`, greedy, `max_new=48`, `decode_steps=47`)

**3-rep rotated medians [min–max]** *(note: Reps 1–2 overlapped unrelated `OrbStack Helper` ~8-core CPU contention, affecting all 3 engines; see [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md))*:

| Workload | Engine | Prefill tok/s | Decode tok/s | TTFT (ms) | Total (ms) | GPU exec (ms) | GPU cmds |
|---|---|---:|---:|---:|---:|---:|---:|
| `w3_short` (55t) | `fb-cpu-r002` | 11.68 [9.59–17.54] | 2.94 [2.92–4.01] | 4,709.9 | 20,729.4 | 0.0 | 0 |
| `w3_short` (55t) | `fb-metal-r002-b16-b1` | 8.68 [7.22–10.23] | 3.59 [3.13–3.86] | 6,337.9 | 19,424.9 | 10,258.8 | 12,240 |
| `w3_short` (55t) | **`fb-metal-r002-b16-opt`** | **8.78 [8.62–10.98]** | **4.27 [4.04–5.05]** | **6,265.2** | **17,276.6** | **7,537.4** | **12,240** |
| `card185` (166t) | `fb-cpu-r002` | 9.54 [8.26–16.61] | 2.85 [2.79–3.95] | 17,407.7 | 33,893.9 | 0.0 | 0 |
| `card185` (166t) | `fb-metal-r002-b16-b1` | 8.76 [8.06–10.04] | 3.66 [3.54–3.70] | 18,950.5 | 32,021.3 | 18,652.1 | 13,920 |
| `card185` (166t) | **`fb-metal-r002-b16-opt`** | **8.88 [8.46–10.28]** | **4.26 [3.96–4.32]** | **18,690.5** | **29,726.3** | **15,215.8** | **13,920** |
| `long512` (547t) | `fb-cpu-r002` | 8.94 [8.41–16.37] | 2.79 [2.69–3.76] | 61,175.6 | 78,042.1 | 0.0 | 0 |
| `long512` (547t) | `fb-metal-r002-b16-b1` | 8.78 [7.28–9.65] | 3.13 [2.30–3.63] | 62,331.2 | 77,328.9 | 51,401.4 | 19,680 |
| `long512` (547t) | **`fb-metal-r002-b16-opt`** | **8.69 [7.30–8.72]** | **4.08 [3.54–4.10]** | **62,922.4** | **74,421.7** | **41,771.2** | **19,680** |

**Uncontended `Rep 0 w3_short` snapshot (prior to host spike):**

| Engine | Prefill tok/s | Decode tok/s | TTFT (ms) | Total (ms) | GPU exec (ms) |
|---|---:|---:|---:|---:|---:|
| `fb-cpu-r002` | 17.54 | 4.01 | 3,136.9 | 14,867.7 | 0.0 |
| `fb-metal-r002-b16-b1` | 10.23 | 3.86 | 5,375.1 | 17,564.3 | 10,258.8 |
| **`fb-metal-r002-b16-opt`** | **10.98** | **5.05** | **5,010.5** | **14,319.1** | **7,385.6** |

*Historical context only (not fresh re-run):* archived R003.E fully GPU-offloaded `llama.cpp` Metal achieved `11.00 / 11.07 / 11.02 tok/s` decode and `110.38 / 141.69 / 184.09 tok/s` prefill on the same model/workloads (`2.18×`–`2.70×` faster decode vs our hybrid `opt` Metal; `10.1×`–`21.2×` faster prefill).

### Qwen3.5-0.8B (Quiet host, `nw=8`, `ctx=4096`, greedy, `max_new=48`, 3 rotated reps)

| Workload | CPU R002 Prefill / Decode | Metal `b1` Prefill / Decode | Metal `opt` Prefill / Decode | `opt` vs `b1` Decode |
|---|---:|---:|---:|---:|
| `w3_short` (55t) | 280.54 / 77.04 | 194.50 / 32.69 | **197.07 / 36.83** | **1.13×** |
| `card185` (166t) | 268.89 / 74.68 | 184.91 / 31.90 | **192.08 / 36.48** | **1.14×** |
| `long512` (547t) | 234.74 / 68.04 | 165.02 / 31.14 | **165.30 / 34.55** | **1.11×** |

Generated-token agreement: **100% identical across all engines and all 3 repetitions** on both 0.8B and 27B.

## Supporting Reports

- [`KERNEL-DESIGN.md`](KERNEL-DESIGN.md) — memory coalescing, 2-byte alignment, int32 dot safety, SIMD-group `fused2` exactness proof.
- [`CANDIDATE-DISPOSITIONS.md`](CANDIDATE-DISPOSITIONS.md) — all 8 evaluated kernels, microbenchmark throughput, numerical results, dispositions.
- [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md) — fixed pre-evaluation contract and verification pointers.
- [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md) — exact workloads, rotated schedule, host contention disclosure, RSS caveat.
- [`PROFILE-ANALYSIS.md`](PROFILE-ANALYSIS.md) — before/after 27B breakdown (`176.03 → 308.01 GB/s`), remaining bottlenecks, next recommendation.
- [`evidence/memory-ownership.json`](evidence/memory-ownership.json) — zero-copy ownership (`copied=0 B`, `mtl_alloc=29.303 GiB`).
- [`evidence/focused-regressions.json`](evidence/focused-regressions.json) — 14/14 focused regressions (incl. CPU-only startup without Metal dylib).
- [`evidence/archive-integrity.json`](evidence/archive-integrity.json) — byte-for-byte preservation of all earlier archives vs `da67b5f`.
