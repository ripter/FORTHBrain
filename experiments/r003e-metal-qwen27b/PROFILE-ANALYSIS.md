# R003.E Milestone 7 — 27B Hybrid Metal Bottleneck Profile & Next Optimization

Source data: [`evidence/profile-27b.json`](evidence/profile-27b.json), [`evidence/profile-27b.log`](evidence/profile-27b.log) (collected by [`forth/profile-27b-metal.fs`](forth/profile-27b-metal.fs) / [`tools/run_profile_27b.py`](tools/run_profile_27b.py) on `Qwen3.8-27B-UD-Q8_K_XL.gguf`, `metal-r002-b16`, `nocopy`, `grouped`, `workers=10`).

## Per-Operation Breakdown

### 1. Single-Token Decode (`16` committed steps, **`251.23 ms/tok`** = `3.98 tok/s`)

| Component | Total (µs) | Per Token (ms) | % of Wall | Calls / Token | Notes |
|---|---:|---:|---:|---:|---|
| **GPU Q8_0 wait (blocking)** | `3,011,917` | **188.24** | **74.93%** | 240 waits | `q8_mv` (`86.15 ms`, 34.29%) + `grp_wait` (`105.25 ms`, 41.89%) |
| *— of which GPU kernel exec* | `2,127,061` | *132.94* | *52.92%* | 448 projs | **185.2 GB/s effective BW** (24.62 GB / 0.1329 s) |
| *— of which wait/sync bubble* | `884,856` | *55.30* | *22.01%* | 240 cmds | Blocking round-trip latency + wakeup overhead |
| **CPU BF16 `attn_q/k/v`** | `334,613` | **20.91** | **8.32%** | 48 | `16 × (q, k, v)` (`2.35 GB`) |
| **CPU BF16 `output.weight`** | `334,105` | **20.88** | **8.31%** | 1 | `248320 × 5120` (`2.54 GB`) |
| CPU elementwise (`silu`, `sigmul`, `add`) | `87,016` | 5.44 | 2.16% | 256 | Native NEON |
| CPU `ssm_conv` | `63,156` | 3.95 | 1.57% | 48 | Depthwise conv1d |
| CPU `ssm_delta` | `47,410` | 2.96 | 1.18% | 48 | Gated DeltaNet state update |
| CPU `rmsnorm` | `23,796` | 1.49 | 0.59% | 2,881 | Native NEON |
| CPU `full_attn` | `12,825` | 0.80 | 0.32% | 16 | Cached GQA (at short depth) |
| CPU `quantize_q8` | `7,949` | 0.50 | 0.20% | 240 | F32 → Q8_0 |
| GPU encode+commit (`gpu_sub_us`) | `32,711` | 2.04 | 0.81% | 240 | Negligible |

*(Note: `gpu_wait_us` overlaps CPU work executed between async commit and wait, so individual columns are not strictly additive.)*

### 2. Batched Prefill `B=16` (`176` tokens = 11 chunks, **`97.90 ms/tok`** = `10.21 tok/s`)

| Component | Total (µs) | Per Token (ms) | % of Wall | Calls / Chunk | Notes |
|---|---:|---:|---:|---:|---|
| **GPU Q8_0 wait (blocking)** | `13,598,522` | **77.26** | **78.92%** | 240 waits | `q8_mm` (`28.07 ms`, 28.67%) + `grp_wait` (`49.79 ms`, 50.86%) |
| *— of which GPU kernel exec* | `12,584,306` | *71.50* | *73.04%* | 448 projs | Naive scalar kernel re-reads weights per token |
| **CPU BF16 `attn_q/k/v` GEMM** | `1,779,667` | **10.11** | **10.33%** | 48 | R002 BF16 GEMM on 10 CPU workers |
| CPU `full_attn` | `408,607` | 2.32 | 2.37% | 256 | Causal per-token GQA |
| CPU `ssm_delta` | `370,058` | 2.10 | 2.15% | 768 | Causal recurrent updates |
| CPU elementwise | `275,748` | 1.57 | 1.60% | 1,216 | Native NEON |
| CPU `rmsnorm` | `188,282` | 1.07 | 1.09% | 46,080 | Native NEON |
| CPU `ssm_conv` | `139,918` | 0.79 | 0.81% | 768 | Depthwise conv1d |
| CPU `quantize_q8` (batch) | `133,299` | 0.76 | 0.77% | 240 | Calls scalar quant per token |
| CPU BF16 `output.weight` | `20,125` | 0.11 | 0.12% | 1/req | Amortized over 176 tokens |

## Top 3 Bottlenecks

1. **Q8_0 Metal kernel efficiency & memory bandwidth (52.9% of decode / 73.0% of prefill):**  
   `q8_0_projection_fused2` uses 1 thread per output row with scalar `uchar` loads and zero SIMD-group reduction. It achieves only **`185.2 GB/s`** during 27B decode (less than half of M3 Max's `~400 GB/s` GPU memory bandwidth), and at `B=16` prefill it re-reads and re-unpacks each 34-byte block 16 times independently (`71.5 ms/tok` vs `llama.cpp`'s `5.43 ms/tok`).
2. **240 blocking CPU↔GPU synchronization waits per token (22.0% of decode = `55.3 ms/tok`):**  
   Every layer stops 3–4 times to call `waitUntilCompleted` so CPU RMSNorm, SiLU, residual add, and attention/SSM can run. That synchronization bubble alone exceeds the entire CPU BF16 projection cost!
3. **Remaining CPU BF16 projections (`16.6%` of decode = `41.8 ms/tok`, `10.3%` of prefill = `10.1 ms/tok`):**  
   `16× (attn_q, attn_k, attn_v)` (`8.32%` decode, `10.33%` prefill) and `output.weight` (`8.31%` decode). Everything else on CPU combined (`attention`, `DeltaNet`, `conv1d`, `rmsnorm`, `elementwise`, `quantize`) is only **`~6.3%` of decode** and **`~8.9%` of prefill**.

## Recommended Next Optimization (Conservative Amdahl Bounds)

Do **NOT** chase the tiny `6.3%` CPU norms/SSM first in isolation; the biggest payoff comes from **two targeted steps**:

1. **Primary recommendation — Fast SIMD-group / vectorized Q8_0 Metal kernel (keep exact fused2 numerical contract or explicitly qualified experimental fast kernel):**
   - For decode (`B=1`): replace 1-thread-per-row scalar loads with **SIMD-group / vectorized Q8_0 GEMV** targeting `300–350 GB/s` (cutting `gpu_exec` from `133 ms` → `~70–82 ms`).
     - *Conservative whole-model decode estimate:* `251.2 ms` → **`~188–200 ms/tok` (`5.0–5.3 tok/s`, ~1.25–1.34× speedup)**.
   - For prefill (`B=16`): add a **threadgroup-cached / tiled Q8_0 GEMM** (amortizing weight reads across `B=16`).
     - *Conservative whole-model prefill estimate:* even a modest `4×` kernel speedup cuts `gpu_exec` from `71.5 ms` → `18 ms`, lifting `B=16` prefill from `10.2 tok/s` → **`~22–26 tok/s` (~2.2–2.5× speedup)**.
2. **Secondary recommendation — Offload BF16 `output.weight` + `attn_q/k/v` to Metal:**
   - Moving the 49 BF16 projections (`4.89 GB`) onto Metal removes `16.6%` (`41.8 ms/tok`) of decode and `10.3%` (`10.1 ms/tok`) of prefill.
   - *Conservative combined bound* (after a faster Q8_0 kernel): brings 27B decode within **`~6.0–7.0 tok/s`**, leaving the `240` blocking sync waits as the final barrier to matching `llama.cpp` (`~11 tok/s`) by fusing/chaining RMSNorm + residual + SwiGLU on GPU within each block.
