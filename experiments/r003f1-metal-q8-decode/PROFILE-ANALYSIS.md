# R003.F.1 — Before/After 27B Profile Analysis

Source data: [`evidence/profile-27b-comparison.json`](evidence/profile-27b-comparison.json), `evidence/profile-27b-{b1,opt}.log` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, `nocopy`, `grouped`, `workers=10`).

## 1. Single-Token Decode (`16` committed steps, `24.625 GB` Q8_0 weights/token)

| Metric | Incumbent `b1` | Optimized `opt` | Change |
|---|---:|---:|---:|
| **`gpu_exec` (hardware counter)** | **`139.89 ms/tok`** | **`79.95 ms/tok`** | **`-59.94 ms/tok` (`1.75×` faster, `-42.8%`)** |
| **Effective Q8_0 BW** | **`176.03 GB/s`** | **`308.01 GB/s`** | **`+131.98 GB/s` (`+75.0%`)** |
| `gpu_wait` (blocking wait) | `190.23 ms/tok` | `132.43 ms/tok` | `-57.80 ms/tok` |
| `sync_bubble` (`wait - exec`) | `50.35 ms/tok` | `52.48 ms/tok` | unchanged (`240` waits/tok) |
| `gpu_sub` (encode + commit) | `1.85 ms/tok` | `3.28 ms/tok` | negligible (`1.5%` of wall) |
| Command buffers / dispatches | `240` / `448` | `240` / `448` | unchanged |
| Observed wall (profile run)* | `251.51 ms/tok` (`3.98 tok/s`) | `221.59 ms/tok` (`4.51 tok/s`) | `-29.92 ms/tok` *(uncontended `Rep 0 w3_short`: `5.05 tok/s`)* |

*\*Note on CPU sub-timings in the `opt` profile run:* light background host load (~2 cores) briefly slowed CPU-side `bf16_qkv` (`20.66 → 31.06 ms/tok`), `delta` (`2.82 → 7.62 ms/tok`), and `silu` (`4.61 → 10.04 ms/tok`) relative to `b1`. GPU hardware counters (`gpu_exec_ms_per_tok`) were unaffected. Subtracting the measured `-59.94 ms/tok` GPU savings from the uncontended `b1` decode wall (`251.51 ms/tok`) yields **`191.57 ms/tok` (`5.22 tok/s`)**, consistent with uncontended `Rep 0 w3_short` (**`5.05 tok/s`**).

## 2. Batched Prefill `B=16` (`176` tokens = 11 exact chunks)

| Metric | Incumbent `b1` | Optimized `opt` | Change |
|---|---:|---:|---:|
| **`gpu_exec` (hardware counter)** | `71.45 ms/tok` | **`65.14 ms/tok`** | **`-6.31 ms/tok` (`1.10×` faster)** |
| Effective Q8_0 weight BW | `21.54 GB/s` | `23.63 GB/s` | `+2.09 GB/s` (still re-reads weights per token without tiled GEMM) |
| `gpu_wait` (blocking wait) | `76.82 ms/tok` | `70.60 ms/tok` | `-6.22 ms/tok` |
| Observed wall (profile run) | `100.96 ms/tok` (`9.90 tok/s`) | `100.73 ms/tok` (`9.93 tok/s`) | CPU load offset the `-6.3 ms/tok` GPU win |

## 3. Remaining Bottlenecks After R003.F.1 (`opt` Decode)

Q8_0 Metal kernel execution is **no longer** the majority bottleneck (down from `55.6%` to **`~36–41%`** of uncontended decode):

1. **Prefill Q8_0 `B=16` weight re-reads (`65.14 ms/tok`, `23.63 GB/s`):** Still runs non-tiled `f2_t8_r4` (`16` separate weight reads per chunk) vs `llama.cpp`'s `~5.4 ms/tok`. Tiled Q8_0 GEMM is the single largest prefill lever.
2. **240 blocking CPU↔GPU waits/token (`52.48 ms/tok`, `~26%` of uncontended decode):** Now nearly as large as the entire remaining Q8_0 GPU execution time!
3. **49 CPU BF16 projections (`attn_q/k/v` + `output.weight`, `~41.4 ms/tok` uncontended, `~21%` of uncontended decode):** Offloading these `4.89 GB` onto Metal removes both CPU work and host round-trips around `output.weight`.

## 4. Recommended Next Experiment

**R003.F.2 — Tiled Metal Q8_0 Prefill GEMM + BF16 Projection Offload (or GPU Block-Fusion / Sync Reduction):**
- Tiled/SIMD-matrix Q8_0 GEMM targets lifting 27B prefill from **`~10–11 tok/s` → `~25–40+ tok/s`**.
- Offloading the 49 BF16 projections (`4.89 GB`) onto Metal removes `~41 ms/tok` of decode (`~5.0–5.2 → ~6.5–6.8 tok/s` conservative Amdahl bound), after which reducing the `240` blocking waits/token (`~52 ms/tok`) is required to approach `llama.cpp` Metal (`~11 tok/s`).
