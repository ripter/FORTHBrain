# R003.F.2 — 27B Before/After Profile Analysis

Evidence: [`evidence/profile-27b-comparison.json`](evidence/profile-27b-comparison.json), `evidence/profile-27b-{opt_f1_b16,opt_b16,opt_b32}.log` (`Qwen3.8-27B-UD-Q8_K_XL.gguf`, `nocopy`, `grouped`, `workers=10`, `24.625 GB` Q8_0 weights).

*Host note:* Profiling ran concurrently with active background `OrbStack Helper` CPU contention, which slowed CPU-side sub-operations (`bf16_mm`, `delta`, `conv`, `silu`) relative to quiet R003.E baselines. GPU hardware counters (`gpu_exec_ms_per_tok`) are isolated from CPU scheduling.

## 1. Batched Prefill `176` Tokens (`opt_f1 B=16` vs `opt B=16` vs `opt B=32`)

| Metric | R003.F.1 `opt_f1` (`B=16`) | R003.F.2 `opt` (`B=16`) | R003.F.2 `opt` (`B=32`) | Change (`opt_f1 → opt B=32`) |
|---|---:|---:|---:|---:|
| **`gpu_exec` (hardware counter)** | **`65.30 ms/tok`** | **`21.21 ms/tok`** | **`19.45 ms/tok`** | **`-45.85 ms/tok` (`3.36×` faster, `-70.2%`)** |
| `gpu_wait` (blocking wait) | `71.04 ms/tok` | `30.24 ms/tok` | **`24.55 ms/tok`** | **`-46.49 ms/tok` (`2.89×` faster)** |
| `sync_bubble` (`wait - exec`) | `5.74 ms/tok` | `9.03 ms/tok` | **`5.11 ms/tok`** | `-0.63 ms/tok` |
| `gpu_sub` (encode + commit) | `0.40 ms/tok` | `0.36 ms/tok` | `0.20 ms/tok` | `-0.20 ms/tok` |
| GPU command buffers / waits | `2,640` (`11` chunks) | `2,640` (`11` chunks) | **`1,440`** (`6` chunks) | **`-45.5%`** |
| Observed wall (contended)* | `110.53 ms/tok` (`9.05 tok/s`) | `68.84 ms/tok` (`14.53 tok/s`) | **`62.17 ms/tok` (`16.08 tok/s`)** | **`+77.7%` even contended** |
| CPU BF16 `attn_q/k/v` GEMM* | `14.93 ms/tok` | `14.69 ms/tok` | `13.17 ms/tok` | contended (`10.11` uncontended in R003.E) |
| CPU `delta` / `conv` / `silu`* | `6.96 / 3.94 / 4.73` | `6.62 / 3.59 / 4.49` | `7.21 / 4.09 / 4.77` | contended (`2.10 / 0.79 / 1.57` in R003.E) |

*\*Note on logical single-pass weight bandwidth:* Dividing `chunks × 24.625 GB` by `gpu_exec_s` yields `23.57 GB/s` (`opt_f1 B=16`, 11 chunks), `72.56 GB/s` (`opt B=16`, 11 chunks), and `43.17 GB/s` (`opt B=32`, 6 chunks). Fewer chunks at `B=32` lowers the *single-pass chunk-normalized* ratio even though actual `gpu_exec` is faster (`19.45` vs `21.21 ms/tok`).

*\*Uncontended prefill projection:* Combining `opt_b32`'s measured hardware `gpu_exec` (`19.45 ms/tok`) + `sync_bubble` (`5.11 ms/tok`) with R003.E's uncontended CPU sub-ops (`18.83 ms/tok`, partially overlapped with GPU wait) yields **`~38–42 ms/tok` (`~24–26 tok/s`)** — right on the R003.E target range (`22–26 tok/s`).

## 2. Single-Token Decode (`16` Committed Steps, `B = 1` — Zero Regression Confirmed)

| Metric | R003.F.1 `opt_f1` (`B=16` cfg) | R003.F.2 `opt` (`B=16` cfg) | R003.F.2 `opt` (`B=32` cfg) |
|---|---:|---:|---:|
| **`gpu_exec` (hardware counter)** | `82.44 ms/tok` | **`80.87 ms/tok`** | **`80.41 ms/tok`** |
| Effective Q8_0 decode BW | `298.68 GB/s` | **`304.49 GB/s`** | **`306.26 GB/s`** |
| `gpu_wait` (blocking wait) | `136.80 ms/tok` | `132.21 ms/tok` | `132.63 ms/tok` |
| `sync_bubble` (`wait - exec`) | `54.36 ms/tok` | `51.33 ms/tok` | `52.23 ms/tok` |
| Command buffers / dispatches | `3,840` (`240/tok`) | `3,840` (`240/tok`) | `3,840` (`240/tok`) |
| Observed wall (contended) | `232.63 ms/tok` (`4.30 tok/s`) | `216.87 ms/tok` (`4.61 tok/s`) | `223.29 ms/tok` (`4.48 tok/s`) |

## 3. Remaining Bottlenecks After R003.F.2

Q8_0 Metal prefill is no longer the overwhelming wall-time bottleneck (down from `73%` to **`~31%` contended / `~46%` uncontended**):

1. **240 blocking CPU↔GPU waits per token (`~52 ms/tok` decode = `~26%` uncontended):** Now nearly rivals the entire Q8_0 decode compute (`80 ms/tok`).
2. **49 CPU BF16 projections (`4.89 GB`: `16× attn_q/k/v` + `output.weight`):** `~10.1 ms/tok` uncontended prefill (`~13–15 ms/tok` contended) and `~41.4 ms/tok` uncontended decode (`~54 ms/tok` contended).
3. **Exact-`fused2` prefill arithmetic ceiling (`19.45 ms/tok`, `2,323 GFLOP/s`):** Closing the remaining gap toward `llama.cpp` Metal's `~5.4 ms/tok` prefill requires either a newly qualified tensor/MMA numerical tier (`sgmm_f32_exp` already hits **`8.19 ms/tok`, `5,659 GFLOP/s`** at `B=16`) or GPU-resident block execution removing CPU round-trips.

## 4. Recommended Next Experiment

**R003.F.3 — Metal BF16 Projection Offload + GPU Block Sync Reduction:**
- Offloading the 49 BF16 projections (`attn_q/k/v` + `output.weight`, `4.89 GB`) onto Metal removes `~41 ms/tok` of decode (`~5.0 → ~6.5–6.8 tok/s` uncontended Amdahl bound) and `~10 ms/tok` of prefill (`~24–26 → ~31–35 tok/s` uncontended bound).
- Afterward, moving RMSNorm/residual/SwiGLU onto GPU removes most of the `240` blocking waits/token (`~52 ms/tok` decode).
