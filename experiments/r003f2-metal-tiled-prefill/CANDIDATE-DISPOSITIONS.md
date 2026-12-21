# R003.F.2 — Candidate Dispositions

Evidence: [`evidence/kernel-bench-summary.json`](evidence/kernel-bench-summary.json), [`evidence/kernel-bench-raw.json`](evidence/kernel-bench-raw.json), [`evidence/projection-qualification.json`](evidence/projection-qualification.json), [`evidence/sgmm-unqualified-eval.json`](evidence/sgmm-unqualified-eval.json).

All 14 pipelines compiled cleanly on Apple M3 Max (`exec_w = 32`, fast math OFF). Weighted `27B` full-trunk totals aggregate the 6 real Q8_0 tensor shapes sliced zero-copy from `Qwen3.8-27B-UD-Q8_K_XL.gguf` using actual trunk invocation counts (`128× ffn_gate/up`, `64× ffn_down`, `48× attn_qkv`, `48× attn_gate`, `64× ssm_out/attn_output`, `96× ssm_alpha/beta`; `24.625 GB` total).

*Bandwidth note:* `GB/s (1p)` denotes **logical single-pass weight throughput** `(weight_bytes / 1e9) / gpu_s` (NOT measured physical DRAM bandwidth). CPU R002 rows in this Round-2 microbenchmark ran concurrently with background `OrbStack Helper` CPU load (disclosed in [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md)).

## Round-1 & Round-2 Candidate Table (Weighted 27B Trunk, Best `tx ∈ {64,128,256}`)

| Candidate | Tile `(MR × BT)` | `B=2` ms/t | `B=4` ms/t | `B=8` ms/t | `B=16` ms/t | `B=16` GFLOP/s | `B=16` vs `r4` | Byte-eq (`1253` rows) | Disposition |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `b1` (incumbent) | `1 × 1` scalar | 91.22 | 78.88 | 73.91 | 71.38 | 649.4 | 0.91× | ref | **Retained incumbent** (`b1`) |
| `f2_t8_r4` (`opt_f1`) | `4 × 1` | 80.61 | 71.57 | 67.19 | 64.96 | 713.6 | 1.00× | 100% | **Retained repro selector** (`opt_f1`) |
| **`f2_t8_r2_b8`** | **`2 × 8` reg** | **65.52** | 46.75 | 23.00 | 20.59 | 2,250.6 | 3.15× | **100%** | **ACCEPTED as `opt` for `B = 2..3` (`tx=64`)** |
| **`f2_t8_r4_b4`** | **`4 × 4` reg** | 76.86 | **32.47** | **22.47** | **19.95** | **2,323.2** | **3.26×** | **100%** | **ACCEPTED as `opt` for `B >= 4` (`tx=64`)** |
| `f2_t8_r4_b8` | `4 × 8` reg | 81.97 | 55.49 | 25.19 | 19.65 | 2,359.4 | 3.31× | 100% | Superseded (only `+1.5%` at `B=16`, `-41%` at `B=4`, `-11%` at `B=8`) |
| `f2_t8_r1_b16` | `1 × 16` reg | 83.39 | 74.77 | 72.36 | 39.70 | 1,167.7 | 1.64× | 100% | Rejected (1D X-load bound, `0.94` FMA/load) |
| `f2_t8_tg_r1_b16` | `1 × 16` TG X | 82.18 | 73.73 | 70.72 | 39.97 | 1,159.7 | 1.62× | 100% | Rejected (TG barrier overhead, 1D bound) |
| `f2_t8_r1_b8` | `1 × 8` reg | 80.56 | 72.52 | 42.36 | 40.84 | 1,135.0 | 1.59× | 100% | Rejected (1D X-load bound) |
| `f2_t8_tg_2d` | `16 × 16` TG W+X | 153.75 | 140.18 | 84.89 | 42.49 | 1,090.8 | 1.53× | 100% | Rejected (shared-mem + barrier overhead) |
| `f2_t8_tg_2d_b32` | `16 × 32` TG W+X | 161.29 | 145.65 | 139.14 | 79.78 | 581.0 | 0.81× | 100% | Rejected (slow across `B=2..64`) |
| `f2_t8_r8_b4` | `8 × 4` reg | 173.67 | 80.21 | 48.51 | 34.59 | 1,340.1 | 1.88× | 100% | Rejected (register pressure / spills) |
| `f2_t8_r4_b16` | `4 × 16` reg | 97.11 | 68.78 | 59.72 | 39.66 | 1,168.8 | 1.64× | 100% | Rejected (64 accs spill registers) |
| `cpu_r002_nw10` | CPU NEON+SDOT | 89.87 | 45.04 | 31.39 | 31.79 | 1,458.3 | 2.04× | ref | Competitor (contended by OrbStack) |
| `sgmm_f32_exp` | `32 × 16` MMA | 65.68 | 30.94 | 15.81 | 8.19 | 5,658.9 | 7.93× | **FAIL** | **REJECTED — UNQUALIFIED** (`sgmm_exp` research contrast only) |

## Fixed-`tx` Selection Check

| Kernel | `B` | `tx = 64` (ms/tok) | `tx = 128` (ms/tok) | Choice |
|---|---|---:|---:|---|
| `f2_t8_r2_b8` | 2 | **65.76** | 66.45 | `tx = 64` |
| `f2_t8_r4_b4` | 4 | **32.48** | 34.30 | `tx = 64` |
| `f2_t8_r4_b4` | 8 | **22.54** | 22.67 | `tx = 64` |
| `f2_t8_r4_b4` | 16 | **19.98** | 19.97 | `tx = 64` |

## Partial Batch Highlights (27B `ffn_gate` / `ffn_down` / `ssm_out`, `µs/tok`)

- **`B = 3`:** `f2_t8_r2_b8` wins all 3 exact-`fused2` (`181.2 / 188.8 / 67.9` vs `f2_t8_r4_b4` `187.0 / 262.6 / 84.4`).
- **`B = 7`:** `f2_t8_r4_b4` wins all 3 exact-`fused2` (`99.3 / 120.2 / 40.7` vs `f2_t8_r2_b8` `142.7 / 164.5 / 57.5`).
- **`B = 13`:** `f2_t8_r4_b4` wins all 3 exact-`fused2` (`76.9 / 88.6 / 31.1` vs `f2_t8_r4_b8` `90.6 / 105.1 / 36.2`).

## Key Engineering Lesson

**Register arithmetic intensity (`MR × BT / (MR + BT)`) without spilling dominates exact-`fused2` prefill.** Going from `0.94` (`r1_b16`) to `2.00` (`r4_b4`, 16 accumulators) doubled useful compute throughput (`1,168 → 2,323 GFLOP/s`), whereas pushing past 16–32 accumulators (`r4_b16`, `r8_b4`) spilled registers and cut throughput back in half.
