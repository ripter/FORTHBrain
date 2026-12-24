# R003.G.2B — Baseline Q8_0 Kernel Profile

All raw timings: `evidence/baseline-q8.json` and `baseline-q8.log` (reproduced
production baseline, real GGUF tensor slices, realistic Q8_0 activations),
`evidence/final-isolated-bench.json` (paired fast-state incumbent/optimized
comparison), `evidence/gemv-candidates-*.json`, `evidence/gemm-*.json`.
Timing classes are kept separate:

- **sync GPU ms**: single synchronous `fbm_dispatch_offsets` median
  (`GPUStart/GPUEnd`), same boundary used in R003.G.1 isolated evidence;
- **group GPU ms**: repeated grouped command buffer GPU time / dispatch with
  memory barriers between repetitions;
- **client command ms**: synchronous single dispatch wall/encode+commit+wait
  client-visible time, including submission overhead.

Logical effective bandwidth is `weight_bytes / GPU_time`; it is not measured
hardware DRAM traffic. Input/output and decision-level command time are
separate.

## 1. Reproduced baseline host conditions (Milestone 1)

Run date 2026-12-23; host Apple M3 Max 40-core GPU, 128 GB unified memory,
macOS 27.3, clang 21, gforth 1.0.2. An owner-operated `llama-server`
(Qwen4-35B-A3B-UD-Q8_K_XL, ~53 GB RSS, ports 8080) was running throughout;
`ioreg` reported 95–99% device/renderer utilization, memory pressure free 54–58%,
swap ~5.6 GiB used, loadavg 2.3→4.3. The GPU control probe (production
`q8_0_projection_fused2_s32_r1` on `blk.0.attn_qkv.weight`, M=10240 K=5120,
B=1) measured **250.2 µs before / 300.8 µs after** the baseline scan (the
R003.G.1 isolated fast-state control was 177.8 µs; the earlier R003.G.1
`bandwidth-analysis.json` family time was 263.8 µs). Shared-host state
therefore varied; paired candidate comparisons use alternating A/B rounds and
report min/median/max.

Contextual streaming reference on the same host session: diagnostic 1 GiB
one-pass read-only shader **368.3 GB/s** (2.915 ms median; logical bytes, not a
hardware counter and not a projection ceiling). R003.G.1 archived fast-state
reference: 378.9 GB/s.

## 2. Reproduced incumbent 27B B=1 decode baseline

`q8_0_projection_fused2_s32_r1`, grid `(M*32,1,1)`, threads `(128,1,1)`,
warmup 2, 7 sync reps, repeated grouped timing targeted to ~20 ms:

| Shape family | M×K | Weight bytes | Sync GPU µs | Group GPU µs | Client command µs | Logical GB/s sync | Logical GB/s group |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear_attn_qkv` | 10240×5120 | 55,705,600 | 286.7 | 259.5 | 476.7 | 194.3 | 214.7 |
| `linear_attn_gate` | 6144×5120 | 33,423,360 | 185.1 | 166.0 | 356.4 | 180.5 | 201.4 |
| `linear_ssm_beta` | 48×5120 | 261,120 | 32.4 | 14.9 | 304.3 | 8.1 | 17.5 |
| `linear_ssm_alpha` | 48×5120 | 261,120 | 19.9 | 15.1 | 213.7 | 13.1 | 17.3 |
| `linear_ssm_out` | 5120×6144 | 33,423,360 | 173.4 | 167.7 | 342.4 | 192.8 | 199.3 |
| `linear_ffn_up` | 17408×5120 | 94,699,520 | 411.9 | 429.3 | 680.7 | 229.9 | 220.6 |
| `linear_ffn_gate` | 17408×5120 | 94,699,520 | 392.0 | 436.5 | 635.7 | 241.6 | 216.9 |
| `linear_ffn_down` | 5120×17408 | 94,699,520 | 441.9 | 447.7 | 623.4 | 214.3 | 211.5 |
| `full_attn_output` | 5120×6144 | 33,423,360 | 178.9 | 164.3 | 328.9 | 186.9 | 203.4 |
| **Weighted 448 calls/token** | | **24,624,660,480** | **116.07 ms** | | | **212.1** | |

This reproduces the previously reported **~211 GB/s** effective logical decode
bandwidth (R003.G.1 `bandwidth-analysis.json` 211.03 GB/s). It was obtained
during the shared-host slow/contended GPU state (control probe 250–301 µs).
Note R003.G.1's own `isolated-kernels.json` fast-state rows sum to ~79.5 ms/token
(~310 GB/s); the earlier 211 GB/s figure was therefore a **slow-state
measurement, not an intrinsic kernel ceiling**. The paired fast-state
measurement in this assignment confirmed incumbent **309.6 GB/s** (79.55
ms/token) under the same conditions where optimized reaches 322.1 GB/s; see
`PERFORMANCE-ANALYSIS.md`.

0.8B B=1 baseline rows (same geometry, real tensors) were affected by
shared-host spikes (minutes–hundreds of µs ranges in raw JSON; e.g.
`full_k` 7.4 µs vs `full_v` 37.6 µs for identical 512×1024 shapes). The
final-isolated paired benchmark is the authoritative 0.8B comparison: incumbent
weighted 229.5 GB/s → optimized 234.3 GB/s (+2.1% across 0.8B families), with
individual shape rates 108–267 GB/s.

## 3. Reproduced incumbent 27B B=32 prefill baseline

`q8_0_projection_fused2_t8_r4_b4`, grid `(ceil(M/32)*64, 8, 1)`,
threads `(64,1,1)` (slow-state session; group/sync numbers in raw JSON):

| Shape | Sync GPU µs | Group GPU µs | Logical GB/s sync | Logical GFLOP/s |
|---|---:|---:|---:|---:|
| `attn_qkv` 10240×5120 | 2070.3 | 1816.9 | 26.9 | 1620.7 |
| `attn_gate` 6144×5120 | 1100.4 | 1057.2 | 30.4 | 1829.6 |
| `ssm_beta` 48×5120 | 223.8 | 220.1 | 1.2 | 70.3 |
| `ssm_alpha` 48×5120 | 172.0 | 214.9 | 1.5 | 91.4 |
| `ssm_out` 5120×6144 | 1142.8 | 1095.0 | 29.2 | 1761.8 |
| `ffn_up` 17408×5120 | 3208.8 | 2848.9 | 29.5 | 1777.7 |
| `ffn_gate` 17408×5120 | 2854.5 | 2798.6 | 33.2 | 1998.3 |
| `ffn_down` 5120×17408 | 2943.2 | 2831.5 | 32.2 | 1938.1 |

Fast-state paired measurements (`evidence/final-isolated-bench.json`) show
incumbent B=32 times of 1306.7 µs (`attn_qkv`), 2188.5 µs (`ffn_up`),
2294.9 µs (`ffn_down`), 816.3 µs (`ssm_out`), 109.6 µs (`ssm_alpha`), with
`r4_b8` optimized times 1231.5 / 2052.2 / 2194.3 / 783.8 / 109.8 µs
(+6.3% / +6.6% / +4.7% / +4.0% / ~0%). Batch sweep summary for B=2,4,7,8,16,19
on 27B large shapes confirms no benefit from `r4_b8` below B=32, and 0.8B
B=32 `r4_b8` regresses 0.72–0.92×.

## 4. What limited the incumbent kernel

1. **Dominant large 27B GEMV is bandwidth/instruction-limited near 0.84× of
   streaming reference.** `s32_r1` already coalesces 272 B/row and reaches
   310–319 GB/s logical in fast host state. Its main loop processes one
   8-block group per iteration with 4 serial FMAs per active lane plus 6
   shuffles; 2× unrolling (16 blocks, 544 B) reduces loop/address overhead and
   increases independent load latency hiding without changing loads or
   arithmetic. Measured gain 3.5–5.0% on large shapes, 12–14% on tiny M=48.
2. **Batched prefill is compute/instruction-bound, not bandwidth-bound**
   (~1.6–2.0 TFLOP/s logical at B=32; logical weight single-pass only
   27–33 GB/s because weights are reused across tokens). The 4×8 register tile
   (`r4_b8`) raises arithmetic intensity to 32/12=2.67 from 16/8=2.0 for 4×4,
   cutting weight loads per output and improving 27B B=32 large-M by 4–6%,
   while the larger register footprint and lower threadgroup count regress
   smaller M/K shapes (M=48 ~0.6×, 0.8B 0.72–0.92×).
3. **No single tuning geometry wins all shapes.** Threadgroup size 32/64/128/256
   was tested on u16 decode and GEMM (Table in candidate evidence); 128 for
   decode and 64 for tile kernels are within noise or best. `r4_b8` must be
   gated by B=32, M≥1024, K≥4096.
4. **Tiny shapes are occupancy/latency limited** (M=48, 12–16 threadgroups);
   they are only 0.8% of decode Q8 time and are not worth a special selector.

## 5. Evidence files

- `evidence/baseline-q8.json` / `.log` — reproduced baseline, batch sweep,
  host snapshots, control probe, streaming reference.
- `evidence/model-inventory.json` / `.log` — shape inventory.
- `evidence/gemv-candidates-pass1..3.json`, `gemv-candidates-unroll*.json`,
  `gemv-candidates-p2check.json`, `gemv-candidates-geom.json` — candidate
  screening including failed/neutral ideas.
- `evidence/gemm-candidates-pass1.json`, `gemm-confirm-sweep.json`,
  `gemm-confirm-b32*.json`, `gemm-08b-b32.json`, `gemm-geometry.json`.
- `evidence/final-isolated-bench.json` / `.log` — final paired comparison.
