# R003.G.2B — Decode GEMV Candidate Dispositions

Evidence: `evidence/gemv-candidates-pass1.json`,
`gemv-candidates-pass2.json`, `gemv-candidates-pass3.json`,
`gemv-candidates-unroll.json`, `gemv-candidates-unroll2.json`,
`gemv-candidates-p2check.json`, `gemv-candidates-geom.json`,
`evidence/final-isolated-bench.json`, raw shader
`metal/r003g2b-q8-kernels.metal`, assembled shader `metal/kernels.metal`.

All candidates preserve exact `fused2` arithmetic order (Section 4 of
`NUMERICAL-CONTRACT.md`), keep 2-byte-aligned device loads and int32 sub-dots,
and pass bitwise output equality against the incumbent on every screened shape
(`diff=0` in all JSON rows). Screening used alternating A/B paired rounds of
repeated grouped commands (barrier between repetitions, ~12 ms target) on real
27B/0.8B GGUF weight slices with identical activations; the host was shared
with an owner-operated inference server, so absolute times moved between host
GPU states (slow-state baseline ~212 GB/s vs fast-state incumbent ~310 GB/s).
**Paired ratios within each session are the decision metric**, corroborated by
synchronous single-dispatch ratios.

## 1. Adopted candidate — `s32_r1_u16` (`q8_0_projection_fused2_s32_r1_u16`)

- **Mapping:** 32 threads/row, same 1 SIMD group/row, 4 lanes/block,
  `blk_idx = lane>>2`, `sub = lane&3` as incumbent `s32_r1`.
- **New hypothesis:** unroll the main loop to **16 blocks (544 contiguous
  bytes) per iteration**. Each lane computes two 8-block groups
  (`block+blk_idx` and `block+8+blk_idx`) before reductions; the eight
  accumulator lanes execute 8 sequential FMAs in exact ascending order
  blocks `0,2,4,6,8,10,12,14` (or odd `1,3,5,7,9,11,13,15`). Remainder loops
  process 8 blocks, 2 blocks, then the odd tail with identical epilogue.
- **Measured fast-state paired speedups** (`gemv-candidates-unroll*.json`,
  `final-isolated-bench.json`): 27B large shapes **+3.5–5.0%**
  (`attn_qkv` 1.038×, `attn_gate` 1.045×, `ssm_out` 1.046×,
  `attn_output` 1.049×, `ffn_up` 1.035×, `ffn_gate` 1.036×,
  `ffn_down` 1.047×); tiny M=48 **1.14×**; 0.8B **1.01–1.038×**.
  Weighted 27B B=1 logical bandwidth **309.6 → 322.1 GB/s (+4.0%)**,
  weighted 0.8B **229.5 → 234.3 GB/s (+2.1%)**.
- **Disposition: ACCEPTED**, promoted as production B=1 decode kernel for
  selector `q8opt` (incumbent `s32_r1` retained under selector `opt` and as
  fallback if the optimized pipeline is absent).

## 2. Rejected / superseded candidates

| Candidate | Hypothesis | Result / evidence | Disposition |
|---|---|---|---|
| `s16_r1` (16 threads/row, 4 blocks/iter, 2 rows/SIMD group) | Fewer loop shuffles (2 vs 6 per 8 blocks), 136 B contiguous/row | Pass-2 weighted 1.013–1.028× (noise; 4-shape small M regressed 0.6×; 0.8B/2-row layout sensitive); pass-3 `s16_r1_tx128` 1.013× vs `u16` 1.042×; per-shape 0.87–1.09× under contention | **REJECTED** — less consistent than u16; lower coalescing margin and 2-row interleave did not beat 32-thread/row |
| `s32_r1_p2` (`packed_short2` quant loads) | Halve 16-bit load instructions (2 packed 32-bit per 8-byte chunk) | Pass-3 weighted 1.002× (neutral); single-dispatch and group both ~1.00× | **REJECTED** — no measurable gain; alignment/ABI complexity not justified |
| `s32_r1_u16_p2` | Combine unroll + packed loads | Pass-3 1.057× vs u16 1.046× under noisy pass3; clean pass `gemv-candidates-p2check.json`: 1.043× vs u16 1.042× (group), 1.042× vs 1.039× (sync) | **REJECTED** — p2 contribution within noise; u16 simpler and already qualified |
| `s32_r1_v2` (`uint2` packed scale+dot shuffle) | One vector shuffle per delta instead of two scalars | Pass-3 weighted 1.006×; per-shape neutral | **REJECTED** — no gain (compiler lowers to equivalent shuffles) |
| `s32_r1_u24` (24 blocks/iter, 3×8 groups) | Further loop amortization | `gemv-candidates-unroll2.json`: weighted 1.016× vs u16 1.040×; large shapes 1.006–1.029× | **REJECTED** — register pressure erodes ILP gain |
| `s32_r1_u32` (32 blocks/iter, 4×8 groups) | Further unroll | `gemv-candidates-unroll.json`: weighted 1.019× vs u16 1.042×; large shapes 1.010–1.032×; tiny M=48 1.30× (best tiny only) | **REJECTED** for dominant shapes — worse than u16; tiny-only gain (~0.08% whole token) not worth extra selector |
| `s32_r1_u16_m16` (no remainder loops; K blocks %16==0) | Remove tail branches for real model K | `gemv-candidates-unroll2.json`: weighted 1.044× vs u16 1.040× (~0.4% relative), same large shapes within 0.5% | **REJECTED** — marginal measured gain, additional kernel/pipeline and fallback domain; u16 covers all K multiples of 32 |
| Threadgroup geometry sweep `tx=32/64/128/256` for u16 | Occupancy/launch geometry | `gemv-candidates-geom.json`: weighted group 1.041× (tx32), 1.041× (tx64), 1.041× (tx128), 1.034× (tx256); tx64 marginally best on M=48 only (~0.6 µs/call; ~0.08% whole token) | **REJECTED** — retain `tx=128`, same geometry as incumbent |
| `simdgroup_matrix`/free-order reductions | Hardware MMA/free SIMD reduction | Previously rejected as unqualified in R003.F.1/F.2 (greedy match but logit drift/fail strict gate); not retried | **REJECTED (out of strict contract)** |

## 3. Limiting factor conclusion

Large 27B GEMV runs at **322 GB/s logical weighted** (large shapes 312–328
GB/s) against a 368.3 GB/s same-host streaming reference. The kernel is
primarily **memory-bandwidth/instruction-issue bound**; strict floating-point
FMA order is preserved and not the bottleneck (FMA count is only 4 per active
lane per 8 blocks; shuffles/loads and loop address arithmetic dominate the
gap). Integer arithmetic does not limit (int32 sub-dots use far below peak ALU).
The 16-block unroll improves load/compute ILP and removes loop overhead; bigger
unrolls (24/32) or more rows increase register pressure and reduce occupancy.
Tiny M=48 shapes are **latency/occupancy bound** (12 threadgroups), not
bandwidth bound, and contribute only 0.8% of Q8 decode time.

## 4. Raw evidence pointers

- `evidence/gemv-candidates-pass2.log` (s16/u16/u32 first screen),
- `evidence/gemv-candidates-pass3.log` (p2/u16_p2/v2),
- `evidence/gemv-candidates-unroll.log` (u16/u32/s16),
- `evidence/gemv-candidates-unroll2.log` (u24/m16),
- `evidence/gemv-candidates-p2check.log` (u16 vs u16_p2),
- `evidence/gemv-candidates-geom.log` (tx sweep),
- `evidence/final-isolated-bench.log` / `.json` (final paired production
  incumbent vs optimized on 27B/0.8B B=1).

Failed/neutral candidates remain in `metal/r003g2b-q8-kernels.metal` (research
shader text, consistent with prior production shader archive carrying
unqualified contrast kernels); no production pipelines are created for them.
