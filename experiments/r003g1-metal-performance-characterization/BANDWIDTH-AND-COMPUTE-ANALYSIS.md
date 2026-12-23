# R003.G.1 — GPU Memory Bandwidth and Compute Utilization Analysis

This document characterizes how effectively FORTHBrain uses the Apple M3 Max
GPU on representative operations, using measured practical device streaming
throughput and logical tensor traffic derived from production kernels. It
explicitly separates **logical tensor bytes** (bytes named by memory accesses)
from **hardware-measured DRAM traffic** (not available through non-privileged
tools on this host). No logical byte calculation is reported as a measured
hardware counter.

Structured evidence: `evidence/bandwidth-analysis.json`,
`evidence/isolated-kernels.json`, `evidence/whole-engine-profile.json`,
`evidence/graph4-root-cause.json`. Chart B shows the whole-engine category
shares; Chart C shows isolated strict/native operation contrasts.

## 1. Practical device streaming throughput (measured)

Tool: `tools/run_bandwidth_analysis.py` (diagnostic kernels in
`metal/r003g1-bandwidth-kernels.metal`; 1 GiB shared buffers, production bridge
synchronous dispatch timing via `GPUStart/GPUEnd`). Numbers below are measured
on this host under the recorded shared-host conditions (see
`HOST-AND-MEASUREMENT-METHODOLOGY.md`); they are workload-specific logical
throughput, not a hardware DRAM counter or a universal device peak.

| Workload (1 GiB shared buffers) | Median GPU ms | Logical bytes | Logical GB/s |
|---|---:|---:|---:|
| Read-only (1 pass) | 2.834 | 1,073,741,824 | 378.9 |
| Read-only (4 passes) | 11.603 | 4,294,967,296 | 370.2 |
| Copy (read+write) | 6.506 | 2,147,483,648 | 330.1 |
| Write-only | 3.312 | 1,073,741,824 | 324.2 |


The 512 MiB sustained-probe read-only workload in `HOST-AND-MEASUREMENT-METHODOLOGY.md`
also measured ~400 GB/s logical read throughput (median GPU time 1.341 ms).
The 1 GiB streaming numbers above are the practical reference used below for
effective-bandwidth comparisons.

## 2. Logical weight and state traffic per 27B decode token

The 27B GGUF inventory (`evidence/model-identity.json`,
`evidence/bandwidth-analysis.json`) identifies the exact trunk weights used by
the ordinary forward pass (excluding the trailing MTP/nextn block and excluding
the full `token_embd.weight` matrix, since embedding lookup reads only one row
per token):

- **Q8_0 trunk projection weights:** `26293043200 - 1350860800` = **24,942,182,400 B**
  (24.94 GB decimal) in the full GGUF; the exact trunk-used count is computed
  from `blk.0..63` tensors in `bandwidth-analysis.json` (see table below).
- **BF16 trunk projection weights:** 16 full blocks × Q/K/V BF16 weights +
  `output.weight` BF16 = **4,892,160,000 B** (4.89 GB decimal).
- **Active projection weight bytes per token** (Q8_0 + BF16, one read of every
  active projection matrix per token): `trunk_weight_bytes_total` in the
  evidence (about **29.52 GB** decimal; exact value from GGUF inventory).
- **Persistent recurrent state/conv logical traffic per token (48 linear layers):**
  DeltaNet state per layer is `48 × 128 × 128 × 4 = 3,145,728 B`; each token
  reads and writes the full state matrix in the production kernel (6.29 MB/layer),
  plus Conv1D history read/write/commit copy (5 × `3×10240×4` B/layer). Logical
  total is about **0.36 GB/token** at all contexts (constant with sequence length).
- **Full-attention KV traffic (16 full layers):** production scores and vsum
  kernels read K/V per query head (`nh=24` heads, `nkv=4` KV heads, `hd=256`),
  so each Q head reads its KV-head slice: **6× logical GQA read amplification**
  versus unique KV bytes. At populated context L, unique KV bytes are
  `16 × L × 1024 × 4 × 2`; logical scores+V reads are
  `16 × L × 24 × 256 × 4 × 2` (plus probability intermediates). Table below
  gives exact logical bytes at representative contexts.

| L | Unique KV bytes (16 layers) | Scores K logical bytes | Vsum V logical bytes | Attention intermediate logical bytes | Total logical attention traffic |
|---:|---:|---:|---:|---:|---:|
| 55 | 7,208,960 | 21,626,880 | 21,626,880 | 506,880 | 43,891,712 |
| 166 | 21,757,952 | 65,273,856 | 65,273,856 | 1,529,856 | 132,208,640 |
| 547 | 71,696,384 | 215,089,152 | 215,089,152 | 5,041,152 | 435,350,528 |
| 1352 | 177,209,344 | 531,628,032 | 531,628,032 | 12,460,032 | 1,075,847,168 |


**Interpretation:** these are logical bytes requested by kernels. The GPU cache
may serve repeated reads (especially the 6× shared KV-head reads across Q heads),
so physical DRAM traffic can be lower than logical traffic. Conversely,
zero-copy mmap weight reads are page-backed shared memory and the observed host
snapshot does not expose per-kernel physical DRAM counters. Logical traffic is
therefore an upper-bound accounting of accesses, not a hardware measurement.

## 3. Achieved effective bandwidth of production operations

Using isolated production-kernel timings on real 27B tensors/shapes:

| Projection family | Count/token | Logical weight bytes | Isolated GPU ms/token | Effective logical GB/s |
|---|---:|---:|---:|---:|
| Q8_0 decode GEMV (all 448 projections) | 448 | 24,624,660,480 | 116.69 | 211.0 |
| BF16 decode GEMV (Q/K/V + output) | 49 | 4,891,607,040 | 53.66 | 91.2 |
| Practical device streaming read (1 GiB) | — | — | — | 378.9 |


- Q8_0 decode projections (`B=1`, `q8_0_projection_fused2_s32_r1`) achieve
  effective logical weight bandwidth reported above; the weighted trunk figure
  is in `bandwidth-analysis.json` (`q8_decode_logical_gb_s`). This is below the
  practical device streaming reference by a measurable factor; the exact
  factor is shown in the table and is the basis for the conservative
  strict Q8 decode optimization projection in the roadmap (not an achieved
  end-to-end speedup).
- BF16 decode projections (`B=1`, certified `a6`) and Q8/BF16 batched prefill
  (`B=32`) are reported separately in the evidence. BF16 output `B=1` is
  memory-bandwidth dominated; BF16 Q/K/V and batched GEMM are compute/emulation
  dominated (see `NUMERICAL-FIDELITY-COST.md`).
- Recurrent DeltaNet update reads/writes ~6.3 MB per layer (48 layers) and
  runs on only 48×128 state rows per token; its achieved logical bandwidth is
  well below streaming bandwidth because of arithmetic/guard work and its
  SIMD-group mapping, not because of raw memory bandwidth alone.
- Attention score/value kernels achieve effective logical bandwidth shown in
  `evidence/graph4-root-cause.json`; their low thread counts and exact-arithmetic
  loops dominate rather than device streaming limit (see root-cause document).

## 4. Repeated weight reads during prefill and tiling

Production prefill processes prompts in chunks of at most 32 tokens. Each chunk
runs the active projection weight set again; for the 547-token workload there
are 18 chunks (17×32 + 3), so the **logical weight-read amplification is ~18×**
relative to a single pass over active weights (the final `output.weight`
projection is only performed at the final logits boundary; trunk projections
repeat per chunk). For 166 tokens there are 6 chunks (~6×). The exact chunk
lists are in `evidence/whole-engine-profile.json` (`prefill_chunks`).

The current Q8_0 batched GEMM kernel (`fused2_t8_r4_b4`, 4 rows × 4 tokens per
8-thread group, 16 accumulators) was qualified in earlier work as the
register-tiled exact path; R003.G.1's isolated measurements show its logical
bandwidth/FLOPs at real 27B shapes in `isolated-kernels.json`. Potential
improvements are (a) further register/block tiling and coalescing, (b) wider
qualified prefill batches (B>32) to halve/quarter chunk count and weight
re-reads, and (c) SIMD-group matrix instructions (`simdgroup_matrix`) only if
an exact-qualified contract can be demonstrated. Prior research `sgmm_f32_exp`
was explicitly unqualified for strict production; it is not used here as a
production claim.

## 5. Scratch-buffer residency, transfers, layout, and dispatch fusion

- **Weights:** all Metal weights use zero-copy mmap wrapping (`copied_b=0`,
  `mapped_b=31,458,000,896` for 27B; `nocopy_hits` >0 in every Metal run);
  no weight copy/upload per request.
- **Per-context state and KV:** 27B graph=4 allocates persistent recurrent state
  `156,893,184 B` (150,994,944 DeltaNet + 5,898,240 Conv1D history), KV
  `536,870,912 B` at context 4096, attention scratch `39,848,960 B`, plus
  `18,597,888 B` arena scratch; 0.8B allocates `20,201,472 B` recurrent state,
  `100,663,296 B` KV, `14,681,088 B` attention scratch, `6,521,856 B` arena
  (from baseline metadata/profile evidence). These are allocated once per
  context and reused; no per-token slot reallocation occurs while a command
  buffer is open.
- **CPU/GPU transfers during generation:** pure graph=4 generation reports
  `kv_uploads=0`, `kv_downloads=0`, recurrent state upload once at first use and
  zero downloads; timeline profile transfers are recorded in
  `WHOLE-ENGINE-PROFILE.md`. The final logits download per forward is the
  unavoidable host boundary (one blocking wait per forward on 27B graph=4).
- **Intermediate materialization:** attention stages materialize full score,
  binary64-exp, and probability buffers (`L*nh` per layer) in global memory
  between separate dispatches; this is an explicit tradeoff for exact stage
  semantics and creates opportunity for strict-safe fusion (same arithmetic
  order) or fast-contract fusion (see roadmap). SwiGLU and RMSNorm materialize
  intermediate activation slots in the per-context arena; all slots are
  pre-sized and reused.
- **Layout opportunities:** GQA head sharing (6× logical KV read amplification)
  and the 24-thread softmax max/norm / 96-thread vsum mappings are the clearest
  memory/layout/parallelism opportunities; exact per-dimension vsum already
  shows a large bit-exact speedup in the diagnostic contrast (see
  `NUMERICAL-FIDELITY-COST.md` and roadmap).

## 6. Bandwidth-based decode ceiling estimate (assumptions explicit)

A lower-bound-style weight-streaming estimate for one 27B decode token:
`time_weight_ms = active_weight_bytes / 1e9 / bandwidth_GBs * 1000`, using only
active projection weight bytes and ignoring recurrent state/KV/activation
traffic, arithmetic/guard overhead, dispatch gaps, and host boundaries. Values
for several bandwidth assumptions are in `bandwidth-analysis.json`
(`bandwidth_ceiling_estimates`):

| Assumed bandwidth | Basis | Weight-only time ms | Weight-only ceiling tok/s |
|---:|---|---:|---:|
| 378.9 GB/s | practical_stream_read_1GiB | 77.9 | 12.84 |
| 211.0 GB/s | measured_q8_decode_projection_effective | 139.9 | 7.15 |
| 300.0 GB/s | conservative_300GBs | 98.4 | 10.16 |


These are **not achievable engine benchmarks** and are not presented as
predictions of measured decode throughput; they illustrate the theoretical
memory-time scale relative to current decode. Adding state/KV/activation
logical traffic and compute-bound strict kernels moves any realistic ceiling
well below the weight-only figure. The measured current decode throughput is
reported in `BASELINE-COMPARISON.md` and `REPORT.md`.

## 7. Compute utilization and occupancy notes

Non-privileged host tools do not expose reliable per-kernel occupancy, GPU
clock, or hardware DRAM counters. What can be measured from dispatch geometry
and timings:

- Attention `softmax_max` and `softmax_norm` use one thread per `(b, head)` row:
  **24 threads** at B=1/27B, looping over L positions; strict `vsum` uses
  `groups=4 × nh=24 = 96 threads` (one thread handles 64 dimensions). These
  mappings severely under-fill the 40-core GPU; scores and exp use
  `L × 24` threads (13,128 at L=547), much better populated.
- Exact output-parallel vsum uses one thread per `(b,h,d)` (6,144 threads at
  B=1), preserving the strict per-dimension FMA order and yielding the measured
  isolated speedup in `NUMERICAL-FIDELITY-COST.md`.
- GPU driver `PerformanceStatistics` snapshots from `host_conditions.py`
  (e.g., Device Utilization % coarse field) are archived but are not a
  per-kernel profiler and are not used to infer per-operation occupancy or
  clock frequency.

## 8. Reproduction

```sh
python3 experiments/r003g1-metal-performance-characterization/tools/run_bandwidth_analysis.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/bandwidth-analysis.json
python3 experiments/r003g1-metal-performance-characterization/tools/run_isolated_kernel_bench.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/isolated-kernels.json --reps 7
```
