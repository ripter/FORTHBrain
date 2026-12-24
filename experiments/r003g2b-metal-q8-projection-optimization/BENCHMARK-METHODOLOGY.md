# R003.G.2B — Benchmark Methodology

## 1. Host and shared-resource conditions

Host: Apple M3 Max (40-core GPU), 128 GB unified memory, macOS 27.3
(Darwin 27.3.0), Apple clang 21, Gforth 1.0.2. The host was shared throughout
the assignment with an owner-operated `llama-server`
(`Qwen4-35B-A3B-UD-Q8_K_XL.gguf`, ~53 GB RSS, port 8080) and normal desktop
services. The owner process was never terminated or altered. Raw host snapshots
before/after every measurement are stored in the evidence JSONs:
memory pressure free ~17–58%, swap used up to ~5.6 GiB, `ioreg` coarse device
utilization 95–99%. Different sessions experienced different GPU scheduling/
contention states: reproduced baseline weighted Q8 decode measured 212.1 GB/s
(slow state; control probe 250–301 µs), while paired fast-state sessions
measured incumbent 309.6 GB/s and optimized 322.1 GB/s (control probe ~178–218 µs).
This is recorded rather than hidden; no claim treats a slow-state number as a
hardware ceiling.

Timing methodology mitigations:
- **Isolated comparisons:** alternating A/B paired rounds of repeated grouped
  command buffers with barriers between dispatches (~12 ms command target,
  median of 5 commands per measurement), plus synchronous single-dispatch
  medians and client `command_ms`. Paired ratios are the primary decision
  metric; min/median/max are preserved.
- **Whole-engine:** rotated sequential repetitions per workload/config; 3 reps
  for 27B 55/166/547-token primary comparisons and 1 rep for 1352-token
  context characterization; 2 rotated reps for bounded 0.8B. Each run records
  host snapshots, process wall/user/sys time, peak RSS, exact token IDs,
  error/close counters. Contaminated/spread runs are preserved in raw JSON and
  called out in `PERFORMANCE-ANALYSIS.md`; no outlier is deleted.
- **No concurrent large models:** all inference runs were sequential.
  Assignment-owned processes are recorded under `build/tmp/r003g2b/pids/`
  via `tools/bench-pids.py`; zero live owned records remain at completion.
- **Focused paired whole-engine supplement:** `run_paired_whole_engine.py`
  loads the 27B model once per workload and runs 5 repetitions of adjacent A/B
  pairs with reversed ordering on alternating reps (12 new tokens = 11
  committed decode steps; token equality and counters checked). This reduces
  inter-run host-state drift relative to the primary 48-token process-per-run
  rotated benchmark; results are kept in `evidence/paired-whole-engine/` and
  reported as a supplement, not as a replacement for the primary table.

## 2. Timing classes (never mixed)

1. **Isolated logical effective bandwidth:** `weight_bytes / grouped GPU ms`
   (or sync GPU ms) for real GGUF weight slices and identical activation
   buffers. Logical bytes, NOT hardware DRAM counters; caches may serve reads
   (especially repeated same-tensor runs); not a complete-model throughput.
2. **Isolated client command time:** single-dispatch `command_ms` including
   encode/commit/wait; reported separately (dominant for tiny shapes).
3. **Whole-engine engine-internal phase times:** `prefill_us`, `decode_us`,
   `ttft_us`, `total_us`, committed decode steps = 47 for 48 new tokens.
4. **GPU active time:** sum of Metal command-buffer `GPUStart/GPUEnd` active
   durations (`c_gpu_us`); host blocking waits overlap GPU work and are never
   added to GPU active. Graph=4 27B has exactly one wait per forward.
5. **Modeled category times:** isolated kernel GPU timings × measured KPROF
   dispatch counts (host-side counter, no GPU topology change). These are
   estimates, not hardware counters or per-dispatch GPU timestamps.
6. **Historical cross-engine context:** R003.G.1 matched-model llama.cpp
   Metal numbers verified against archived raw log
   `experiments/r003g1-metal-performance-characterization/evidence/llamacpp-current-27b.log`
   and `BASELINE-COMPARISON.md`: 55t 96.20/9.34, 166t 135.47/8.97,
   547t 171.17/9.07, 1352t 184.05/9.21 tok/s. Historical/contextual only, not
   rerun in R003.G.2B; timing class differs (llama-server internal prompt and
   SSE committed decode).

## 3. Equivalence and correctness controls

- All isolated comparisons check bitwise output equality before timing
  (0 differing words/floats; canary/guard checks in qualification).
- Whole-model comparisons use complete 248,320-element FP32 logits and token
  streams; complete conv/recurrent/KV state counts are in
  `evidence/whole-model/`.
- Runtime diagnostics verify effective selectors and counters (`kernel`,
  `q8_decode`, `q8_gemm`, `q8_decode_calls`, `q8_r4b8_calls`,
  `q8_fallbacks=0`, `vsum=optimized`, one wait/forward on 27B graph4, zero
  KV upload/download, zero CPU Q8 fallbacks).
- Host CPU timers (`utime`) are not used for GPU category attribution.
- No privileged GPU clock/power/occupancy counters or hardware DRAM traffic
  counters were available; claims are limited accordingly.

## 4. Whole-engine protocol

Driver: `forth/bench-driver-q8.fs`; orchestrator:
`tools/run_whole_engine_bench_q8.py`. Each run:
- loads model, selects backend/graph/kernel/vsum/BF16 (`auto`, BF16 group=1),
  workers (10 for 27B, 8 for 0.8B), batch 32, context 4096, greedy sampling,
  reuse=0 (`B4D_REUSE=0`), 2-token warmup then `fb-reset`;
- prints `META` (model/backend/bf16/graph/kernel/q8 effective strings/workers/
  batch/context/mapped/copied weight bytes), `MEASURED` (phase times, GPU
  active/wait/submit, counters, q8opt per-request call deltas, vsum counters,
  KV/attn/rec counters, token IDs), and `CLOSE` (live buffers/groups);
- four 27B configs: `metal_g2_inc` (graph2, `opt` Q8), `metal_g2_q8opt`
  (graph2, `q8opt`), `metal_g4_inc` (graph4, `opt` Q8, optimized vsum),
  `metal_g4_q8opt` (graph4, `q8opt`, optimized vsum). Graph4 both sides use
  the optimized exact vsum kernel so the measured delta isolates Q8 changes;
- rotated order per repetition: rotated across all four configs so no config
  is systematically first/last; raw per-rep logs saved under
  `evidence/bench-whole/`.

## 5. Isolated protocol

- `run_final_isolated.py`: real 27B/0.8B GGUF tensors zero-copy mmap-wrapped,
  realistic Q8_0 activation buffers (scales 0.02–0.03, mixed int8), exact
  production geometry/params. GEMV all 9 27B + 7 0.8B B=1 shapes; GEMM B=2/4/7/
  8/16/19/32 for 5 27B shapes and B=4/7/16/32 for 4 0.8B shapes; bitwise check
  each; paired group + sync GPU/command medians.
- `run_candidate_gemv.py` / `run_candidate_gemm.py` / `run_gemm_confirm.py`:
  screening with alternating/interleaved paired rounds; all raw JSON/logs
  retained including rejected/neutral candidates.
- `run_baseline_q8.py`: baseline reproduction including control probe, batch
  sweep, 0.8B shapes, and 1 GiB diagnostic streaming read (`368.3 GB/s` in that
  session; archived R003.G.1 reference 378.9 GB/s).

## 6. Memory/allocation and transfers

Whole-engine driver records per-request `arena_b`, `rec_arena_b`,
`kv_alloc_b`, `kv_scratch_b`, upload/download counters, `mapped_b`,
`copied_b=0`, `weight_bufs`. Graph4 27B retains persistent KV 536,870,912 B,
recurrent arena 156,893,184 B, attention scratch 39,848,960 B at context 4096
(consistent with prior R003.G.2A evidence); no per-token allocation/upload
changes introduced by q8opt. Full tables are in `performance-analysis.json`
and raw `MEASURED` logs.

## 7. Assumptions and limits

- Shared-host contention can shift absolute wall and GPU-active times between
  sessions; comparisons rely on same-session rotated/pairs, and contamination
  is explicitly disclosed.
- Isolated logical bandwidth is not a promise of whole-model gain and does not
  measure physical DRAM traffic.
- Amdahl projections use measured category shares and actual isolated
  speedups; they are illustrative conditional bounds, not measured outcomes.
- No fresh llama.cpp comparison was run (bounded scope); R003.G.1 historical
  matched-model results are used as clearly labeled context only.
