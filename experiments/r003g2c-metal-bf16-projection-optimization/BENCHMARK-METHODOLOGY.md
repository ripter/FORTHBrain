# R003.G.2C — Benchmark Methodology

Hardware: Apple M3 Max (12P+4E CPU, 40-core GPU), 128 GiB unified memory,
macOS 27.x, Gforth 1.0.2 ARM64. The host is shared with an owner-operated
`llama-server` (Qwen4-35B-A3B, port 8080) that was running throughout and was
never touched; host snapshots before/after every session are stored with the
results. No benchmark, capture or model process launched by this assignment
was left running (see `evidence/archive-integrity.json` and the closeout
notes).

## 1. Isolated projection measurement (`tools/run_candidates_bf16.py`)

* Weights: real GGUF slices of `blk.3.attn_q/k/v.weight` (zero-copy mmap of
  `Qwen3.8-27B-UD-Q8_K_XL.gguf`, verified in `evidence/model-identity.log`).
* Activations: one deterministic buffer (`N(0, 0.5)`, seed 2026) shared by
  every kernel of a row; identical input bits for incumbent and candidate.
* Timing class A — GPU execution time of a grouped command buffer
  (`GPUStartTime → GPUEndTime`) containing `R` repetitions of one dispatch
  with a memory barrier between repetitions (`R` chosen for ≈ 8 ms), 1 warmup
  command buffer, 5 measured; alternating incumbent/candidate order over
  rounds (3 rounds); reported value = median over rounds of the per-repetition
  GPU time. This is kernel execution, not client latency.
* Timing class B — synchronous single-dispatch client time
  (`command_ms` = encode + commit + wait) and its GPU interval, medians of 5.
* Every row is checked bitwise against the native CPU incumbent; shapes with
  `B ≤ 8` and `M·K ≤ 1024·5120` are additionally checked against the
  independent Python reference.
* Logical effective bandwidth = `M·K·2 / GPU time`; it is **not** hardware DRAM
  traffic and it is stated separately from the R003.G.1 streaming-read
  reference (368.3 GB/s contextual, 378.9 GB/s historical).
* Device cascade counters (`L2` entries, `L3` rows) are read from the kernel's
  counter buffer for each measured dispatch.

## 2. Whole-engine measurement (`tools/run_whole_engine_bench.py`)

* Model: `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256
  `af36ecb6…990377`). Prompt token ids: archived `w3_short` (55), `card185`
  (166), `long512` (547) from
  `experiments/r003e-metal-qwen27b/evidence/workloads.json`.
* Fixed across configurations: Q8 selector `q8opt`, exact vsum `optimized`,
  BF16 mode `auto`, workers 10, batch 32, context 4096, reuse off, greedy
  sampling, 2-token warmup, state reuse off.
* Primary (`--mode primary`): one fresh process per run, 48 new tokens
  (47 committed decode steps); four configurations (graph=2/graph=4 × BF16
  selector `inc`/`a7`) rotated per repetition; medians and full per-rep
  samples are kept (no outlier deletion). Engine-internal timers:
  `prefill_us`, `decode_us`, `ttft_us`, `total_us`, `gpu_exec_us`.
  Throughputs: `new_n / prefill_s`, `decode_steps / decode_s`
  (committed-step accounting).
* Paired supplement (`--mode paired`): one process per workload, 5 adjacent
  A/B repetitions with alternating order, 12 new tokens (11 committed decode
  steps); medians of per-rep ratios.
* Every run records effective selectors, `sync_waits`, `kv_uploads`,
  `kv_downloads`, `mapped_b`/`copied_b`, BF16 counters and the generated token
  ids (token agreement across configurations is checked).

## 3. Conditions and contamination rules

* Absolute times are shared-host dependent (the R003.G.2B campaign observed
  212–322 GB/s for the same kernel in slow/fast states). Isolated comparisons
  are therefore always paired inside one process; whole-engine conclusions use
  rotated repetitions plus the same-process paired supplement, and every raw
  sample is archived.
* Timing sessions were started only after the qualification jobs of this
  assignment had finished; overlapping runs (qualification + smoke tests)
  are labelled as such and never used for performance claims.
* Cross-engine llama.cpp numbers are quoted from archived R003.G.1 evidence
  (`llamacpp-current-27b.log`, `BASELINE-COMPARISON.md`) as historical context;
  no cross-engine bitwise or timing-class equivalence is claimed.

## 4. Recalculation

`tools/recalc_results.py` recomputes every table/chart value from the raw JSON
under `evidence/` (`isolated/`, `whole-engine-bench.json`,
`paired-whole-engine.json`, `kernel-qualification.json`,
`whole-model/whole-model-qualification.json`) and writes
`evidence/performance-analysis.json`.
