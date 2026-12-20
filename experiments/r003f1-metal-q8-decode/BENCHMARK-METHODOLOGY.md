# R003.F.1 — Benchmark Methodology & Host Disclosure

## 1. Workloads & Exact Token Parity

- **`Qwen3.8-27B`:** Reuses the **exact** integer token-ID arrays from `experiments/r003e-metal-qwen27b/evidence/workloads.json` (`w3_short`: 55 tokens, `card185`: 166 tokens, `long512`: 547 tokens).
- **`Qwen3.5-0.8B`:** Tokenizes the identical prompt texts using the 0.8B tokenizer (`w3_short`: 55, `card185`: 166, `long512`: 547 tokens).
- Common settings: `context = 4096`, greedy sampling, `max_new = 48`, 2-token warmup excluded from steady-state measurements, `reuse = off`.
- Decode throughput denominator: **actual committed decode steps** (`decode_steps = n_gen - 1 = 47` on every run of all 54 benchmark executions).
- Rotation schedule across 3 sequential repetitions:
  - Rep 0: `cpu → b1 → opt`
  - Rep 1: `b1 → opt → cpu`
  - Rep 2: `opt → cpu → b1`

## 2. Host Contention Disclosure (Transparent Reporting)

Full before/after snapshots are archived inside [`evidence/bench-08b-raw.json`](evidence/bench-08b-raw.json) and [`evidence/bench-27b-raw.json`](evidence/bench-27b-raw.json). No owner or unrelated user processes were terminated or disturbed.

- **`Qwen3.5-0.8B` suite (27 runs):** Quiet host throughout; consistent across all 3 repetitions.
- **`Qwen3.8-27B` suite (27 runs):**
  - `Rep 0` (`fb-cpu-r002` all 3 workloads, `fb-metal-r002-b16-b1` all 3, `fb-metal-r002-b16-opt` `w3_short` and `card185`): uncontended (`w3_short`: CPU `4.01`, `b1` `3.86`, `opt` **`5.05 tok/s`**).
  - Starting during `Rep 0 long512` and persisting through `Rep 1` and `Rep 2`, an unrelated user process (`OrbStack Helper`) spiked to **`~819%` CPU** (`vm.loadavg` `9.56 7.23 5.49`, `swap` `33,601.94M / 34,816.00M` used). All three engines slowed together during Reps 1–2, which is why CPU R002's 3-rep median dropped from `~4.0` to `2.79–2.94 tok/s`.
  - Both the **full 3-rep rotated medians** and the **uncontended Rep 0 `w3_short` snapshot** are reported explicitly in [`REPORT.md`](REPORT.md) and [`evidence/cpu-metal-performance-chart.png`](evidence/cpu-metal-performance-chart.png).
- **27B profiler (`profile-27b-comparison.json`):** Light background load (~2 cores) during the `opt` CPU sub-timings inflated CPU `bf16_qkv` / `delta` / `silu` compared to `b1`, whereas Metal hardware-counter GPU execution (`command.GPUEndTime - GPUStartTime`) remained clean (`139.89 → 79.95 ms/tok`, `176.03 → 308.01 GB/s`).

## 3. Memory & Cross-Engine Scope Notes

- **macOS unified-memory RSS caveat:** `/usr/bin/time -l` `ru_maxrss` counts **only** CPU-faulted pages. File-backed Q8_0 `mmap` pages accessed solely through Metal GPU page tables do **not** appear in CPU `ru_maxrss`. [`evidence/memory-ownership.json`](evidence/memory-ownership.json) reports `MTLDevice.currentAllocatedSize` (`31,463,456,768 B` = `29.303 GiB`), `mapped_nocopy_bytes` (`31,458,000,896 B`), `copied_gpu_weight_bytes` (**`0 B`**), `cpu_peak_rss_bytes` (`5,126,438,912 B` = `4,889.0 MiB`), and `peak_footprint_bytes` (`5,290,205,392 B` = `5,045.1 MiB`) separately.
- **Cross-engine comparison scope:** Archived `llama.cpp` Metal numbers (`~11.0 tok/s` decode, `110–184 tok/s` prefill from R003.E) are cited strictly as historical context (not freshly re-run under this session's host load). `llama.cpp` offloads 66/66 layers to Metal, whereas FORTHBrain Metal is a hybrid engine offloading the 448 Q8_0 projections (`83.43%` of projection bytes) while keeping 49 BF16 projections, attention, DeltaNet, and norms on CPU.
