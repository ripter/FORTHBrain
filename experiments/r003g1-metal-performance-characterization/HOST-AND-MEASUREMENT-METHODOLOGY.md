# R003.G.1 — Host Conditions and Measurement Methodology

Date: 2026-12-22. All measurements in this assignment were taken on the canonical
repository host described below. Raw host snapshots are archived with the runs
(`evidence/host-baseline.json`, `evidence/sustained-probe.{json,log}`,
`evidence/bench-*-raw.json`). Nothing in this document infers GPU clock
frequency or thermal throttling from timing alone.

## 1. Hardware and software environment

| Item | Recorded value |
|---|---|
| Host model | Apple MacBook Pro (`hw.model=Mac15,9`), Apple M3 Max |
| CPU | 16 logical cores (`hw.ncpu=16`, arm64) |
| GPU | Apple M3 Max, 40 GPU cores (`gpu-core-count=40`, Apple GPU family 9) |
| Unified memory | 137,438,953,472 B (128 GiB), `hw.memsize` |
| OS | macOS 27.3 (build 26C62), Darwin 27.3.0 arm64 |
| Power | AC Power; battery charging (77% at baseline snapshot); `powermode 0` (default; High Power Mode = No, Low Power Mode = No) |
| Thermal status | `pmset -g therm`: no thermal warning and no performance warning recorded; no CPU power status recorded |
| Runtime | Gforth 1.0.2 `gforth-fast`; production Metal bridge `build/libforthbrain_metal.dylib` built from archived R003.F.4C.3 `bridge.m`; production shader `experiments/r003f4d-metal-full-attention/metal/kernels.metal` (SHA-256 `5eafb571…0dd6e5`) |
| Models | Qwen3.8-27B-UD-Q8_K_XL.gguf: 31,457,991,680 B, SHA-256 `af36ecb6…d990377`; Qwen3.5-0.8B-UD-Q8_K_XL.gguf: 1,186,443,520 B, SHA-256 `167183ae…62805` — both verified this assignment (`evidence/model-identity.json`) |

The models were read read-only from `~/dev/localGGUF/`; no model file was
modified or copied.

## 2. Host contention observed during the assignment

The host is shared and was **not guaranteed quiet** during R003.G.1. The
baseline snapshot (`evidence/host-baseline.json`) recorded:

- **Available memory (free + inactive + speculative pages):** 67,013,951,488 B
  (about 62.4 GiB; `memory_pressure -Q` reported 58% system-wide free). Physical
  memory was not exhausted at baseline.
- **Swap:** total 55,296 MiB, used 54,535.8 MiB, free 760.2 MiB (encrypted).
  This is a large persistent swap allocation from long-running host workload,
  not swap activity caused by R003.G.1; page-in/out behavior is preserved per
  run in the raw JSON where relevant.
- **CPU load average:** 2.90 / 2.96 / 3.04 (1/5/15 min) at baseline; ~2.8–3.0
  during the sustained probe.
- **GPU driver snapshot (non-privileged `ioreg -c AGXAccelerator`):**
  `Device Utilization %` 90–95, `Renderer Utilization %` 6–29,
  `Tiler Utilization %` 6–29, `In use system memory` ~49 GB,
  `Alloc system memory` ~102 GB. These are coarse driver/allocator fields, not
  a per-kernel profiler and not hardware bandwidth counters; they are recorded
  only as context.
- **Owner-operated background processes visible at baseline (not touched):**
  `llama-server` PID 97105 (~40 GB RSS, 0–17% CPU), OrbStack Helper PID 95815,
  Slate Terminal, LibreWolf/GPU Helper, WindowServer, iStatistica Pro, Python
  helper processes, and the coding harness. No owner process was terminated,
  no owner port was bound, and no system-wide setting was changed.

Per-run host snapshots are embedded in each benchmark runner JSON and every raw
log directory. The final report labels all numbers as taken under these
observed host conditions; where a run shows contention-related spread, raw
min/max and individual repetitions are preserved rather than hidden.

### 2.1 What earlier campaigns showed, and what this means for measurement

Prior evidence (`experiments/r003f4a-metal-execution-graph/SUSTAINED-PERFORMANCE-INVESTIGATION.md`)
found that an earlier ~2× bimodality on long-context Metal workloads was not
reproduced on a quiet host and was not caused by sustained shader slowdown in
their controlled traces. The measured cause of the sharp cliff there was **GPU
queue delay** (`GPUStartTime − commit_end`), not GPU kernel duration: on an
un-warmed first call GPU execution stayed constant (`4,180 ms` vs `4,175 ms`)
while queue delay rose 3.55× (`978 → 3,473 ms`); a 30 s idle pause added
`+401 ms` to queue delay. The historical R003.F.4C.3/R003.F.4D campaigns ran
with owner background services present (including a 40 GB `llama-server`
mapping) and occasional swap/memory-pressure excursions; their raw logs show
large CPU-side spread (`cpu_r002` `w3_short` prefill min 2.63 vs max 19.00
tok/s) and some Metal outlier repetitions.

R003.G.1 therefore adopts the following rules:

1. **Explicit warm surface:** every in-process engine benchmark runs a 2-token
   warmup followed by `fb-reset` before the measured request, excluding Metal
   shader/pipeline first-use and cold queue start. Cold first-use is measured
   separately and clearly labelled.
2. **Rotated repeated measurement:** primary 27B/0.8B comparisons use 3
   sequential reps with engine order rotated by rep index
   (`(engine_index + rep) mod n_engines`) so thermal/host drift does not
   systematically favour one engine. No overlapping large-model processes.
3. **Contention labelling:** each runner stores before/after host snapshots.
   CPU-bound results are explicitly labelled "contended host"; GPU execution
   and host wait are reported separately via `MTLCommandBuffer` timestamps and
   CPU/wall clocks, never conflated.
4. **No timing-only thermal inference:** `pmset -g therm` warning status is
   recorded; GPU frequency/power are not inferred from throughput.
5. **Identical inputs:** exact preserved prompt token-ID files are used for all
   FORTHBrain engines and the same token-ID arrays are sent to llama.cpp;
   token agreement is recorded rather than assumed.
6. **Overlap-aware accounting:** GPU execution time is never added to a
   blocking wait that already contains it. Wait, GPU active time, encode,
   commit, queue delay and idle gaps are kept as separate timeline fields.
7. **Bounded work:** expensive 1352-token runs are limited to the pairs needed to
   explain context scaling; no repeated equivalent benchmark commands are run
   for the same configuration.

## 3. Small sustained-workload timing characterization

Tool: `tools/run_sustained_probe.py` (model-independent; uses the production
Metal bridge synchronous dispatch path and a deterministic 512 MiB grid-stride
streaming-read kernel, one dispatch per sample, 30 s continuous run, then a
15 s idle pause and 80 post-pause calls). Raw per-call samples:
`evidence/sustained-probe.log`; aggregate `evidence/sustained-probe.json`.

| Group | n | GPU exec median ms | GPU exec p10 / p90 ms | Logical bandwidth median | Wall median ms |
|---|---:|---:|---:|---:|---:|
| Cold first calls | 8 | 1.488 | 1.398 / 1.534 | 360.7 GB/s | 1.739 (max 11.51) |
| Warmup calls | 8 | 1.437 | 1.353 / 1.532 | 373.6 GB/s | 1.665 |
| Continuous 30 s | 18,292 | 1.341 | 1.332 / 1.452 | 400.3 GB/s | 1.597 |
| After 15 s idle pause | 80 | 1.351 | 1.343 / 1.426 | — | 1.618 (max 22.61) |

Observations supported by the probe:

- **Cold vs warm is measurable:** first cold calls were ~11% slower in GPU
  execution (1.488 vs 1.341 ms median) and had a 11.5 ms first-call wall
  outlier; warmup removes this.
- **Continuous short-run variation is small but real:** sustained p90 GPU time
  was 8.3% above median, max/min = 2.17× (1.328–2.875 ms). There is a modest
  upward drift in the final quartile (median 1.432 ms vs 1.333 ms first
  quartile) with **no** `pmset` thermal/performance warning; without privileged
  frequency counters this is recorded as an unexplained observation and not
  attributed to throttling.
- **Idle pause affects host/queue latency more than kernel time:** GPU median
  after 15 s idle was within 0.7% (1.351 vs 1.341 ms), while wall time had a
  22.6 ms outlier. This is consistent with the earlier queue-delay finding and
  motivates the 2-token warmup plus rotated reps.
- **Practical streaming bandwidth under these conditions:** ~400 GB/s logical
  single-pass read throughput on 512 MiB; this is a measured workload-specific
  figure, not a hardware DRAM counter (see `BANDWIDTH-AND-COMPUTE-ANALYSIS.md`).

## 4. Reproduction

```sh
python3 experiments/r003g1-metal-performance-characterization/tools/host_conditions.py \
  --hardware --out experiments/r003g1-metal-performance-characterization/evidence/host-baseline.json
python3 experiments/r003g1-metal-performance-characterization/tools/model_identity.py
python3 experiments/r003g1-metal-performance-characterization/tools/run_sustained_probe.py \
  --duration-s 30 --pause-s 15 --post-pause-calls 80
```
