# R003.F.4A — Benchmark Methodology & Reproducibility

## 1. Environment & Models

- **Hardware:** Apple M3 Max, 128 GiB unified memory, AC power, macOS.
- **Host condition at start:** Quiet host (no OrbStack, no `llama-server`, swap `537 / 2,048 MB`, load `1.40`, zero thermal warnings). Full snapshot archived in [`evidence/host-snapshot-m0.txt`](evidence/host-snapshot-m0.txt).
- **Runtime:** `/Users/chrisrichards/local/gforth-1.0.2/bin/gforth-fast` (matching R003.F.3B).
- **Metal library:** `build/libforthbrain_metal.dylib` built from `experiments/r003f4a-metal-execution-graph/metal/{bridge.m,kernels.metal}` (`-Wall -Wextra -Werror`).
- **Models (accessed read-only outside repo):**
  - Primary: `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (64 trunk blocks: 16 full, 48 linear; 448 Q8_0 + 49 BF16 trunk projections; 64/64 FFN blocks Q8_0; vocab `248,320`).
  - Regression guard: `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (24 trunk blocks: 6 full, 18 linear; 93 Q8_0 + 94 F16; 19/24 FFN blocks Q8_0; vocab `248,320`).

## 2. Workloads & Exact Prompt Provenance

| Workload | 27B Prompt Tokens | Source |
|---|---:|---|
| `w3_short` | 55 | `experiments/r003e-metal-qwen27b/evidence/workloads.json` |
| `card185` | 166 | `experiments/r003e-metal-qwen27b/evidence/workloads.json` |
| `long512` | 547 | `experiments/r003e-metal-qwen27b/evidence/workloads.json` |
| `long1200` | **1,352** | `experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json["workload"]["token_ids"]` |

0.8B workloads (`w3_short`, `card185`, `long512`) are tokenized natively from the exact `WORKLOAD_TEXTS` dictionary in `experiments/r003e-metal-qwen27b/tools/run_27b_benchmark.py`.

## 3. Campaign Design

- **Context capacity:** `4,096`, greedy decoding, `max_new=48` (`47` committed decode steps), `B=32`, `warmup=1` (2-token warmup before measured run, matching R003.F.3B), `reuse=0` for primary benchmarks (separate 3-turn incremental campaign in `run_incremental_r003f4a.py`).
- **Rotated sequential execution:** Engine order rotates by `(rep - 1) % len(engines)` across repetitions to neutralize order/drift bias. No concurrent large-model processes.
- **27B engines (`nw=10`, 55 total runs):** `cpu_r002`, `metal_auto_g0`, `metal_strict_g0`, `metal_auto_g1`, `metal_strict_g1` × 3 reps on `w3_short`/`card185`/`long512` and × 2 reps on `long1200`.
- **0.8B engines (`nw=8`, 27 total runs):** `cpu_r002`, `metal_auto_g0`, `metal_auto_g1` × 3 reps on `w3_short`/`card185`/`long512`.
- **Zero-profiler-overhead timing:** Whole-model benchmark runs leave `mt-prof-on=0`. Detailed GPU execution, true sync overhead, barriers, idle gaps, and byte-transfer breakdowns come from the separate corrected `eff_b=32` profiler (`profile-r003f4a.fs`), whose overhead was measured at `+0.19%` (`profile-verify-27b.log`).
- **Memory metric:** Observed whole-process peak RSS (`maximum resident set size` from `/usr/bin/time -l`) per run; reported separately per process/engine.
- **PID discipline:** All benchmark processes are launched and tracked via `tools/bench-pids.py` under `build/tmp/r003f4a/pids/`.
- **Historical vs. contemporaneous:** All R003.F.4A comparisons (`cpu_r002`, `g0`, `g1`) are contemporaneous quiet-host runs. Historical `llama.cpp` Metal figures from R003.F.3B are labeled explicitly as historical context only and are NOT presented as new contemporaneous runs.

## 4. Exact Reproduction Commands

```sh
# Build Metal library
make metal-build

# Numerical, activation intervention, and lifecycle qualification
python3 experiments/r003f4a-metal-execution-graph/tools/verify_numerical_r003f4a.py
python3 experiments/r003f4a-metal-execution-graph/tools/run_act_intervention.py
python3 experiments/r003f4a-metal-execution-graph/tools/run_lifecycle_r003f4a.py

# Whole-model benchmarks, incremental continuation, and before/after profiles
python3 experiments/r003f4a-metal-execution-graph/tools/run_benchmarks_r003f4a.py 08b
python3 experiments/r003f4a-metal-execution-graph/tools/run_benchmarks_r003f4a.py 27b
python3 experiments/r003f4a-metal-execution-graph/tools/run_incremental_r003f4a.py
python3 experiments/r003f4a-metal-execution-graph/tools/run_profile_graph_r003f4a.py

# Independent recalculation from raw .log files
python3 experiments/r003f4a-metal-execution-graph/tools/recalc_summary.py

# Focused regressions and archive integrity
python3 experiments/r003f4a-metal-execution-graph/tools/run_focused_regressions.py
python3 experiments/r003f4a-metal-execution-graph/tools/verify_archive_integrity.py
```
