# R003.F.4C.3 — Benchmark Methodology

## 1. Hardware, software and environment

- **Host:** Apple M3 Max, 128 GB unified memory, macOS arm64.
- **Runtime:** Gforth 1.0.2 (`gforth-fast`); libcc cache under `build/cache/`;
  scratch, logs, and `tools/bench-pids.py` ownership records under
  `build/tmp/r003f4c3/`.
- **Metal library:** `build/libforthbrain_metal.dylib` compiled from
  `experiments/r003f4c3-metal-deltanet-integration/metal/bridge.m`; runtime MSL
  compilation uses `compile_flags = 0` (fast math off); production shader is
  `metal/kernels.metal` (assembled, `assemble_kernels.py --check` matches).
- **Models (read-only external GGUF, never modified/copied):**
  - `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`nw=8` workers,
    `d_model=1024`, 24 layers: 18 linear + 6 full, vocab 248,320).
  - `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`nw=10`, `d_model=5120`,
    64 layers: 48 linear + 16 full, vocab 248,320). Identity verified:
    31,457,991,680 bytes, SHA-256
    `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`.
- **Sequential execution:** all runs execute one at a time; no large-model
  process overlaps. Each run records a host snapshot (date, swap, memory
  pressure, load average, busy processes). Suite-level before/after host
  snapshots are preserved in `evidence/bench-{08b,27b}-raw.json`.
- **Ownership tracking:** every benchmark subprocess is recorded through
  `tools/bench-pids.py`; `BENCH_DONE no_owned_remain=True` and final
  `verify_no_owned` confirm no assignment-owned process remains.

## 2. Engines compared

| Engine key | Backend | Graph | BF16 | Description |
|---|---|---|---|---|
| `cpu_r002` | native CPU R002 | n/a | auto | Optimized native CPU incumbent (`--gemm r002`, `--elem native`) |
| `metal_g2` | Metal | 2 (`layer-conn`) | auto | **Metal default**; residuals/RMSNorm/layer connections GPU-resident; linear recurrence/full attention on CPU |
| `metal_g3` | Metal | 3 (`rec-deltanet`) | auto | Explicit opt-in; adds GPU-resident Conv1D + Gated DeltaNet linear core |

Ordinary CPU remains the non-Metal default; graph=2 remains the Metal default.
Graph=3 was not made default (see measured tradeoff in `REPORT.md`).

## 3. Workloads and accounting rules

Token IDs are preserved from R003.E / R003.F.2 / R003.F.4B (no re-tokenization
on 27B; 0.8B tokenized once from the same preserved `WORKLOAD_TEXTS` and
asserted to be 55/166/547 tokens):

| Workload | Prompt tokens | Context | Batch | Sampler | `max_new` | Committed decode steps |
|---|---:|---:|---:|---|---:|---:|
| `w3_short` | 55 | 4096 | 32 | greedy | 48 | 47 |
| `card185` | 166 | 4096 | 32 | greedy | 48 | 47 |
| `long512` | 547 | 4096 | 32 | greedy | 48 | 47 |
| `long1200` (27B) | 1352 | 4096 | 32 | greedy | 48 | 47 |

- `prefill_tps = prompt_n / (prefill_us / 1e6)`.
- `decode_tps = decode_steps / (decode_us / 1e6)`.
- `ttft_ms = ttft_us / 1000` (first generated token emitted at end of prefill).
- `total_ms = total_us / 1000` (engine-reported prefill + decode + host
  overhead; excludes process start/model load).
- Process `/usr/bin/time -l` provides `real`/`user`/`sys` wall and CPU times
  plus whole-process `peak_rss_mib`; `load_ms` is the driver-measured
  `fb-load` phase. Peak RSS is CPU-faulted resident memory and excludes
  GPU-only zero-copy mapped weight pages (`copied_b=0`, `mapped_b` reported).
- Each workload/engine uses **3 rotated sequential reps**; engine ordering is
  rotated by `(r-1) mod N` to cancel thermal/host drift. Standard runs execute
  a 2-token warmup followed by `fb-reset`; warmup timings are excluded.
- **Cold vs warm (`card185`, 27B & 0.8B, graph=2 and graph=3):** cold = fresh
  process loads model then measured generate immediately with
  `B4C3_WARMUP=0` (no execute warmup); warm = same fresh process with
  2-token warmup then `fb-reset` (`B4C3_WARMUP=1`). This measures first-call
  Metal queue/dispatch warmup hysteresis (not disk-cache state); internal
  `load_ms` is reported separately. Token IDs must match cold vs warm.
- **Multi-turn reuse contrast (27B graph=3):** 3-turn conversation starting
  from `card185` (166t), appending 16 generated tokens + 12 follow-up tokens
  per turn (`forth/incremental-driver.fs`), run with state reuse on
  (`INC_REUSE=1`) and disabled (`INC_REUSE=0`). Tokens must match across both
  modes; reuse-on turns 2/3 must report `reused_n>0 full_replay=0`, reuse-off
  must report `reused_n=0 full_replay=1`, and prefill/total time must improve.

## 4. Sync-wait and fast-path verification

The benchmark driver (`forth/bench-driver.fs`) records raw counters per run:
`cmd_bufs`, `sync_waits`, `dispatches`, `graph_chains`, `graph_saved_waits`,
`graph_barriers`, `arena_b`, `rec_arena_b`, `total_gpu_b`, `gpu_exec_us`,
`gpu_wait_us`, `gpu_submit_us`, `cpu_q8_calls`, `rec_core_gpu_layers`,
`rec_cpu_fallbacks`, `rec_pre_uploads`, `rec_state_uploads`,
`rec_state_downloads`, `rec_state_upload_b`, `rec_state_download_b`,
`nocopy_hits`, `copy_hits`, `arith_ok`, and BF16 counters.

`tools/recalc_summary.py` independently recomputes expected sync waits from
raw logs using `forward_calls = ceil(prompt_n / eff_b) + decode_steps` and the
qualified per-call cadence:

- 27B: graph=2 = **65 waits/forward**, graph=3 = **17 waits/forward**;
- 0.8B: graph=2 = **27 waits/forward**, graph=3 = **61 waits/forward**
  (0.8B graph=3 pays CPU post-attention fallback boundaries).

Every run must satisfy `actual sync_waits == expected`; any mismatch fails the
suite (`all_ok=False`).

**Fast-path acceptance** is recorded as: device arithmetic probe `arith_ok=1`,
zero-copy weights (`mapped_b>0`, `copied_b=0`, `nocopy_hits>0`,
`copy_hits=0`), `cpu_q8_calls=0` for Metal, exponential graph chains, and
graph=3 recurrent-core coverage (`rec_core_gpu_layers>0`,
`rec_state_uploads=1` per fresh context, `rec_state_downloads=0`; 27B
`rec_cpu_fallbacks=0`; 0.8B expected F16 CPU post fallbacks reported as raw
counts, not claimed as GPU coverage). Per-row RMSNorm Stage-1 acceptance is
not instrumented by the production kernel; correctness is unaffected because
domain rejects fall back to exact Stage 2/3 (documented limitation).

State-transfer bytes are accounted as
`rec_state_uploads * rec_arena_b` and `rec_state_downloads * rec_arena_b`
(full Conv1D-history + DeltaNet-state surfaces per transfer). State allocation
is `rec_arena_b` per context; transient arena scratch is `arena_b`;
`total_gpu_b = arena_b + rec_arena_b`.

## 5. Historical llama.cpp context (not re-run)

The R003.F.3B `llama.cpp` Metal numbers in the chart are copied from
`experiments/r003f3b-metal-bf16-projections/evidence/llamacpp-comparison-summary.json`
and labelled **HISTORICAL ONLY — R003.F.3B llama.cpp Metal baseline, not
re-run in R003.F.4C.3**. That engine ran full GPU attention/DeltaNet/KV with
relaxed GPU arithmetic and reported client/SSE timing class; it is not a
same-configuration comparator to FORTHBrain's strict hybrid graph and is not
merged into current claims. The historical evidence is preserved unchanged.

## 6. Reproduction

```sh
# Build libraries and shader check
make metal-build
python3 experiments/r003f4c3-metal-deltanet-integration/tools/assemble_kernels.py --check

# Whole-model benchmark campaign (3 rotated reps; writes raw logs + JSON)
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_benchmarks_r003f4c3.py --models 08b 27b

# Multi-turn reuse on/off contrast
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_incremental_r003f4c3.py

# Independent recalculation and chart
python3 experiments/r003f4c3-metal-deltanet-integration/tools/recalc_summary.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/generate_charts.py
```
