# R003.F.4D — Benchmark Methodology

## 1. Hardware, software, environment

- **Host:** Apple M3 Max, 128 GB unified memory, macOS arm64.
- **Runtime:** Gforth 1.0.2 (`gforth-fast`); libcc cache under
  `build/cache/`; scratch/logs/PID ownership under `build/tmp/r003f4d/`.
- **Metal library:** shared `build/libforthbrain_metal.dylib` from the archived
  R003.F.4C.3 bridge (thin Objective-C interop). Production shader is
  `experiments/r003f4d-metal-full-attention/metal/kernels.metal`, assembled
  from `metal/r003f4d-kernels.metal` + `metal/r003f4d-exp-data.metal`;
  `tools/assemble_kernels.py --check` must report `matches=True`. Runtime
  compile flags are 0 (fast-math off).
- **Models (read-only, external):**
  - `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` — workers=8, d=1024,
    24 layers (18 linear + 6 full), vocab 248,320, mapped 1,186,447,360 B.
  - `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` — workers=10, d=5120,
    64 layers (48 linear + 16 full), vocab 248,320, mapped
    31,458,000,896 B (zero-copy; copied=0).
- **Sequential execution:** one process/run at a time; no overlapping
  large-model processes. Raw runner JSON records host snapshots before/after
  (`evidence/bench-{08b,27b}-raw.json`); every subprocess PID is recorded and
  cleaned through `tools/bench-pids.py` (`BENCH_DONE no_owned_remain=True`).

## 2. Engines compared

| Engine key | Backend | Graph | BF16 | Description |
|---|---|---|---|---|
| `cpu_r002` | native CPU R002 | 0 | auto | optimized native CPU incumbent (`r002` GEMM + `native` elementwise) |
| `metal_g3` | Metal | 3 (`rec-deltanet`) | auto | archived GPU-resident residual/RMSNorm/Conv1D/DeltaNet graph; CPU full attention/KV |
| `metal_g4` | Metal | 4 (`attn-full`) | auto | graph=3 + GPU-resident strict exact full attention and persistent KV |

Ordinary CPU remains non-Metal default; graph=2 remains Metal default.
Graph=4 is explicit opt-in.

## 3. Workloads and accounting

Prompt token IDs are preserved from the archived benchmark inputs (27B:
`experiments/r003e-metal-qwen27b/evidence/workloads.json` + long1200 token IDs
from `experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json`;
0.8B tokenized from the same `WORKLOAD_TEXTS` and asserted to be
55/166/547 tokens). Prompt files are written under
`build/tmp/r003f4d/bench-prompts/` and are not reused across models without
recording each model's ID files.

| Workload | Prompt tokens | Context | Batch | Sampler | max_new | Decode steps |
|---|---:|---:|---:|---|---:|---:|
| `w3_short` | 55 | 4096 | 32 | greedy | 48 | 47 |
| `card185` | 166 | 4096 | 32 | greedy | 48 | 47 |
| `long512` | 547 | 4096 | 32 | greedy | 48 | 47 |
| `long1200` (27B) | 1352 | 4096 | 32 | greedy | 48 | 47 |

- `prefill_tps = prompt_n / (prefill_us/1e6)`.
- `decode_tps = decode_steps / (decode_us/1e6)` (max_new=48 → 47 committed
  decode steps; first generated token is emitted at end of prefill).
- `ttft_ms = ttft_us/1000`; `total_ms = total_us/1000`.
- `/usr/bin/time -l` adds process wall/user/sys and whole-process peak RSS.
  Peak RSS is observed process RSS, not device memory; zero-copy mapped weights
  may not be resident RSS. Device/KV/scratch/rec bytes are separately
  accounted in `evidence/memory-characterization.json`.
- **3 rotated sequential reps** per workload/model/engine set; engine order is
  rotated `(r-1) mod 3` to reduce thermal/host drift. Each process runs a
  2-token warmup then `fb-reset` before the measured request. The warmup is
  essential for graph=4: first GPU execution of the strict attention pipelines
  incurs Metal shader/pipeline first-use cost (observed ~8–13 s cold first
  request on 27B); warmup excludes this from steady-state timings and is
  separately visible in CLI cold sessions.
- Graph=4 counters are cleared immediately before the measured generation
  (`g4-clear-stats` in `forth/bench-driver.fs`), so `attn_blocks`,
  `attn_fallbacks`, `kv_writes`, etc. are per measured request.

## 4. Graph=4 fast-path / cadence verification

`tools/run_benchmarks_r003f4d.py` and independently
`tools/recalc_summary.py` verify from raw logs:

- zero-copy weights (`mapped_b>0`, `copied_b=0`, `nocopy_hits>0`,
  `copy_hits=0`), device arithmetic probe `arith_ok=1`, and
  `cpu_q8_calls=0` for Metal;
- persistent recurrent state coverage (`rec_arena_b = 20,201,472` 0.8B /
  `156,893,184` 27B; `rec_state_uploads=1`, `rec_state_downloads=0`,
  `rec_core_gpu_layers>0`, 27B `rec_cpu_fallbacks=0`);
- graph=4 KV allocation `kv_alloc_b = 100,663,296` (0.8B) / `536,870,912`
  (27B) at context 4096; populated KV bytes equal
  `(prompt_n + decode_steps) * kv_dim * 8`; `kv_writes` equals
  `n_gpu_full_blocks * (prompt_n + decode_steps)` (3 GPU-eligible full blocks
  on 0.8B, 16 on 27B); `attn_blocks` equals GPU blocks × forward calls;
  `attn_fallbacks` equals 3 × forward calls on 0.8B and 0 on 27B;
- blocking wait cadence (`forward_calls = ceil(prompt_n/eff_b)+decode_steps`):
  - 0.8B: graph=3 **61**/forward; graph=4 **58**/forward;
  - 27B: graph=3 **17**/forward; graph=4 **1**/forward.
  Every run must match exactly; any mismatch fails the suite.
- per-run closeout `live_bufs=0 live_grps=0`; token sequences identical across
  all three engines for each workload (`unique_outputs=1`).

## 5. Historical llama.cpp context

`experiments/r003f3b-metal-bf16-projections/evidence/llamacpp-comparison-summary.json`
is copied into `evidence/performance-summary.json` only under
`historical_context` with a clear label, SHA-256 checksum, and cross-check
against the archived R003.F.4C.3 copy. It is **not** re-run in R003.F.4D; it
used a different engine (full GPU attention/DeltaNet/KV with relaxed
arithmetic) and client/SSE timing class. Historical token divergence versus
FORTHBrain remains recorded in that file (0.8B `w3_short` pos 7, `long512`
pos 21; 27B `long512` pos 21).

## 6. Reproduction

```sh
# Shader source/merge check
python3 experiments/r003f4d-metal-full-attention/tools/assemble_kernels.py --check

# Whole-model benchmark campaign (3 rotated reps; writes raw logs + JSON)
python3 experiments/r003f4d-metal-full-attention/tools/run_benchmarks_r003f4d.py --models 08b 27b

# Multi-turn reuse-on vs reuse-off contrast (27B graph=4)
python3 experiments/r003f4d-metal-full-attention/tools/run_incremental_r003f4d.py

# Independent recalculation and charts
python3 experiments/r003f4d-metal-full-attention/tools/recalc_summary.py
python3 experiments/r003f4d-metal-full-attention/tools/generate_charts.py
```
