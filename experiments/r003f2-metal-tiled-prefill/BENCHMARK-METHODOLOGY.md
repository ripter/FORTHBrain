# R003.F.2 — Benchmark Methodology & Host Conditions

Evidence: [`evidence/bench-08b-raw.json`](evidence/bench-08b-raw.json), [`evidence/bench-27b-raw.json`](evidence/bench-27b-raw.json), [`evidence/bench-27b-long-raw.json`](evidence/bench-27b-long-raw.json), [`evidence/bench-27b-incremental.json`](evidence/bench-27b-incremental.json), [`evidence/host-snapshot-m0.txt`](evidence/host-snapshot-m0.txt).

## 1. Workloads & Exact Tokenization

- **`Qwen3.8-27B`** (`~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`, `31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`):
  - Reused the **exact** R003.E token IDs (`experiments/r003e-metal-qwen27b/evidence/workloads.json`): `w3_short` (`55` tok), `card185` (`166` tok), `long512` (`547` tok).
  - Bounded longer-prompt workload `long1200` (`1,352` tok, tokenized by the 27B tokenizer; exact IDs saved in `evidence/bench-27b-long-raw.json`), `max_new = 16`, `2` rotated sequential repetitions.
  - Settings: `ctx = 4096`, `workers = 10`, `greedy`, `max_new = 48` (`47` committed decode steps), `nocopy`, `grouped`, warm `2`-token pass before each measured run.
- **`Qwen3.5-0.8B`** (`~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, `1,186,443,520` B):
  - Same 3 prompt texts tokenized with the 0.8B tokenizer (`55`, `166`, `547` tok), `ctx = 4096`, `workers = 8`, `greedy`, `max_new = 48`, `3` rotated sequential repetitions.

## 2. Engines & Rotated Sequential Schedule

Each repetition rotates engine order to distribute thermal drift across all 4 engines:
1. `fb-cpu-r002` (native CPU, R002 BF16 GEMM + native NEON elementwise, `B = 8`)
2. `fb-metal-r002-b16-f1` (R003.F.1 incumbent optimized Metal `opt_f1`, `B = 16`, `nocopy`, `grouped`, R002 overlay)
3. `fb-metal-r002-b16-opt` (R003.F.2 tiled Metal `opt`, `B = 16`, `nocopy`, `grouped`, R002 overlay)
4. `fb-metal-r002-b32-opt` (R003.F.2 tiled Metal `opt`, `B = 32`, `nocopy`, `grouped`, R002 overlay)

All large-model runs executed strictly sequentially (zero concurrent large-model processes).

## 3. Host Contention Disclosure (Important)

An unrelated owner-operated background process (`OrbStack Helper vmgr`, PID `25130`) intermittently consumed **~500%–900% CPU (~5–9 cores) and ~9.7–10.4 GiB RSS** during this session (`swap used = 33,594 / 34,816 MiB`, `memory_pressure free = 72%`). Per project policy, OrbStack, `llama-server` (PID `88613`, idle `0.1%` CPU), and `acestep` (port `7860`) were **never** terminated or disturbed.

Every single benchmark run recorded its pre-run `orbstack_cpu_pct_pre` in the raw JSON so quiet and contended snapshots are **explicitly separated** rather than silently pooled:
- **Uncontended `27B` snapshots (`orb ≤ 7.4%`):**
  - `fb-cpu-r002` Rep 0: `w3_short` (`19.79 / 3.93`), `card185` (`17.14 / 3.82`), `long512` (`13.13 / 2.30` — late spike during decode).
  - `fb-metal-r002-b16-opt` Rep 2: `w3_short` (`21.30 / 4.97`, `orb=0.9%`), `card185` (`19.70 / 4.67`, `orb=1.5%`).
- **Uncontended `0.8B` Rep 2 (`orb = 0.6%–11.7%`):**
  - `fb-cpu-r002`: `293.88 / 77.00` (`w3_short`), `279.43 / 74.71` (`card185`), `239.01 / 69.15` (`long512`).
  - `fb-metal-r002-b16-f1`: `198.63 / 35.64`, `193.33 / 36.39`, `171.08 / 35.14`.
  - `fb-metal-r002-b32-opt`: **`232.82 / 37.38`, `224.67 / 36.53`, `197.09 / 34.69`**.
- **Contended `27B` runs (`orb ≈ 200%–948%`):** All remaining reps (including `long1200`) are labeled contended; `fb-metal-r002-b16-opt card185 r0` experienced a severe unrelated spike (`gpu_exec = 62.86 s`, `0.67 tok/s` decode). Contended runs are preserved verbatim in raw JSON and disclosed wherever 3-rep medians are shown.

## 4. Incremental Benchmark Note (`bench-27b-incremental.json`)

In `run_long_27b`, Turn 1 generated 16 tokens from `card185` (`166` tok) into history, while the Turn 2 test string appended a hardcoded synthetic assistant reply rather than Turn 1's actual generated tokens. FORTHBrain therefore **correctly** detected `reason=prefix-mismatch` (`reused=0`, `new=209`) and performed a full replay (`19.26 tok/s` on `opt B=16` vs `10.49 tok/s` on `opt_f1 B=16`). True prefix-matching incremental state reuse on 27B was separately validated in [`evidence/b32-qualification.json`](evidence/b32-qualification.json) (`reused=17`/`25`, `reason=none`) and live on the server in [`evidence/server-smoke.json`](evidence/server-smoke.json) (`turn2='EMBER-4'`).

## 5. Timing & Memory Conventions

- `prefill_tok_per_s = prompt_tokens / (prefill_us / 1e6)` (warm forward timing inside Forth, excludes model load).
- `decode_tok_per_s = decode_steps / (decode_us / 1e6)` (`decode_steps = n_gen - 1 = 47`).
- `gpu_exec_ms` comes from Metal hardware command-buffer counters (`GPUEndTime - GPUStartTime`) and overlaps `gpu_wait_ms` and CPU work; do not add them together.
- Logical single-pass weight bandwidth (`weight_bytes / 1e9 / gpu_s`) is explicitly distinct from measured physical DRAM bandwidth.
- macOS `/usr/bin/time -l` `ru_maxrss` counts **only CPU-faulted pages** and omits file-backed Q8_0 mmap pages accessed solely via GPU page tables. Compare `MTLDevice.currentAllocatedSize` (`29.307 GiB`, `copied=0 B`) and `ru_maxrss` (`4,889.6 MiB` Metal vs `28,361.6 MiB` CPU) separately.
- Historical `011A` CPU-only and `R003.E` full-GPU `llama.cpp` Metal results are clearly labeled as separate uncontended historical campaigns and are **never** pooled with fresh R003.F.2 measurements.
