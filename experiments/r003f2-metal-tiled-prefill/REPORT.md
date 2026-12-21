# R003.F.2 — Tiled Metal Q8_0 Prefill GEMM

Assignment: R003.F.2  
Branch: `feature/metal-tiled-q8-prefill`  
Starting commit (`main`): `32e6b9da241546c696e91dbee348bae77c99ec9e`  
Models:
- `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
- `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B)  
Hardware: Apple M3 Max (12P+4E, 128 GiB unified memory, Gforth 1.0.2 ARM64)  
Status: **COMPLETE — VALIDATED & QUALIFIED (`B = 1..32`)**

## Summary

R003.F.2 replaces R003.F.1's non-tiled prefill kernel (`f2_t8_r4`) with **2D register-tiled exact-`fused2` Q8_0 GEMM kernels** and extends the qualified Metal batch ceiling from **`B = 1..16` → `B = 1..32`**, while keeping **100% byte-identical complete-logit equivalence** across both Qwen models and preserving R003.F.1's `B=1` decode performance (`~80.4 ms/tok`, `306.3 GB/s`).

Accepted dispatch policy (`FORTHBRAIN_METAL_KERNEL=opt`, default, `TIER-METAL-FUSED2-EXP`, fast math OFF):
- **`B = 1` (decode):** `q8_0_projection_fused2_s32_r1` (`tx=128`, unchanged R003.F.1 winner)
- **`B = 2..3` (small prefill):** `q8_0_projection_fused2_t8_r2_b8` (`tx=64`, `2 rows × 8 tokens`, zero barriers)
- **`B >= 4` (prefill, `4..32`):** `q8_0_projection_fused2_t8_r4_b4` (`tx=64`, `4 rows × 4 tokens`, zero barriers)

Key measured results:
- **27B `176`-token prefill GPU exec (hardware counter):** `65.30 ms/tok` (`opt_f1 B=16`) → **`21.21 ms/tok` (`opt B=16`, `3.08×` faster)** → **`19.45 ms/tok` (`opt B=32`, `3.36×` faster, `-45.5%` command buffers)**!
- **27B `B=1` decode GPU exec (16 steps, zero regression):** `82.44 ms/tok` (`opt_f1`) → **`80.87 ms/tok` (`opt B=16`)** / **`80.41 ms/tok` (`opt B=32`, `306.26 GB/s`)**.
- **27B uncontended snapshots (`orb ≤ 7.4%`):** Metal tiled `opt B=16` **beats native CPU R002 on BOTH prefill and decode**:
  - `w3_short` (55t): **`21.30 tok/s` prefill / `4.97 tok/s` decode** (`opt B=16`, `orb=0.9%`) vs CPU R002 `19.79 / 3.93` (`orb=2.0%`) and `opt_f1` `8.38–9.10 tok/s` prefill!
  - `card185` (166t): **`19.70 tok/s` prefill / `4.67 tok/s` decode** (`opt B=16`, `orb=1.5%`) vs CPU R002 `17.14 / 3.82` (`orb=7.4%`) and `opt_f1` `8.55–9.80 tok/s` prefill!
- **27B 3-rep rotated medians (contended by unrelated `OrbStack Helper` CPU load; see [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md)):**
  - `w3_short`: `opt_f1` `8.70` → `opt B=16` `14.44` → **`opt B=32` `16.15 tok/s`** (`1.86×` vs `opt_f1`, CPU `16.84`).
  - `card185`: `opt_f1` `8.76` → `opt B=16` `14.33` → **`opt B=32` `16.54 tok/s`** (`1.89×` vs `opt_f1`, `1.68×` vs CPU `9.84`).
  - `long512`: `opt_f1` `8.25` → `opt B=16` `13.70` → **`opt B=32` `15.56 tok/s`** (`1.89×` vs `opt_f1`, `1.50×` vs CPU `10.36`).
  - `long1200` (1,352t, 2 reps): `opt_f1` `7.38` → `opt B=16` `11.24` → **`opt B=32` `12.78 tok/s`** (`1.73×` vs `opt_f1`, `1.50×` vs CPU `8.51`, `gpu_exec` `99.5 s → 33.2 s` = **`3.00×` faster**!).
- **0.8B quiet Rep 2 (`orb = 0.6%–11.7%`):** `opt B=32` hits **`232.82 / 224.67 / 197.09 tok/s` prefill** (vs `opt_f1` `198.63 / 193.33 / 171.08 tok/s`, **`1.15–1.17×` faster**).
- **Numerical & lifecycle qualification:**
  - **1,253/1,253** real-tensor microbenchmark rows byte-identical to `b1`.
  - **195/195** projection-level adversarial/edge-case tests PASS (all 4 exact-`fused2` kernels `39/39` byte-identical).
  - **244/244** complete `248,320`-float whole-model logit comparisons byte-identical (`0.8B` 122/122, `27B` 122/122, `max_abs = 0.0`, `nonfinite = 0`).
  - **`B = 1..32` promotion addendum:** PASS on BOTH models (`12/12` byte-identical, `B=33` rejected with `GATE-FAIL-MAX-B`, `B=32↔16` reuse `reason=none`, `MTL_DEBUG_LAYER=1` & `group_wait` fault clean).
  - **10/10** fault-injection & `MTL_DEBUG_LAYER=1` tests PASS (`live_bufs=0`, `live_grps=0`).
  - **Rejected hardware MMA contrast (`sgmm_f32_exp`):** reached **`5,658.9 GFLOP/s` (`8.19 ms/tok`)** at `B=16`, up to `7,987 GFLOP/s` at `B=64`, but **FAILED** the fixed R003.B/C whole-model gates on both `0.8B` (`0.3472 / 0.3116`) and `27B` (`0.5078 / 0.4422`). Strictly unqualified and never default.

## How to Try It

Interactive CLI chat (`METAL_KERNEL=opt`, `METAL_BATCH=32` default):
```bash
cd ~/dev/FORTHBrain-public
make metal-chat \
  METAL_MODEL=qwen38-27b \
  METAL_WORKERS=10 \
  METAL_BATCH=32 \
  METAL_CONTEXT=4096 \
  METAL_GEMM=r002 \
  METAL_ELEM=native
```
Reproducible R003.F.1 incumbent comparison:
```bash
make metal-chat METAL_MODEL=qwen38-27b METAL_KERNEL=opt_f1 METAL_WORKERS=10 METAL_BATCH=16 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native
```
OpenAI-compatible server (port `18632`, `metal_kernel=opt`, `batch=32`):
```bash
./tools/server/run-server.sh \
  --model qwen38-27b --backend metal --workers 10 --batch 32 --context 4096 \
  --thinking off --preserve on --gemm r002 --elem native --port 18632 --log-stats
```
Verified live: [`evidence/server-smoke.json`](evidence/server-smoke.json) (`turn1='OK'`, `turn2='EMBER-4'`, `metal_kernel=opt`) and [`evidence/cli-smoke.log`](evidence/cli-smoke.log).

## Chart & Performance Summary

Chart: [`evidence/forthbrain-performance-progression.png`](evidence/forthbrain-performance-progression.png) ([`SVG`](evidence/forthbrain-performance-progression.svg)).  
Independent recalculation: [`tools/recalc_summary.py`](tools/recalc_summary.py) → [`evidence/performance-summary.json`](evidence/performance-summary.json).

### Qwen3.8-27B Whole-Model 3-Rep Rotated Medians [min–max] *(OrbStack contention active on most reps)*

| Workload | Engine | Prefill tok/s | Decode tok/s | GPU exec (ms) | GPU cmds |
|---|---|---:|---:|---:|---:|
| `w3_short` (55t) | `fb-cpu-r002` (`B=8`) | 16.84 [11.87–19.79] | 2.92 [2.87–3.93] | 0.0 | 0 |
| `w3_short` (55t) | `fb-metal-r002-b16-f1` | 8.70 [8.38–9.10] | 4.37 [3.15–4.60] | 7,501.5 | 12,240 |
| `w3_short` (55t) | `fb-metal-r002-b16-opt` | 14.44 [8.65–21.30] | 4.31 [2.39–4.97] | 5,192.8 | 12,240 |
| `w3_short` (55t) | **`fb-metal-r002-b32-opt`** | **16.15 [9.89–18.41]** | **4.39 [2.38–4.46]** | **5,045.0** | **11,760** |
| `card185` (166t) | `fb-cpu-r002` (`B=8`) | 9.84 [8.92–17.14] | 2.98 [2.84–3.82] | 0.0 | 0 |
| `card185` (166t) | `fb-metal-r002-b16-f1` | 8.76 [8.55–9.80] | 4.23 [3.13–4.73] | 14,715.2 | 13,920 |
| `card185` (166t) | `fb-metal-r002-b16-opt` | 14.33 [8.02–19.70] | 4.30 [0.67–4.67] | 8,229.5 | 13,920 |
| `card185` (166t) | **`fb-metal-r002-b32-opt`** | **16.54 [15.19–19.43]** | **4.39 [4.25–4.60]** | **7,138.8** | **12,720** |
| `long512` (547t) | `fb-cpu-r002` (`B=8`) | 10.36 [8.99–13.13] | 3.02 [2.30–3.81] | 0.0 | 0 |
| `long512` (547t) | `fb-metal-r002-b16-f1` | 8.25 [6.25–8.62] | 3.99 [2.30–4.07] | 40,976.1 | 19,680 |
| `long512` (547t) | `fb-metal-r002-b16-opt` | 13.70 [7.97–17.95] | 4.09 [2.50–4.47] | 16,612.2 | 19,680 |
| `long512` (547t) | **`fb-metal-r002-b32-opt`** | **15.56 [14.60–16.29]** | **4.15 [4.04–4.16]** | **15,215.5** | **15,600** |
| `long1200` (1,352t, 2r) | `fb-cpu-r002` (`B=8`) | 8.51 [8.36–8.66] | 2.83 [2.46–3.19] | 0.0 | 0 |
| `long1200` (1,352t, 2r) | `fb-metal-r002-b16-f1` | 7.38 [7.16–7.59] | 3.42 [3.23–3.61] | 99,537.4 | 24,000 |
| `long1200` (1,352t, 2r) | `fb-metal-r002-b16-opt` | 11.24 [10.05–12.42] | 3.53 [3.18–3.88] | 44,269.2 | 24,000 |
| `long1200` (1,352t, 2r) | **`fb-metal-r002-b32-opt`** | **12.78 [11.31–14.26]** | **3.37 [3.16–3.58]** | **33,232.7** | **13,920** |

*Historical context only (separate uncontended R003.E campaign, full-GPU `llama.cpp` Metal):* `110.38 / 141.69 / 184.09 tok/s` prefill and `11.00 / 11.07 / 11.02 tok/s` decode (`5.2×–11.8×` faster prefill vs our hybrid tiled `opt`; `2.2×–2.7×` faster decode).

## Supporting Reports

- [`KERNEL-DESIGN.md`](KERNEL-DESIGN.md) — 2D register tile design, alignment/overflow invariants, `sgmm_f32_exp` analysis.
- [`CANDIDATE-DISPOSITIONS.md`](CANDIDATE-DISPOSITIONS.md) — all 12 GPU candidates (Round-1 & Round-2), GFLOP/s, dispositions.
- [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md) — fixed gates, 244/244 byte-eq whole-model matrix, `sgmm_exp` failure.
- [`BATCH-QUALIFICATION.md`](BATCH-QUALIFICATION.md) — `B = 1..32` qualification and why `B = 64/128` are deferred.
- [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md) — exact workloads, OrbStack contention disclosure, RSS caveat.
- [`PROFILE-ANALYSIS.md`](PROFILE-ANALYSIS.md) — hardware counter breakdown (`65.30 → 19.45 ms/tok` prefill), next step.
- [`evidence/memory-ownership.json`](evidence/memory-ownership.json) — `copied=0 B`, `mtl_alloc=29.307 GiB` for both `B=16` and `B=32`.
- [`evidence/focused-regressions.json`](evidence/focused-regressions.json) — 16/16 focused regressions (incl. CPU-only startup without Metal dylib).
- [`evidence/archive-integrity.json`](evidence/archive-integrity.json) — 3,560/3,560 historical files unchanged vs `32e6b9d`.
