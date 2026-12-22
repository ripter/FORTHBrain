# FORTHBrain R003.F.4B — GPU-Resident Residuals, RMSNorm and Layer Connections

**Target hardware:** Apple M3 Max, 128 GB unified memory (`arm64`, macOS)
**Starting `main` commit:** `c5291795f31617a0e0fc44b17c94a7c52b59dcb0`
**Branch:** `feature/metal-residual-rmsnorm`
**Models evaluated (read-only GGUF):** `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` and `Qwen3.8-27B-UD-Q8_K_XL.gguf`

---

## 1. Executive Summary

R003.F.4B extends FORTHBrain's Forth-controlled GPU execution graph (`gx-ctx`) across residual additions, strict RMSNorm, inter-block layer transitions, and the final `output_norm -> output.weight` head while preserving 100% bit-exact parity with incumbent CPU R002 / R003.F.3B / R003.F.4A outputs and full programmable activation observation/intervention.

- **Strict GPU Residual Addition (`vec_add_f32_exact`):** Qualified (`26/26` unit suites, `0` bit diffs under `MTL_DEBUG_LAYER=1`). Empirical hardware probing (`vec_add_f32_hw_probe`) proved Apple M3 Max Metal FP32 addition flushes subnormal inputs/outputs to zero (DAZ/FTZ), so `vec_add_f32_exact` pairs a normal-finite fast path (`14–20 µs`) with exact IEEE-754 RNE `sd_add_ieee` fallback.
- **Strict GPU RMSNorm (`rmsnorm_f32_exact`):** **Succeeded.** Qualified (`42/42` unit suites, `0` bit diffs under `MTL_DEBUG_LAYER=1`, including an exact opposite-rounding left-to-right vs. parallel reduction killer trap). Uses a 3-stage certified cascade (256 threads/row): Stage 1 parallel DD + 2-step DD `rsqrt` Newton + 6-FMA DD Pass 2 (`12.8 µs` on 0.8B, `23.2 µs` on 27B) -> Stage 2 parallel positive-only `Sd` + tight halfway-tie certificate (`~84 µs`) -> Stage 3 exact left-to-right binary64 `Sd` fallback (`~1.12 ms`, rare at `B=1`).
- **Exact Synchronization Floor Reached:**
  - **Qwen3.8-27B `bf16=auto`:** `241 (g0) -> 177 (g1) ->` **`65 (g2)`** blocking waits/token (**`−112` waits/tok, `−63.3%` vs R003.F.4A; `−73.0%` vs R003.F.3B**).
  - **Qwen3.8-27B `bf16=strict` (`grp=1`):** `257 (g0) -> 193 (g1) ->` **`65 (g2)`** blocking waits/token (**`−128` waits/tok, `−66.3%` vs R003.F.4A** — matching the R003.F.4A handoff's 128-wait hypothesis to the exact single wait).
  - **Qwen3.5-0.8B `auto`:** `68 (g0) -> 49 (g1) ->` **`27 (g2)`** blocking waits/token (**`−22` waits/tok, `−44.9%` vs R003.F.4A; `−60.3%` vs R003.F.3B**).
- **True Sync Overhead & Transfers:** On 27B `decode16_net`, true synchronization overhead fell **`−52.1%`** (`688.4 -> 329.8 ms` in `auto`) and **`−60.4%`** (`707.2 -> 280.3 ms` in `strict`); intermediate downloads fell **`−33.5%` vs 4A (`−71.3%` vs 3B)** and uploads fell **`−20.7%` vs 4A (`−28.6%` vs 3B)**.
- **Whole-Model Performance:**
  - **27B Decode (`auto`, 47 committed steps):** Improved across **all four workloads** — breaking **`6.0 tok/s`** on `w3_short` (`5.55 ->` **`6.06 tok/s`**, **`+9.2%`** vs 4A, **`+49.6%`** vs CPU R002), `card185` (`5.42 ->` **`5.89 tok/s`**, **`+8.7%`**), `long512` (`5.11 ->` **`5.50 tok/s`**, **`+7.6%`**), and `long1200` (`4.42 ->` **`4.64 tok/s`**, **`+5.0%`**). `27B strict` decode improved **`+8.9%` to `+9.9%`** vs `strict g1`.
  - **0.8B Metal Decode:** Improved **`+11.1%` to `+11.9%`** vs 4A (`43.77–49.96 tok/s` vs `39.40–44.64 tok/s`).
  - **Honest `B=32` Prefill Tradeoff:** On 27B `B=32` prefill, strict left-to-right binary64 RMSNorm exhibits a `1 - (1 - p)^32` straggler penalty on Apple GPUs lacking native FP64 (`+656 ms` GPU time on `card185` vs `−346 ms` sync+CPU savings), trading `−2.7%` to `−4.2%` prefill throughput (`26.14 -> 25.04 tok/s` on `card185`) while still delivering faster end-to-end total request duration on `w3_short` (`10.59 -> 9.95 s`, `−6.0%`) and `card185` (`15.01 -> 14.61 s`, `−2.7%`).
- **Numerical, Multi-Tap & Lifecycle Integrity:** `0 / 248,320` FP32 logit diffs across all `17` (0.8B) + `22` (27B) whole-model cases; `16 / 16` multi-tap observation/intervention checks passed (`0` element diffs, `0` logit diffs, exact `+1/+0` sync waits, legacy `q35-ffn-act-hook` & `q35m-layer-hook` non-bypass, signature invalidation); `10 / 10` lifecycle & fault-injection phases passed under `MTL_DEBUG_LAYER=1`; `14 / 14` focused regression suites passed; `0` historical archive diffs.

---

## 2. Architecture & Newly Connected GPU Chains

![Newly Connected GPU-Resident Operation Chains](evidence/diagram1-connected-gpu-chains.png)

Forth retains full ownership of scheduling, hazard tracking, numerical contracts, and hooks via five portable no-op-default `Defer` hooks in `src/batch-config.fs` (`op-layer-pre`, `op-layer-post`, `op-final-norm`, `op-final-logits`, `op-graph-flush`, recorded in `/q35m-sig` = `48` xt pairs). Objective-C (`metal/bridge.m`) remains thin interop with zero graph logic.

- **Connected Chain (`MT-GRAPH-LAYER`, `FORTHBRAIN_METAL_GRAPH=2`, default):**
  `attn_output/ssm_out -> vec_add_f32_exact (res1) -> rmsnorm_f32_exact (post_attention_norm) -> quant_q8 -> (ffn_up, ffn_gate) -> silu_mul -> quant_q8 -> ffn_down -> vec_add_f32_exact (res2) -> [DEFERRED OPEN] -> next layer rmsnorm_f32_exact (attn_norm) -> [quant_q8] -> pre-projections -> SINGLE SYNC`.
- **Final Output Chain (27B):** After `blk.63` `res2`, the deferred buffer appends `rmsnorm_f32_exact (output_norm, offset (B-1)*d*4)` -> `bf16_a6_strict_dd_cert_s8 (output.weight)` -> **SINGLE FINAL SYNC**.
- **Backward Compatibility:** `FORTHBRAIN_METAL_GRAPH=1` (`metal-use-graph-ffn` / `metal-use-graph-on`) selects the exact R003.F.4A FFN-only graph; `FORTHBRAIN_METAL_GRAPH=0` (`metal-use-graph-off`) selects the R003.F.3B non-graph baseline.
- **Per-Context Arena (`gx-ctx`, 16 slots):** `14.34 MiB` (`15.04 MB`) on 27B at `B=32` (`1.37 MiB` at `B=1` decode only), `4.38 MiB` (`4.60 MB`) on 0.8B at `B=32`, with `copied_bytes = 0` (zero-copy mmap weights).

Detailed design: [`OPERATION-INVENTORY.md`](OPERATION-INVENTORY.md), [`RESIDUAL-KERNEL-DESIGN.md`](RESIDUAL-KERNEL-DESIGN.md), [`RMSNORM-NUMERICAL-ANALYSIS.md`](RMSNORM-NUMERICAL-ANALYSIS.md), [`EXECUTION-GRAPH-INTEGRATION.md`](EXECUTION-GRAPH-INTEGRATION.md).

---

## 3. Synchronization & Intermediate Transfer Reduction (Milestone 6)

![Blocking Waits and True Sync Reduction](evidence/diagram2-blocking-waits-reduction.png)
![Intermediate Buffer Transfer Reduction](evidence/diagram3-transfer-reduction.png)

All figures below are recalculated directly from raw `evidence/profile-*.log` (`card185` `166t` prefill and `decode16_net` 16-step decode, `eff_b=32`, profiler invariance verified `compat=1`, `eff_b=32`, `logit_diffs=0`):

| Configuration & Phase | Waits (`g0 -> g1 -> g2`) | True Sync (`ms`, `g0 -> g1 -> g2`) | GPU Active (`ms`, `g1 -> g2`) | Uploads (`MB`, `g0 -> g1 -> g2`) | Downloads (`MB`, `g0 -> g1 -> g2`) |
|---|---:|---:|---:|---:|---:|
| **27B `auto` decode (16 tok)** | `3,856 -> 2,832 ->` **`1,040`** (`65/t`) | `909.7 -> 688.4 ->` **`329.8`** (`−52.1%` vs 4A) | `1,499.2 -> 1,698.1` | `35.70 -> 32.16 ->` **`25.49`** | `251.07 -> 108.46 ->` **`72.09`** (`−33.5%` vs 4A) |
| **27B `strict` decode (16 tok)** | `4,112 -> 3,088 ->` **`1,040`** (`65/t`) | `918.1 -> 707.2 ->` **`280.3`** (`−60.4%` vs 4A) | `1,983.5 -> 2,184.4` | `40.94 -> 37.40 ->` **`25.49`** | `265.75 -> 123.14 ->` **`81.53`** (`−33.8%` vs 4A) |
| **27B `auto` prefill (`166t`)** | `1,521 -> 1,137 ->` **`390`** (`65/chunk`) | `588.2 -> 486.2 ->` **`269.8`** (`−44.5%` vs 4A) | `4,151.2 -> 4,807.7` | `419.44 -> 382.73 ->` **`264.50`** | `2,566.77 -> 1,087.23 ->` **`709.77`** (`−34.7%` vs 4A) |
| **0.8B `auto` decode (16 tok)** | `1,088 -> 784 ->` **`432`** (`27/t`) | `218.5 -> 153.2 ->` **`112.5`** (`−26.6%` vs 4A) | `58.2 -> 61.1` | `2.12 -> 1.87 ->` **`1.87`** | `18.51 -> 9.80 -> 10.06` |

Full breakdown & diagnosis of the 27B `B=32` prefill RMSNorm Stage-3 straggler effect: [`PROFILE-ANALYSIS.md`](PROFILE-ANALYSIS.md).

---

## 4. Whole-Model Performance (Milestone 7)

![Updated Prompt-Processing and Generation Performance](evidence/diagram4-performance-comparison.png)

All numbers independently recalculated from raw `evidence/bench-*.log` via `tools/recalc_summary.py` (`evidence/performance-summary.json`). Context capacity `4096`, `B=32`, greedy, `47` committed decode steps, `3` rotated sequential reps (`2` reps for `long1200`), 100% token-for-token agreement across all engines & reps.

### 4.1 Qwen3.8-27B (`nw=10`, Prefill / Decode tok/s Medians)

| Prompt | CPU R002 | Metal `g0` (3B) | Metal `g1` (4A) | Metal `g2` (4B `auto`) | Decode `g2` vs `g1` | Total Time `g1 -> g2` | Metal `strict g1 -> g2` (decode) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **55t (`w3_short`)** | `16.82 / 4.05` | `25.36 / 5.26` | `26.01 / 5.55` | **`25.00 / 6.06`** | **`+9.2%`** (`+49.6%` vs CPU) | `10.59s ->` **`9.95s`** (`−6.0%`) | `5.33 ->` **`5.86`** (`+9.9%`) |
| **166t (`card185`)** | `16.76 / 4.03` | `25.20 / 5.05` | `26.14 / 5.42` | **`25.04 / 5.89`** | **`+8.7%`** (`+46.2%` vs CPU) | `15.01s ->` **`14.61s`** (`−2.7%`) | `5.27 ->` **`5.78`** (`+9.7%`) |
| **547t (`long512`)** | `15.42 / 3.86` | `22.67 / 4.78` | `23.50 / 5.11` | **`22.69 / 5.50`** | **`+7.6%`** (`+42.5%` vs CPU) | `32.47s -> 32.63s` (`+0.5%`) | `4.96 ->` **`5.40`** (`+8.9%`) |
| **1,352t (`long1200`)** | `14.27 / 3.47` | `18.24 / 4.15` | `18.51 / 4.42` | **`18.01 / 4.64`** | **`+5.0%`** (`+33.7%` vs CPU) | `83.71s -> 85.23s` (`+1.8%`) | `— ->` **`4.47`** |

- **Cold vs. Warm (`27B card185 metal_auto_g2`):** Cold (`B4B_WARMUP=0`): `17.95 / 5.87 tok/s`; Warm (`B4B_WARMUP=1`): `25.00 / 5.87 tok/s` (matches R003.F.4A's cold-start queue-delay hysteresis finding; decode is unaffected).
- **Genuine 3-Turn Incremental Continuation (`27B`, `evidence/incremental-27b.json`):** `100%` token-for-token identical across `g0`, `g1`, `g2`, and `fresh_t3` (`all_pass=True`). Turn 3 (`209t`, `196` reused, `13` new, `15` decode): `g2` prefill `720.8 ms` (`11.6×` faster than `fresh_t3`'s `8,352.6 ms`), decode `2,577.8 ms` (`5.82 tok/s`, `+6.9%` vs `g1`'s `2,755.1 ms`, `+14.5%` vs `g0`'s `2,952.1 ms`), waits `1,040` vs `2,832` (`g1`) / `3,856` (`g0`).
- **Memory Ownership (`27B card185`):** Whole-process CPU-faulted peak RSS (`/usr/bin/time -l`, excluding GPU-only zero-copy weight pages): CPU R002 `28,396.8 MiB`; Metal `auto g2` `2,495.5 MiB` (+ `28.5 GiB` zero-copy mmap weight mapping + `14.34 MiB` `gx-ctx` GPU arena, `copied_bytes = 0`); Metal `strict g2` `254.5 MiB` CPU RSS (because all 49 BF16 projections also read zero-copy on GPU).

### 4.2 Qwen3.5-0.8B (`nw=8`, Prefill / Decode tok/s Medians)

| Prompt | CPU R002 | Metal `g0` (3B) | Metal `g1` (4A) | Metal `g2` (4B `auto`) | Decode `g2` vs `g1` | Total Time `g1 -> g2` | Peak RSS (`g2` / CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **55t (`w3_short`)** | `273.48 / 77.46` | `234.16 / 39.42` | `245.01 / 44.64` | **`238.62 / 49.96`** | **`+11.9%`** (`+26.7%` vs 3B) | `1.28s ->` **`1.17s`** (`−8.3%`) | `845.1 / 1,192.6 MiB` |
| **166t (`card185`)** | `261.81 / 75.21` | `225.07 / 37.04` | `235.01 / 41.97` | **`227.63 / 46.77`** | **`+11.4%`** (`+26.3%` vs 3B) | `1.83s ->` **`1.74s`** (`−5.1%`) | `847.8 / 1,195.2 MiB` |
| **547t (`long512`)** | `225.94 / 68.82` | `196.80 / 34.37` | `203.16 / 39.40` | **`199.91 / 43.77`** | **`+11.1%`** (`+27.4%` vs 3B) | `3.89s ->` **`3.81s`** (`−2.1%`) | `857.1 / 1,203.8 MiB` |

- **Cold vs. Warm (`0.8B card185 metal_auto_g2`):** Cold: `195.30 / 46.44 tok/s`; Warm: `226.83 / 46.87 tok/s`. Note: on small 0.8B, native CPU R002 remains faster overall because 18 F16 `ssm_out`, 5 F16 FFN blocks, and F16 tied head remain CPU-resident and Metal dispatch overhead exceeds GPU compute savings for small matrices.

*(Historical context only, not re-run: R003.E measured llama.cpp Metal on 27B at `~128 / 10.8 tok/s` with full GPU attention/DeltaNet/KV and relaxed GPU arithmetic.)*

---

## 5. Remaining CPU-Resident Operations

![Remaining CPU-Resident Operations](evidence/diagram5-remaining-cpu-ops.png)

All 64 interior blocking waits on 27B are now solely due to CPU DeltaNet/Conv1D (`48` linear layers) and CPU Attention/RoPE/KV (`16` full layers), plus `1` final host sampler wait. See [`R003F4C-HANDOFF.md`](R003F4C-HANDOFF.md) for the recommended R003.F.4C GPU DeltaNet/Conv1D plan.

---

## 6. Qualification, Regressions & Reproduction Commands

- **Numerical qualification:** [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md) — `26/26` residual suites, `42/42` RMSNorm suites, `17/17` (0.8B) + `22/22` (27B) whole-model cases (`0 / 248,320` diffs).
- **Activation observation & intervention:** [`ACTIVATION-INTERVENTION.md`](ACTIVATION-INTERVENTION.md) — `16/16` taps across 0.8B & 27B (`0` activation diffs, `0` logit diffs, legacy hook non-bypass, signature invalidation).
- **Lifecycle & fault injection (`MTL_DEBUG_LAYER=1`):** `10/10` cases passed (`evidence/lifecycle-r003f4b.json`, `mtl_validation_error=False`).
- **Focused regressions:** `14/14` suites passed (`evidence/focused-regressions.json`), including durable `tests/test_metal_residual_rmsnorm_r003f4b.py`, `tests/test_metal_exec_graph_r003f4a.py`, and `tests/test_portable_startup_011a.py`.
- **Archive integrity:** `0` modified or untracked files across all historical `experiments/*` directories vs `c5291795f31617a0e0fc44b17c94a7c52b59dcb0` (`evidence/archive-integrity.json`).

### Reproduction Commands

```sh
# Build Metal library & run interactive chat (defaults to R003.F.4B graph=2)
make metal-build
make metal-chat MODEL=~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
# Select R003.F.4A FFN-only graph or R003.F.3B non-graph baseline:
make metal-chat MODEL=~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf METAL_GRAPH=1
make metal-chat MODEL=~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf METAL_GRAPH=0

# Kernel unit qualification (under Metal API Validation)
MTL_DEBUG_LAYER=1 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4b-metal-residual-rmsnorm/forth/qualify-residual.fs
MTL_DEBUG_LAYER=1 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build \
  ~/local/gforth-1.0.2/bin/gforth-fast experiments/r003f4b-metal-residual-rmsnorm/forth/qualify-rmsnorm.fs

# Multi-tap observation/intervention, whole-model numerical, lifecycle, profiling, benchmarks & regressions
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_act_intervention.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/verify_numerical_r003f4b.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_lifecycle_r003f4b.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_profile_r003f4b.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_benchmarks_r003f4b.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_incremental_r003f4b.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/recalc_summary.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/generate_diagrams.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_focused_regressions.py
python3 experiments/r003f4b-metal-residual-rmsnorm/tools/verify_archive_integrity.py
```
