# FORTHBrain R003.F.3B — Metal BF16 Projection Research and Integration

## Executive Summary

1. **How to try the resulting implementation** (inside `~/dev/FORTHBrain-public` after building `make metal-r003f3b` or `make metal`):
   - Default qualified strict parity (`auto`: GPU `a6_cert` for `output.weight` and `attn_q B >= 16`; CPU R002 elsewhere):
     `FORTHBRAIN_CONFIG=3 FORTHBRAIN_METAL_BF16=auto FORTHBRAIN_METAL_BF16_GROUP=1 gforth-fast forth/chat.fs`
   - Alternative strict modes (all `TIER-FUSED2`, bit-exact vs CPU):
     - `FORTHBRAIN_METAL_BF16=output` (GPU `output.weight` only)
     - `FORTHBRAIN_METAL_BF16=strict` (all 49 BF16 projections on GPU; `311 MiB` CPU RSS vs `4,977 MiB` with `off`)
     - `FORTHBRAIN_METAL_BF16=off` (exact R003.F.2 CPU BF16 fallback)
     - `FORTHBRAIN_METAL_BF16_GROUP=0` (disable BF16 Q/K/V command-buffer grouping)
   - Unqualified research-only modes (`TIER-EXPERIMENTAL`, `batch_capable=0`, `reuse_qualified=no`):
     `FORTHBRAIN_METAL_BF16=dd_exp` or `FORTHBRAIN_METAL_BF16=f32_exp`
   - OpenAI-compatible server and CLI: both honor `FORTHBRAIN_METAL_BF16` and `FORTHBRAIN_METAL_BF16_GROUP` (verified in `evidence/cli-smoke.log` and `evidence/server-smoke.json`).
   - Run durable tests: `python3 -m unittest tests/test_metal_bf16_r003f3b.py -v` and `gforth-fast tests/metal-bf16-r003f3b.fs`.

2. **Is strict BF16 Metal execution competitive with native CPU?**
   **Yes — decisively on `output.weight` and `attn_q` prefill, via Certified-EFT double-single (`bf16_a6_strict_dd_cert_s8` / `_b4`) with exact integer fallback on only `0.59%–0.80%` of real 27B rows.**
   - Pure integer binary64 emulation loses badly (`a0`: `75.367 ms`, `a5`: `57.315 ms` vs CPU R002 `nw=10` `20.752 ms` on `output.weight`).
   - **Certified-EFT `a6_cert_s8`** beats CPU R002 by **2.15×** on `output.weight` (`248,320×5,120`, `B=1`): **`9.649 ms` (`263.5 GB/s`)** vs `20.752 ms` (`122.5 GB/s`), only **1.41×** slower than the raw FP32 ceiling (`6.829 ms`, `372.4 GB/s`).
   - **`a6_cert_s8_b4`** beats CPU R002 by **1.15×–1.23×** on `attn_q` (`12,288×5,120`): `7.416 ms` vs `8.509 ms` at `B=16`, `13.721 ms` vs `16.882 ms` at `B=32`.
   - CPU R002 remains faster on small `attn_k/v` (`1,024×5,120`, `0.160 ms` vs `0.708 ms` at `B=1`), which is why `auto` retains CPU R002 there.
   - Whole-model profiling also revealed a major secondary benefit: running `output.weight` on Metal eliminates a **+54–66% Q8_0 GPU slowdown** caused by interleaving 10-core CPU BF16 bursts with Metal command buffers (`decode16` Q8_0 dropped from `1,425.7 ms` with `bf16=off` to `924.6 ms` with `auto` and `856.2 ms` with `strict`).

3. **Actual before/after prompt-processing throughput (Qwen3.8-27B, tokens/sec)** — fresh 3-rep rotated sequential medians (`long1200`: 2 reps), quiet host; historical snapshots clearly separated:

   | Workload | Hist. R003.E | Hist. R003.F.1 | Hist. R003.F.2 | Fresh CPU R002 | Fresh F2 (`bf16=off`) | **Fresh `auto` (default)** | Fresh `output` | Fresh `strict` (`grp=1`) |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `w3_short` (55t) | 10.25* | 10.98* | 21.30* | 18.11 | 23.39 | **25.73** (+10.0% vs F2) | 23.84 | 25.60 |
   | `card185` (166t) | — | — | — | 16.81 | 23.52 | **25.45** (+8.2% vs F2) | 23.57 | 25.37 |
   | `long512` (547t) | — | — | — | 15.88 | 17.57 | 19.14 | **21.24** [16.80–21.27] | 18.94 |
   | `long1200` (1,352t) | — | — | — | 14.02 | **17.10** | 9.95 | 13.81 [10.74–16.88] | 9.62 |

   *\*Historical separate campaigns; not directly comparable without accounting for prior OrbStack contention.*

4. **Actual before/after generation throughput (Qwen3.8-27B, 47 committed decode steps, tokens/sec)**:

   | Workload | Hist. R003.E | Hist. R003.F.1 | Hist. R003.F.2 | Fresh CPU R002 | Fresh F2 (`bf16=off`) | **Fresh `auto` (default)** | Fresh `output` | Fresh `strict` (`grp=1`) |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | `w3_short` (55t) | 3.86* | 5.05* | 4.97* | 4.07 | 3.54 | **5.46** (+54.2% vs F2, +34.2% vs CPU) | 5.41 | 5.27 |
   | `card185` (166t) | — | — | — | 4.01 | 3.36 | **5.05** (+50.3% vs F2, +25.9% vs CPU) | 5.03 | **5.16** |
   | `long512` (547t) | — | — | — | 3.84 | 2.21 | 2.15 | **4.67** [2.14–4.68] | 3.22 |
   | `long1200` (1,352t) | — | — | — | **3.45** | 2.80 | 2.02 | 2.99 [2.02–3.97] | 1.68 |

   - **Conditional R003.F.3A projection check**: On `w3_short`, `auto` achieved **5.46 decode tok/s** (range `5.45–5.49`), right inside the projected **5.46–5.56 decode tok/s** window under strict `TIER-FUSED2`! Prefill reached **25.73 tok/s** (short of the 29–35 tok/s projection) because strict BF16 `attn_q` still runs scalar Certified-EFT and synchronous CPU/GPU command boundaries remain ~245+ waits/token.
   - **QKV grouping** (`strict grp=1` vs `grp=0`): saved **1,536 command buffers** per 48-token request and improved decode by **+3.7%** on `w3_short` (`5.27` vs `5.08`) and **+4.5%** on `card185` (`5.16` vs `4.94`).
   - **Long-context bimodal DVFS cliff**: On `long512` and `long1200`, all Metal configs show a ~2× bimodal shift consistent with Apple M3 Max GPU clock/power-budget throttling during long un-pipelined synchronous command streams (see `PROFILE-ANALYSIS.md`). CPU R002 showed zero bimodality.
   - **Genuine multi-turn incremental reuse** (`evidence/bench-27b-incremental.json`): All 4 modes (`off`, `auto`, `output`, `strict`) hit `reused_n=213`, `full_replay=0`, `reason=none`, exact 24/24 token match vs fresh replay, and **8.2×–8.6× faster Turn 2 prefill** (`auto`: `1,124.5 ms` vs `9,643.1 ms`).
   - **Qwen3.5-0.8B regression guard** (`0` BF16 tensors, 27/27 runs): `auto` matches `f2` within `<0.6%` across all workloads (`0` token mismatches).

5. **Fresh comparison against `llama.cpp` Metal** (`evidence/llamacpp-comparison-summary.json`):
   - Engine: `/opt/homebrew/bin/llama-server`, **`version: 1.2.0 (build 13368, commit 7b923e60a)`**, AppleClang `21.0.0.21000401`, flags `-ngl 999 -c 4096 -np 1 -t 10 -fa on -ctk f16 -ctv f16 --no-warmup -lv 4` (`-t 8` on 0.8B).
   - Runtime verified: `n_ctx=4096, n_batch=2048, n_ubatch=512, flash_attn=enabled, n_gpu_layers=66/66` (27B) and `25/25` (0.8B). Identical GGUF & raw token IDs; matched 47-step SSE committed decode accounting matches llama-server internal timing to `0.01–0.09 tok/s`.

   | Model / Workload | `llama.cpp` Prefill | `llama.cpp` Decode (int / SSE) | FB `auto` Prefill / Decode | Gap (PF / DC) | Token Match (vs FB) | First Div. |
   |---|---:|---:|---:|---:|---:|---:|
   | 27B `w3_short` (55t) | 124.46 | 12.29 / 12.29 | 25.73 / 5.46 | 4.8× / 2.25× | **48/48** | None |
   | 27B `card185` (166t) | 170.80 | 12.30 / 12.30 | 25.45 / 5.05 | 6.7× / 2.44× | **48/48** | None |
   | 27B `long512` (547t) | 201.84 | 12.27 / 12.27 | 19.14 / 2.15 | 10.5× / 5.71× | 26/48 | pos 21 |
   | 27B `long1200` (1,352t) | 198.28 | 12.22 / 12.22 | 9.95 / 2.02 | 19.9× / 6.05× | **48/48** | None |
   | 0.8B `w3_short` (55t) | 1,793.05 | 188.64 / 188.66 | 204.14 / 32.85 | 8.8× / 5.74× | 11/48 | pos 7 |
   | 0.8B `card185` (166t) | 4,411.02 | 189.00 / 189.05 | 202.48 / 32.45 | 21.8× / 5.83× | **48/48** | None |
   | 0.8B `long512` (547t) | 5,987.50 | 187.52 / 187.56 | 182.13 / 31.01 | 32.9× / 6.05× | **48/48** | None |

   *Historical `llama.cpp` snapshot (`110.38 / 11.00`) is superseded by this fresh uncontended baseline (`124.46–201.84 / 12.22–12.30`).*

6. **Numerical qualification results** (zero historical thresholds weakened):
   - **Projection suite (`MTL_DEBUG_LAYER=1`, `evidence/projection-qual-summary.json`)**: `839/839` rows, `track_a_fail=0, canary_fail=0, repeat_fail=0, stack_fail=0, stride_fail=0, live_bufs=0, live_grps=0, stack_balanced=1`. All 9 Track A kernels passed **720,896 exhaustive BF16 `K=1` outputs**, 25/49-bit cancellation, halfway ties, `±2^60` reduction order, `009I.5B` `3.875`, subnormals, signed zero, overflow, multi-NaN priority, odd/partial `M/K/B=1..32`, and stride `ldy=11`.
   - **New ARM64 hardware discovery fixed**: Direct CPU probing proved ARM64 `fmla.2d` (`FPMulAdd`) returns DefaultNaN `0x7fc00000` on `acc_qnan + Inf*0` / `x_snan + Inf*0`. Fixed in both `sd_fma_fast` and `sd_fma_ref` (eliminated all 26 `pat=9` mismatches).
   - **Whole-model complete 248,320-logit parity**: **11/11 strict 27B configs** (`off`, `auto B=1..32`, `output`, `strict`, `strict_nogroup`, `qkv`) and all 0.8B strict configs achieved **`0/248,320` diffs, `max_abs=0.0`**, matching greedy & seeded tokens, clean `TRANSITIONS` signature invalidation, `overflow_threw=1`, and `live_clean=True`.
   - **Whole-model benchmark token exactness**: **54/54** (`bench-27b`), **10/10** (`long1200`), and **27/27** (`0.8B`) runs matched CPU R002 token-for-token across all 48 generated tokens (`0` mismatches).
   - **Unqualified research evaluations** (`evidence/approx-whole-model-eval.json`): `dd_exp` (`b1_dd_tree`) matched `0/248,320` diffs on `p17`/`p55` (but failed adversarial cancellation/nonfinite tests: `40/64` exact, `max_abs=3.969`, `nfm=163,733`); `f32_exp` diverged on `248,320/248,320` logits (`p17 max_abs=0.434`, argmax matched). `b3_dd_safe_s8` passed `63/64` rows with `0` nonfinite mismatches yet still differed by `3.815e-6` on 49-bit cancellation.
   - **Lifecycle & fault recovery** (`MTL_DEBUG_LAYER=1`): `LIFECYCLE_R003F3B_PASS live_bufs=0 live_grps=0 stack_balanced=1`.

7. **Precision-versus-performance findings**:
   - **On `output.weight` (`B=1` decode)**: Strict `a6` (`9.65 ms`) is only **2.8 ms** slower than the raw FP32 hardware ceiling (`6.83 ms`, `372.4 GB/s`) — relaxing precision here yields minimal end-to-end gain.
   - **On `attn_q` (`B=16..32` prefill)**: Strict `a6_b4` (`7.42–13.72 ms`) cannot use Apple M3 Max's `simdgroup_matrix` units, whereas Track B `b1_dd_tree_b4` hits **`2.65–5.03 ms` (`2.7–2.8×` faster)** and Track C `c2_f32_gemm` / `c3_sgmm_f32` hit **`0.89–1.48 ms` (`8.4–9.9×` faster)**. We also confirmed **`simdgroup_bfloat8x8` (`c4_sgmm_bf16`)** compiles and runs on M3 Max (`0.91–1.50 ms`).
   - Full analysis and proposed opt-in contract tiers (`TIER-METAL-BF16-DD-FAST`, `TIER-METAL-BF16-F32-FAST`) requiring explicit owner decision before adoption are in [`PERFORMANCE-CONTRACT-PROPOSAL.md`](PERFORMANCE-CONTRACT-PROPOSAL.md).

8. **Recommended next milestone**:
   **GPU-resident graph execution (DeltaNet, full attention, RMSNorm, RoPE, elementwise gating, residual adds, and Q8_0 quantization on Metal)** to collapse `~245+` synchronous `waitUntilCompleted` barriers per token down to `~1–2` per token. With `auto` already hitting `5.46 decode tok/s` and `output.weight` at only `4.4%` of strict decode, sync waits + CPU-side non-projection ops now dominate ~80–85% of decode time *and* likely trigger the long-context DVFS throttling cliff. Separately, request an owner decision on whether to authorize an opt-in `TIER-METAL-BF16-DD-FAST` or `TIER-METAL-BF16-F32-FAST` prefill contract for `attn_q`.

---

## Deliverables & Artifact Index

- Reports:
  - [`KERNEL-DESIGN.md`](KERNEL-DESIGN.md)
  - [`PRECISION-TRADEOFFS.md`](PRECISION-TRADEOFFS.md)
  - [`CANDIDATE-DISPOSITIONS.md`](CANDIDATE-DISPOSITIONS.md)
  - [`NUMERICAL-CONTRACT.md`](NUMERICAL-CONTRACT.md)
  - [`BENCHMARK-METHODOLOGY.md`](BENCHMARK-METHODOLOGY.md)
  - [`PROFILE-ANALYSIS.md`](PROFILE-ANALYSIS.md)
  - [`PERFORMANCE-CONTRACT-PROPOSAL.md`](PERFORMANCE-CONTRACT-PROPOSAL.md)
- Charts (SVG + crisp 2× PNG):
  - [`evidence/chart1-forthbrain-vs-llamacpp.png`](evidence/chart1-forthbrain-vs-llamacpp.png) / [`.svg`](evidence/chart1-forthbrain-vs-llamacpp.svg)
  - [`evidence/chart2-metal-progression.png`](evidence/chart2-metal-progression.png) / [`.svg`](evidence/chart2-metal-progression.svg)
  - [`evidence/chart3-bf16-precision-tradeoffs.png`](evidence/chart3-bf16-precision-tradeoffs.png) / [`.svg`](evidence/chart3-bf16-precision-tradeoffs.svg)
  - [`evidence/chart4-time-breakdown.png`](evidence/chart4-time-breakdown.png) / [`.svg`](evidence/chart4-time-breakdown.svg)
- Structured evidence:
  - `evidence/microbench-bf16.json`, `evidence/a6-fallback-stats.json`
  - `evidence/projection-qual-summary.json`, `evidence/numerical-validation-{08b,27b}.json`, `evidence/approx-whole-model-eval.json`
  - `evidence/bench-27b-raw.json`, `evidence/bench-27b-long-raw.json`, `evidence/bench-08b-raw.json`, `evidence/bench-27b-incremental.json`
  - `evidence/profile-27b-r003f3b.json`, `evidence/memory-ownership.json`
  - `evidence/llamacpp-comparison-{raw,summary}.json`
  - `evidence/performance-summary.json`, `evidence/focused-regressions.json`, `evidence/archive-integrity.json`

## Verification, Integrity & Provenance

- **Focused regressions** (`evidence/focused-regressions.json`): **11/11 PASS** (incl. `cpu_portable_no_metal`, `cpu_native_no_metal`, `009I4D`, `009I5A3`, `009I5A5`, `r003f1`, `r003f2`, `r003f3b` Forth & Python).
- **Archive integrity** (`evidence/archive-integrity.json`): **3,808 / 3,808 unchanged, `changed=0`, `pass=True`** vs starting `main`.
- **Memory ownership** (`evidence/memory-ownership.json`): Zero-copy mmap (`copied_bytes=0`, `mapped_bytes=31,458,000,896` on 27B). CPU-faulted `peak_rss` dropped from `28,442 MiB` (CPU) → `4,977 MiB` (`f2`/`off`) → `2,551 MiB` (`auto`/`output`) → **`311 MiB`** (`strict`).
- **Commits** (canonical checkout `~/dev/FORTHBrain-public`, no worktrees, no push/tag/publish/deploy):
  - Starting `main`: `9fc4275e43f5369a61eb615e0f1a36bd42ac8bfe` (R003.F.3A merge)
  - Milestone 1: `6f55810` (branch scaffold, bridge copy, host snapshot)
  - Milestone 2: `b13a255` (18 BF16 Metal kernels, Certified-EFT `a6`, microbenchmarks, fallback stats)
  - Milestone 3: `0424920` (839-row `MTL_DEBUG_LAYER=1` qualification, ARM64 `FPMulAdd` NaN fix)
  - Milestone 4: `4461ce1` (production integration, grouping hook, 100% byte-exact 0.8B/27B qual, CLI/server smoke)
  - Milestone 5: `2319f0e` (27B 54/54, `long1200` 10/10, 0.8B 27/27, genuine incremental reuse, profile, memory ownership)
  - Milestone 6: `0bab66e` (fresh 3-rep `llama.cpp` Metal comparison on 27B & 0.8B)
  - Milestone 7: final docs, charts, regressions, archive integrity, and `--no-ff` merge into local `main` (hash reported in closeout message).
- **Agent model**: Gemini Neon (High). No Claude/Anthropic models, subagents, or local model advisors were used.
- **Wall-clock duration**: ~1h 45m (`20:11Z` → `21:55Z`, 2026-12-21, spanning microbenchmarks, qualification, 54-run 27B + 10-run `long1200` + 27-run 0.8B + incremental + profiler + fresh `llama.cpp` comparison).
- **Expenditure**: Exact billing/token expenditure is not exposed inside the agent runtime environment.

## Limitations & Disclosures

- One unrelated pre-existing owner `grep` process (PID `13205`, ~100% of 1 CPU core) was present throughout and left untouched per policy; OrbStack and `llama-server` were stopped.
- The profiler's `pf-install` wraps `op-matmul-q8_0`, causing `prefill176` inside `profile-27b-r003f3b.json` to run sequentially at `B=1` fallback; whole-model benchmarks do not wrap ops and run at full `eff_b=32`.
- `long512` and `long1200` exhibit bimodal ~2× GPU latency shifts across Metal configs consistent with Apple M3 Max DVFS/power-budget throttling; `auto` stays default because it wins decisively on short/medium prompts (`w3_short`, `card185`) and is bit-exact everywhere, while long-context stability awaits GPU-resident graph execution.
- `run_llamacpp_comparison.py` recorded `version: ""` in JSON because `llama-server --version` writes to stderr; the exact version string (`1.2.0, build 13368, commit 7b923e60a`) was captured directly and is cited here.

## Reproduction Commands

```bash
cd ~/dev/FORTHBrain-public
make metal-r003f3b
python3 experiments/r003f3b-metal-bf16-projections/tools/run_bf16_microbench.py
python3 experiments/r003f3b-metal-bf16-projections/tools/run_bf16_qualification.py
python3 experiments/r003f3b-metal-bf16-projections/tools/verify_numerical_r003f3b.py
python3 experiments/r003f3b-metal-bf16-projections/tools/run_benchmarks.py --suite 27b --reps 3 --max-new 48
python3 experiments/r003f3b-metal-bf16-projections/tools/run_benchmarks.py --suite long --reps 2 --max-new 48
python3 experiments/r003f3b-metal-bf16-projections/tools/run_benchmarks.py --suite 08b --reps 3 --max-new 48
python3 experiments/r003f3b-metal-bf16-projections/tools/run_incremental_bench.py
python3 experiments/r003f3b-metal-bf16-projections/tools/run_profile_r003f3b.py
python3 experiments/r003f3b-metal-bf16-projections/tools/run_llamacpp_comparison.py --reps 3 --max-new 48
python3 experiments/r003f3b-metal-bf16-projections/tools/recalc_summary.py
python3 experiments/r003f3b-metal-bf16-projections/tools/generate_charts.py
python3 experiments/r003f3b-metal-bf16-projections/tools/run_focused_regressions.py
python3 experiments/r003f3b-metal-bf16-projections/tools/verify_archive_integrity.py
```
