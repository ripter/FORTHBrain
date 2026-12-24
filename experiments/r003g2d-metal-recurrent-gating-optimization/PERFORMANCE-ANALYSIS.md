# R003.G.2D — Performance Analysis

All numbers below are recalculated from raw evidence by
`tools/recalc_results.py` into `evidence/performance-analysis.json`. Raw inputs:
`evidence/baseline-isolated.json`, `evidence/isolated.json`,
`evidence/whole-engine-bench.json` (18 primary 27B runs),
`evidence/whole-engine-bench-08b.json` (6 primary 0.8B runs),
`evidence/paired-whole-engine.json` (2 workloads × 5 paired reps),
`evidence/paired-whole-engine-08b.json` (2 workloads × 5 paired reps),
`evidence/kernel-qualification.json`, and the read-only archived R003.G.1/G.2C
evidence used only for the explicitly labeled conditional model.

Host: Apple M3 Max, 40-core GPU, 128 GB unified memory, macOS arm64, shared
with the owner's `llama-server` (preserved untouched; see host snapshots in the
JSON and raw logs). Timing sessions ran alone among assignment jobs, but host
contention from the owner service varied strongly across sessions. Therefore
same-process paired ratios are the primary attribution evidence; fresh
unpaired absolute throughput is reported separately and is not compared
against a favorable historical session as if matched.

## 1. Isolated recurrent kernels (paired A/B, real activation shapes)

`tools/run_isolated_bench.py`: identical input buffers, alternating A/B
synchronous dispatches, GPU `GPUStart/GPUEnd` medians, 0 bit differences on
every row. "Archived" is the read-only R003.G.2C production shader measured by
`tools/baseline_profile.py` (median of 9 reps). "Corrected exact (inc)" and
"Optimized (opt)" are measured in the same paired session.

| Shape | Kernel | Archived µs | Corrected inc µs | Opt µs | Opt vs archived | Opt vs inc | Bit diffs |
|---|---|---:|---:|---:|---:|---:|---:|
| 27B B=1, n_v=48 | gate+decay | 696.5 | 311.4 | **215.2** | **3.24×** | 1.45× | 0 |
| 27B B=8, n_v=48 | gate+decay | — | 316.8 | **214.3** | — | 1.48× | 0 |
| 27B B=32, n_v=48 | gate+decay | 692.9 | 309.6 | **212.8** | **3.26×** | 1.46× | 0 |
| 0.8B B=1, n_v=16 | gate+decay | 700.4 | 303.8 | **261.4** | **2.68×** | 1.16× | 0 |
| 0.8B B=8, n_v=16 | gate+decay | — | 315.4 | **263.3** | — | 1.20× | 0 |
| 0.8B B=32, n_v=16 | gate+decay | 789.6 | 309.1 | **260.9** | **3.03×** | 1.18× | 0 |
| 27B B=1 | sigmoid | 8.7 | 20.9 | 21.7 | 0.40× (slower) | 0.96× | 0 |
| 27B B=32 | sigmoid | 230.2 | 124.3 | **21.6** | **10.67×** | **5.76×** | 0 |
| 0.8B B=1 | sigmoid | 8.5 | 20.6 | 21.6 | 0.39× (slower) | 0.95× | 0 |
| 0.8B B=32 | sigmoid | 9.3 | 121.3 | 21.5 | 0.43× (slower) | **5.64×** | 0 |
| 27B B=1 / B=32 | decay_from_g (tap only) | 234.3 / 230.0 | 89.9 / 88.3 | 89.9 / 88.3 | **2.60×** | 1.00× | 0 |
| 0.8B B=1 / B=32 | decay_from_g (tap only) | 236.1 / 265.4 | 86.1 / 86.9 | 86.1 / 86.9 | **2.74× / 3.05×** | 1.00× | 0 |

Client-visible single-dispatch wait times are also in `evidence/isolated.json`
(e.g. 27B B=1 gate 540.0 → 419.2 µs, including fixed command overhead).

**Sigmoid B=1/B=32 tradeoff disclosed.** The optimized sigmoid removes the
archived `1e-11` fallback straggler that made 27B B=32 take 230 µs; at B=32
it is 5.8× faster than corrected exact and 10.7× faster than archived. At
small B with no straggler it is slightly slower than corrected exact
(20.9→21.7 µs; the archived kernel measured 8.5–8.7 µs at B=1), costing about
0.6 ms/token for 48 layers of 27B decode — small relative to the gate/decay
saving (about 23 ms/token) and included in the whole-engine paired results.
For 0.8B B=32 (512 elements, archived 9.3 µs with no straggler), opt sigmoid
is 21.5 µs per layer (18 layers = +0.22 ms/forward), still far outweighed by
the gate/decay saving; the 0.8B paired result below is positive.

## 2. Device-observed cascade counters

Counters are written by the kernels to the device stats buffer and read at
quiescent boundaries (`evidence/kernel-qualification.json`):

| Fixture | Elements | Fast accepted | Fallback | Guard fallback | Cert fallback |
|---|---:|---:|---:|---:|---:|
| real 27B activations | 41,472 | 41,472 (100 %) | 0 | 0 | 0 |
| real 0.8B activations | 5,184 | 5,184 (100 %) | 0 | 0 | 0 |
| model shapes/batches | 5,696 | 5,696 (100 %) | 0 | 0 | 0 |
| wide/boundary/special | 7,434 | 6,932 (93.2 %) | 502 | 461 | 41 |
| near-FP32-midpoint | 36 | 2 (5.6 %) | 34 | 0 | 34 |
| sigmoid wide/special | 6,296 | 6,198 (98.4 %) | 98 | — | — |

On real whole-engine requests the fallback count is very small but not always
zero, and every fallback executes in-kernel on the GPU (no host round trip):

| 27B primary request (opt) | Gate req elements | Gate fallback | guard / cert | Sigmoid fallback |
|---|---:|---:|---:|---:|
| w3_short (55t) | 235,008 | 4 | 0 / 4 | 11 |
| card185 (166t) | 490,752 | 6 | 1 / 5 | 19 |
| long512 (547t) | 1,368,576 | 24 | 0 / 24 | 44 |

Paired 12-token runs: 5 gate fallbacks over 5 reps (w3_short) and 30 (card185).
Whole-model selector driver: 0 fallback on all 0.8B cases and 1 gate fallback
of 382,464 request elements on 27B `q8_long_g4_p166`; all other 27B cases 0.

## 3. Whole-engine Qwen3.8-27B (graph=4, 48 new tokens)

Model `Qwen3.8-27B-UD-Q8_K_XL.gguf`, 31,457,991,680 B, SHA-256
`af36ecb6…990377` (`evidence/model-identity.log`); batch 32, context 4096,
workers 10, greedy, reuse off, warmup 1, q8opt + optimized vsum + BF16 a7
fixed. Raw logs: `evidence/whole-engine/`.

### 3.1 Primary (fresh process per run, 3 rotated reps) — contended

| Workload | Config | Prefill tok/s median [range] | Decode tok/s median [range] | TTFT ms | E2E s |
|---|---|---:|---:|---:|---:|
| 55t | archived G2C g4_a7 (historical) | 27.95 | 5.32 | 1,969 | 10.80 |
| 55t | fresh corrected inc | 20.64 [16.44–21.44] | 4.10 [2.83–4.14] | 2,665 | 14.03 |
| 55t | fresh opt | 21.71 [21.25–26.97] | 4.12 [4.06–6.39] | 2,534 | 14.00 |
| 166t | archived G2C g4_a7 (historical) | 29.61 | 5.24 | 5,606 | 14.58 |
| 166t | fresh corrected inc | 23.21 [23.19–30.53] | 4.07 [4.03–6.28] | 7,153 | 18.69 |
| 166t | fresh opt | 24.28 [23.07–29.53] | 4.24 [4.07–6.06] | 6,839 | 17.91 |
| 547t | archived G2C g4_a7 (historical) | 29.53 | 4.93 | 18,526 | 28.06 |
| 547t | fresh corrected inc | 24.37 [22.07–29.87] | 4.48 [3.85–5.18] | 22,445 | 33.86 |
| 547t | fresh opt | 23.80 [22.95–26.04] | 3.88 [3.70–4.63] | 22,980 | 33.99 |

**Contamination disclosure.** Fresh primary runs were taken while the owner
`llama-server` was active (host snapshots show 32 GB available estimate,
load 3.8, owner process 44.6 GB RSS; archived R003.G.2C runs were from a less
contended session). Consequently fresh absolute throughput (~4.1 tok/s decode
at 55t) is ~23 % below the historical 5.32 tok/s; inter-repetition ranges are
wide and long512 medians can even reverse. Primary fresh inc-vs-opt
differences are therefore only suggestive (decode +0.4 % / +4.2 % / −13.4 %;
prefill +5.2 % / +4.6 % / −2.3 %), not used for the optimization ratio claim.
All repetitions kept; no outlier deleted.

### 3.2 Paired same-process (adjacent alternating A/B, 5 reps, 12 new tokens)

`forth/bench-paired-driver-rec.fs` binds `g4_arch` (archived R003.G.2C
gate/decay/sigmoid kernels loaded as `*_archived`) versus `g4_recopt` (our
certified opt) in the same process with identical q8/vsum/a7 settings.

| Model / workload | Baseline prefill / decode time (µs) | Opt prefill / decode time (µs) | Prefill time ratio | Decode time ratio | Prefill / decode improvement | Token agreement | Opt gate fallbacks |
|---|---:|---:|---:|---:|---:|---|---:|
| 27B 55t | 1,974,626 / 2,047,791 | 1,903,502 / 1,726,232 | **0.9634** | **0.8396** | **+3.74 % / +18.63 %** | yes | 5 (1/rep) |
| 27B 166t | 6,790,250 / 2,889,543 | 6,509,400 / 2,411,508 | **0.9513** | **0.8336** | **+4.31 % / +19.82 %** | yes | 30 (6/rep) |
| 0.8B 55t | 349,997 / 793,655 | 326,807 / 579,954 | **0.9077** | **0.7309** | **+7.10 % / +36.85 %** | yes | 0 |
| 0.8B 166t | 810,107 / 579,312 | 740,703 / 451,746 | **0.9142** | **0.7798** | **+9.37 % / +28.24 %** | yes | 5 (1/rep) |

All paired checks pass (`token_agreement`, `selector_effective`,
`fallbacks_reported`); prefill+decode time ratio medians are
0.9007/0.9144 (27B) and 0.7958/0.8596 (0.8B) E2E proxy. The paired ratios
demonstrate the optimization effect on 27B at 55 and 166 tokens: **+18.6 % /
+19.8 % decode and +3.7 % / +4.3 % prefill** against the archived R003.G.2C
gating kernels, with identical output tokens. Long512 was not run in paired
mode; the conditional model and primary medians do not support a robust
long512 ratio claim under this contention.

The bounded 0.8B primary run (`evidence/whole-engine-bench-08b.json`) had
medians 197.3→128.0 prefill and 20.03→10.71 decode tok/s with very wide
ranges (prefill 117–202 vs 118–228; decode 9.05–20.54 vs 9.64–14.88). It was
dominated by host contention and is retained as raw evidence only; the paired
0.8B A/B above is the attribution check.

### 3.3 Wait/topology/counter invariants (27B primary opt)

| Workload | `sync_waits` | KV upload/download bytes | `copied_b` / `mapped_b` | Effective selectors |
|---|---:|---:|---|---|
| 55t | 49 (= prefill chunks + 47 decode steps) | 0 / 0 | 0 / 31,458,000,896 | q8opt, vsum optimized, bf16 a7, rec opt |
| 166t | 53 | 0 / 0 | 0 / 31,458,000,896 | same |
| 547t | 65 | 0 / 0 | 0 / 31,458,000,896 | same |

One blocking wait per graph=4 forward is unchanged (the gating kernels add no
host sync or round trip); recorded opt-gate call counters are 2,448 / 2,640 /
3,216 for the three primary opt requests (including warmup forwards), and host
fallback counters are 0 in all measured runs. Raw repetition fields are in
`evidence/whole-engine-bench.json`.

## 4. Conditional modeled projection and updated bottlenecks

This projection is explicitly **modeled, not measured**: archived R003.G.1/G.2C
card185 KPROF dispatch counts × isolated kernel medians, recalculated with
the measured isolated opt gate/sigmoid times and unchanged archived SiLU time.
Baseline is the immediate R003.G.2C production model (`ms_after_policy`,
which already includes BF16 a7). Formula:
`speedup = 1 / ((1 - s) + s / r)` where `s = 18.6736 %` (decode) or
`4.498 %` (prefill) is the affected recurrent-gating share before R003.G.2D
and `r = 0.34174` (decode) / `0.28515` (prefill) is the measured row change.

| Phase | Gating modeled ms before → after | G2C modeled total ms → after | Conditional speedup vs G2C | Cumulative vs pre-G2C model |
|---|---:|---:|---:|---:|
| decode (B=1) | 1,607.78 → **549.44** (row 0.342) | 8,609.86 → **7,551.53** | **1.140× (+14.0 %)** | 9,320.62 → 7,551.53 = **1.234× (+23.4 %)** |
| prefill (B=32) | 268.21 → **76.48** (row 0.285) | 5,962.85 → **5,771.13** | **1.033× (+3.3 %)** | 6,605.44 → 5,771.13 = **1.145× (+14.5 %)** |

The paired whole-engine 27B decode ratios (+18.6 % / +19.8 %) are at least as
large as the +14.0 % model-only decode estimate while prefill (+3.7 % / +4.3 %)
matches the +3.3 % model estimate; no claim is merged across phases or
sessions. Updated modeled card185 decode shares (`evidence/performance-analysis.json`,
`updated_profile_model`; `chart-d-remaining-bottlenecks.png/svg`):

| Category | Before R003.G.2D | After R003.G.2D |
|---|---:|---:|
| Strict Q8_0 projections (GEMV) | 38.95 % | **44.41 %** |
| Recurrent gating/decay/sigmoid (optimized) | 18.67 % | **7.28 %** |
| BF16 Q/K/V projections | 8.62 % | **9.82 %** |
| DeltaNet state update | 7.35 % | **8.38 %** |
| Conv1D + history commit | 6.97 % | **7.94 %** |
| BF16 output projection | 4.80 % | **5.47 %** |
| Attention softmax (grows with context) | 3.26 % | **3.71 %** |
| DeltaNet output projection | 2.78 % | **3.17 %** |
| Shared RMSNorm | 1.69 % | **1.93 %** |

Prefill modeled shares after R003.G.2D: Q8_0 47.84 %, BF16 Q/K/V 14.30 %,
RMSNorm 12.89 %, DeltaNet state 10.40 %, Conv1D 6.10 %, DeltaNet output
projection 3.42 %, recurrent gating 1.33 %. The remaining top decode
bottlenecks are therefore strict Q8_0 GEMV (~44 %), BF16 Q/K/V (~10 %),
DeltaNet state update (~8.4 %) and Conv1D (~7.9 %); recurrent gating drops
from second to fifth. Details and reuse opportunities are in
`R003G2E-HANDOFF.md`.

## 5. What is not claimed

* No fresh llama.cpp run; R003.G.1 comparison numbers are historical context
  only and are not mixed into the tables above.
* The conditional profile is model-derived, not hardware counters; stopping
  criteria and measurement scope are in `BENCHMARK-METHODOLOGY.md`.
* No long512 paired ratio claim and no absolute fresh-vs-historical tok/s
  claim under the shared-host contention documented above.
* Isolated timings exclude end-to-end tokenization/model-load and include
  synchronous GPUStart/GPUEnd kernel time only; client wait time is reported
  separately in the JSON.
