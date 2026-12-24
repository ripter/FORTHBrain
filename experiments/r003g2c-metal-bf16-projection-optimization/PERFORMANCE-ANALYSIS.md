# R003.G.2C — Performance Analysis

All numbers are recalculated from raw evidence by `tools/recalc_results.py`
(`evidence/performance-analysis.json`). Raw: `evidence/isolated/*.json`,
`evidence/whole-engine-bench.json` (36 runs), `evidence/paired-whole-engine.json`
(2 workloads × 5 pairs), `evidence/whole-model/`, `evidence/kernel-qualification.json`.
Host: Apple M3 Max 128 GB, macOS 27.x, owner `llama-server` running and
untouched; timing sessions were run with no other assignment job active.

## 1. Isolated projection comparison (Milestone 8.1)

Kernel GPU time of grouped repeated dispatches, paired A/B rounds, identical
real GGUF tensors and identical activations, 0 bit differences in every cell.
Incumbent = production dispatch (`a6` for B<16, `a6b4` for B ≥ 16).

| shape | B | incumbent µs | a7 µs | speedup | incumbent GB/s | a7 GB/s | L2 rows / L3 rows (a7) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q | 1 | 836.6 | 778.8 | 1.07× | 150.4 | 161.6 | 25 / 1 |
| Q | 2 | 1272.3 | 821.6 | 1.55× | 98.9 | 153.1 | 55 / 1 |
| Q | 4 | 2094.3 | 1083.4 | 1.93× | 60.1 | 116.1 | 122 / 2 |
| Q | 7 | 3333.5 | 1673.9 | 1.99× | 37.7 | 75.2 | 219 / 3 |
| Q | 8 | 3696.3 | 1884.9 | 1.96× | 34.0 | 66.8 | 253 / 3 |
| Q | 16 | 6526.4 | 3890.9 | 1.68× | 19.3 | 32.3 | 506 / 6 |
| Q | 19 | 7752.2 | 4645.1 | 1.67× | 16.2 | 27.1 | 605 / 8 |
| Q | 32 | 12381.1 | 7431.7 | 1.67× | 10.2 | 16.9 | 1010 / 11 |
| K | 1 | 532.7 | 95.7 | 5.57× | 19.7 | 109.5 | 1 / 0 |
| K | 2 | 537.8 | 103.1 | 5.22× | 19.5 | 101.8 | 4 / 0 |
| K | 4 | 561.4 | 135.6 | 4.14× | 18.7 | 77.4 | 9 / 0 |
| K | 7 | 663.3 | 186.4 | 3.56× | 15.8 | 56.3 | 19 / 0 |
| K | 8 | 690.7 | 211.5 | 3.27× | 15.2 | 49.6 | 23 / 0 |
| K | 16 | 1250.2 | 686.8 | 1.82× | 8.4 | 15.3 | 42 / 1 |
| K | 19 | 1341.6 | 723.7 | 1.85× | 7.8 | 14.5 | 47 / 1 |
| K | 32 | 1856.3 | 877.0 | 2.12× | 5.6 | 12.0 | 76 / 1 |
| V | 1 | 535.4 | 98.2 | 5.45× | 19.6 | 106.8 | 3 / 0 |
| V | 2 | 542.5 | 102.1 | 5.31× | 19.3 | 102.7 | 3 / 0 |
| V | 4 | 588.5 | 138.3 | 4.26× | 17.8 | 75.8 | 8 / 0 |
| V | 7 | 662.4 | 189.6 | 3.50× | 15.8 | 55.3 | 15 / 0 |
| V | 8 | 697.2 | 212.6 | 3.28× | 15.0 | 49.3 | 17 / 0 |
| V | 16 | 1333.1 | 354.8 | 3.76× | 7.9 | 29.6 | 40 / 0 |
| V | 19 | 1528.6 | 415.8 | 3.68× | 6.9 | 25.2 | 50 / 0 |
| V | 32 | 1728.2 | 666.3 | 2.59× | 6.1 | 15.7 | 85 / 1 |

Logical effective bandwidth is weight bytes / kernel GPU time, **not** hardware
DRAM traffic. Client-visible single-dispatch command time (encode+commit+wait)
is reported separately in the JSON (e.g. K B=1 778 → 310 µs); it includes
200–400 µs of fixed dispatch cost and is never used for kernel conclusions.

Aggregates (kernel time, 16 layers): decode per token **30.48 → 15.56 ms**
(Q, K, V all on a7; the earlier carve-out policy would have been 16.49 ms);
graph=4 prefill per 32-token chunk **255.5 → 143.6 ms**; graph=2 prefill
(BF16 Q on GPU, K/V on CPU R002) **198.1 → 118.9 ms**.

## 2. Whole-engine comparison (Milestone 8.2)

Qwen3.8-27B (`31,457,991,680` B, SHA-256 `af36ecb6…990377`), 48 new tokens
(47 committed decode steps), batch 32, context 4096, workers 10, greedy, reuse
off, Q8 `q8opt` and optimized exact vsum fixed. Primary: fresh process per run,
3 rotated repetitions, medians and ranges (all raw reps kept).

| prompt | engine | prefill tok/s median [range] | decode tok/s median [range] | TTFT s | E2E s | GPU-active s |
|---:|---|---:|---:|---:|---:|---:|
| 55 | graph=2 inc | 24.88 [22.95–25.33] | 5.990 [5.409–6.231] | 2.21 | 10.06 | 6.83 |
| 55 | graph=2 a7 | 26.14 [22.58–26.89] | 5.993 [4.990–6.206] | 2.11 | 9.95 | 6.67 |
| 55 | graph=4 inc | 25.60 [23.12–25.63] | 4.814 [4.559–4.820] | 2.15 | 11.91 | 11.76 |
| 55 | graph=4 a7 | **27.95** [25.16–27.98] | **5.319** [4.972–5.344] | **1.97** | **10.80** | **10.65** |
| 166 | graph=2 inc | 25.60 [25.01–25.62] | 5.931 [5.794–6.003] | 6.49 | 14.41 | 9.57 |
| 166 | graph=2 a7 | 26.99 [25.25–27.03] | 5.974 [5.426–6.007] | 6.15 | 14.02 | 9.20 |
| 166 | graph=4 inc | 27.07 [26.26–27.07] | 4.766 [4.758–4.766] | 6.13 | 15.99 | 15.83 |
| 166 | graph=4 a7 | **29.61** [28.66–29.67] | **5.238** [5.233–5.242] | **5.61** | **14.58** | **14.42** |
| 547 | graph=2 inc | 23.11 [23.03–23.17] | 5.601 [5.509–5.603] | 23.67 | 32.14 | 20.07 |
| 547 | graph=2 a7 | 24.21 [24.15–24.37] | 5.523 [5.028–5.608] | 22.60 | 31.11 | 19.16 |
| 547 | graph=4 inc | 27.31 [24.43–27.31] | 4.498 [4.136–4.499] | 20.03 | 30.48 | 30.28 |
| 547 | graph=4 a7 | **29.53** [25.45–29.84] | **4.928** [4.467–4.930] | **18.53** | **28.06** | **27.86** |

Median deltas: graph=4 prefill **+9.2 % / +9.4 % / +8.1 %**, graph=4 decode
**+10.5 % / +9.9 % / +9.6 %** at 55 / 166 / 547 tokens; graph=2 prefill
**+5.1 % / +5.4 % / +4.8 %** (BF16 Q only), graph=2 decode unchanged within
noise (−1.4 % … +0.7 %; a7 is not used in graph=2 decode because BF16 Q/K/V
run on CPU R002 in `bf16=auto`). All 36 runs ok; generated tokens identical
across the four configurations at every workload.

**Contamination disclosure.** The host is shared with the owner `llama-server`.
Repetition 1 at 55 tokens and repetition 0 at 547 tokens were slower for every
configuration (e.g. graph=4 inc 547t prefill 24.43 vs 27.31 tok/s); no outlier
was deleted, and the paired same-process session below is the primary evidence
for ratios.

### 2.1 Paired same-process check (5 adjacent A/B repetitions, 12 new tokens)

| prompt | graph | prefill time ratio | decode time ratio | E2E ratio | GPU-active ratio |
|---:|---|---:|---:|---:|---:|
| 55 | 2 | 0.9416 (**+6.2 %**) | 0.9804 (a7 unused; noise) | 0.9591 | 0.9587 |
| 55 | 4 | 0.9053 (**+10.5 %**) | 0.9097 (**+9.9 %**) | 0.9076 | 0.9104 |
| 166 | 2 | 0.9475 (**+5.6 %**) | 0.9962 (a7 unused; noise) | 0.9586 | 0.9411 |
| 166 | 4 | 0.9118 (**+9.7 %**) | 0.9078 (**+10.2 %**) | 0.9110 | 0.9111 |

Per-repetition spread is ≤ 1.2 % for graph=4 prefill/decode ratios; token
agreement and counter checks (`a7` calls only in a7 runs, zero fallbacks) pass
in every repetition.

### 2.2 Selectors, waits, transfers, fallback rates

Every graph=4 run: `sync_waits` = number of forwards (49 / 53 / 65 =
prefill chunks + 47 decode steps), `kv_uploads = kv_downloads = 0`,
`mapped_b = 31,458,000,896`, `copied_b = 0`, `bf16_a7_fallbacks = 0`,
recurrent-state upload once per process, `cpu_q8_calls = 0`. Device-measured
cascade levels on real activations (per run, whole forward): graph=4 55t
33,262 rows → L2, 182 → L3; 166t 71,620 → L2, 415 → L3; 547t 198,852 → L2,
1,180 → L3 (0.6–2.4 % L2 entries, 0.008–0.016 % L3 rows of all Q/K/V rows).
The same memory/transfer counters are identical between incumbent and a7 runs.

## 3. Conditional projections (not measurements)

Archived R003.G.2B card185 category model (KPROF counts × isolated kernel
times), with only the BF16 Q/K/V category replaced by the measured isolated
dispatch ratio of this assignment:

| phase | BF16 Q/K/V share before | ratio after | projected GPU-active speedup |
|---|---:|---:|---:|
| decode (graph=4) | 15.58 % | 0.511 | **1.083× (+8.3 %)** |
| decode, earlier carve-out policy (Q on incumbent) | 15.58 % | 0.541 | 1.077× (+7.7 %) |
| prefill (graph=4, card185) | 22.22 % | 0.562 | **1.108× (+10.8 %)** |

The measured paired whole-engine decode gain (+9.9–10.2 %) and prefill gain
(+9.7–10.5 %) are consistent with these projections to within the model's
error. No factors are multiplied across categories.

## 4. Updated bottleneck profile (Milestone 10)

Modeled decode categories after the change (card185, graph=4):

| category | before ms / share | after ms / share |
|---|---:|---:|
| Q8_0 projections | 3353.7 / 36.0 % | 3353.7 / 39.0 % |
| Recurrent gating/decay/sigmoid | 1607.8 / 17.2 % | 1607.8 / 18.7 % |
| **BF16 Q/K/V** | **1452.6 / 15.6 %** | **741.8 / 8.6 %** |
| DeltaNet state update | 632.5 / 6.8 % | 632.5 / 7.3 % |
| Conv1D + commit | 599.9 / 6.4 % | 599.9 / 7.0 % |
| BF16 output projection | 413.2 / 4.4 % | 413.2 / 4.8 % |
| attention softmax / vsum / RMSNorm / rest | 1261 / 13.5 % | 1261 / 14.6 % |
| modeled total | 9320.6 | 8609.9 |

**Three largest remaining measured/modeled decode categories:** (1) strict
Q8_0 projections 39.0 %, (2) recurrent gating/decay/sigmoid 18.7 %,
(3) BF16 Q/K/V 8.6 % (now 4.0 points behind DeltaNet+Conv1D combined 14.3 %).
Prefill order: Q8_0 46.3 %, BF16 Q/K/V 13.8 % (was 22.2 %), RMSNorm 12.5 %,
DeltaNet 10.1 %.

## 5. Cross-engine context (historical, verified against archive)

Archived R003.G.1 `llamacpp-current-27b.log` and `BASELINE-COMPARISON.md`
(re-checked in this assignment): llama.cpp Metal prefill 96.20 / 135.47 /
171.17 / 184.05 tok/s and committed decode 9.34 / 8.97 / 9.07 / 9.21 tok/s at
55 / 166 / 547 / 1352 tokens. Different timing class (server-internal), no
cross-engine bitwise claim. FORTHBrain 27B graph=4 a7 in this session:
27.95 / 29.61 / 29.53 tok/s prefill and 5.32 / 5.24 / 4.93 tok/s decode
(55 / 166 / 547) — prefill ≈ 3.4–4.6× behind, decode ≈ 1.7–1.8× behind;
graph=2: 26.1 / 27.0 / 24.2 prefill and 5.99 / 5.97 / 5.52 decode.

## 6. Charts

* `evidence/chart-a-isolated-bf16-decode.{svg,png}` — incumbent vs a7 at B=1.
* `evidence/chart-b-isolated-bf16-prefill.{svg,png}` — incumbent vs a7 at B=8/16/32.
* `evidence/chart-c-whole-engine-before-after.{svg,png}` — graph=2/graph=4
  prefill and decode throughput before/after, with historical llama.cpp labels.
* `evidence/chart-d-remaining-bottlenecks.{svg,png}` — modeled decode category
  shares before/after.
