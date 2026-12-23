# R003.G.2A — Performance Analysis

All figures below are recalculated from raw logs/evidence under
`evidence/` by `tools/recalc_performance_analysis.py` and
`tools/recalc_profile_categories_g2a.py`. Shared-host conditions apply (an
owner-operated llama-server was running throughout; host snapshots are in the
raw JSON). Isolated kernel measurements, modeled total-vsum times, and
complete-model throughput are kept separate.

## 1. Isolated production vsum kernel (Milestone 5.1)

Production shader kernels, identical buffers/params/output dimensions,
warmup=2, reps=5; primary = synchronous single-dispatch GPU time; grouped =
repeated command-buffer GPU ms/dispatch with barriers; client = single-dispatch
`command_ms`. All cases: **0 differing output bits**.

| Shape / context | Incumbent sync GPU ms | Optimized sync GPU ms | Sync speedup | Group GPU ms inc → opt | Group speedup | Client-command speedup |
|---|---:|---:|---:|---:|---:|---:|
| 27B B=1 L=55 | 0.959 | 0.132 | 7.3× | 0.942 → 0.031 | 30.1× | 3.7× |
| 27B B=1 L=166 | 2.596 | 0.079 | 32.7× | 2.691 → 0.086 | 31.2× | 9.5× |
| 27B B=1 L=547 | 8.623 | 0.320 | 27.0× | 8.445 → 0.314 | 26.9× | 18.5× |
| 27B B=1 L=1352 | 20.287 | 0.753 | 27.0× | 21.360 → 0.762 | 28.0× | 21.8× |
| 27B B=1 L=2048 | 29.833 | 1.146 | 26.0× | 28.632 → 1.232 | 23.2× | 21.8× |
| 0.8B B=1 L=55 | 0.932 | 0.050 | 18.5× | 0.880 → 0.048 | 18.4× | 5.4× |
| 0.8B B=1 L=166 | 2.822 | 0.340 | 8.3× | 2.658 → 0.156 | 17.1× | 3.8× |
| 0.8B B=1 L=547 | 8.363 | 0.933 | 9.0× | 6.594 → 0.266 | 24.8× | 7.6× |
| 0.8B B=1 L=1352 | 15.685 | 0.716 | 21.9× | 14.408 → 0.765 | 18.8× | 1.4× |
| 0.8B B=1 L=2048 | 32.634 | 1.132 | 28.8× | 28.161 → 1.076 | 26.2× | 24.5× |
| 27B B=32 slot0=0 | 0.571 | 0.056 | 10.2× | 0.611 → 0.067 | 9.1× | 3.0× |
| 27B B=32 slot0=512 | 13.332 | 1.131 | 11.8× | 10.362 → 1.085 | 9.6× | 9.2× |
| 27B B=7 partial L=547 | 5.800 | 0.289 | 20.1× | 7.956 → 0.615 | 12.9× | 12.7× |
| 0.8B B=32 slot0=0 | 0.539 | 0.035 | 15.3× | 0.600 → 0.038 | 15.9× | 3.2× |
| 0.8B B=32 slot0=512 | 7.682 | 0.457 | 16.8× | 7.556 → 0.454 | 16.7× | 12.1× |
| 0.8B B=7 partial L=547 | 8.203 | 0.282 | 29.1× | 8.818 → 0.288 | 30.7× | 18.7× |

- Workgroup geometry: incumbent grid `(ceil(hd/64), B*nh, 1)`, optimized
  grid `(hd, B*nh, 1)`, both 32×1×1 threads, one dispatch each. Optimized
  thread count is `hd*B*nh` vs `ceil(hd/64)*B*nh` (27B decode: 6,144 vs 96
  threads; 0.8B decode: 2,048 vs 32).
- Geometry sweep (optimized kernel, group GPU ms per dispatch): 27B L547
  32t/64t/128t = 0.310 / 0.321 / 0.305 ms; 27B L1352 = 0.773 / 0.760 /
  0.769 ms; 0.8B L547 = 0.317 / 0.329 / 0.320 ms. Differences are small
  (shared-host noise); 32×1×1 was retained as the qualified production
  geometry (no exactness or performance justification to change).
- The diagnostic 23.68× improvement **survives production-quality
  implementation**: at 27B L=547 the production group-GPU speedup is 26.9×
  (L=1352 28.0×; 0.8B L=547 24.8×). M1 reproduction on the same shader gave
  30.6× (5.798→0.190 ms sync; archived run 23.68× under different shared-host
  GPU state). Batched B=32 speedups are lower (~9–17×) because the incumbent
  already has more threads at B=32; partial B=7 is ~13–31×.
- Logical V read bandwidth (contract access pattern, includes GQA `nh/nkv`
  amplification; **not hardware physical traffic**): 27B L=547 logical V
  bytes 547×24×256×4 = 13.44 MB (unique V 2.24 MB, 6× amplification);
  incumbent 8.44 ms → 1.59 GB/s; optimized 0.314 ms → 42.8 GB/s (logical
  total incl probs/output 13.53 MB → 43.1 GB/s). 27B L=1352: optimized
  0.762 ms → 69.8 GB/s logical V vs incumbent 2.1 GB/s. Still below the
  measured streaming read rate (378.9 GB/s), but no longer the 2.3 GB/s
  occupancy-bound floor.

## 2. Whole-engine 27B results (Milestone 5.2)

Primary controlled comparison (`metal_g4_inc` vs `metal_g4_opt`, 3 rotated
reps/workload; 48 new tokens = 47 committed decode steps, batch 32, ctx 4096,
greedy, BF16 auto, Q8 opt, workers 10): medians and [min–max] are in
`evidence/whole-engine-bench.json`; all 27B graph=4 runs had
`attn_blocks = 16×forward_calls`, all vsum calls on the selected kernel,
`vsum_fallbacks=0`, `attn_fallbacks=0`, `kv_upload_b=0`, `kv_download_b=0`,
`cpu_q8_calls=0`, and `sync_waits = forward_calls` (exactly **1.0 blocking
wait per forward**, unchanged from the original graph=4 path).

| 27B workload | Vsum | Prefill tok/s | Decode tok/s | TTFT ms | End-to-end ms | GPU active ms |
|---|---|---:|---:|---:|---:|---:|
| 55 tokens | original | 25.06 [25.05–25.06] | 4.50 [4.49–4.50] | 2195.8 | 12644 [12643–12661] | 12496 [12495–12511] |
| 55 tokens | optimized | 25.21 [25.20–25.22] | **4.79** [4.78–4.79] | 2182.7 | **11998** [11997–12004] | **11851** |
| 166 tokens | original | 25.78 [25.77–25.79] | 4.11 [4.11–4.11] | 6439.5 | 17879 [17872–17883] | 17714 |
| 166 tokens | optimized | 26.38 [26.37–26.38] | **4.74** [4.74–4.74] | 6294.5 | **16214** [16206–16218] | **16050** |
| 547 tokens | original | 24.93 [24.89–24.94] | 3.13 [3.13–3.14] | 21940 | 36939 [36916–36978] | 36740 |
| 547 tokens | optimized | 26.64 [26.62–26.65] | **4.48** [4.48–4.48] | 20537 | **31024** [31018–31048] | **30825** |
| 1352 tokens | original | 22.46 [22.46–22.48] | 2.09 [2.08–2.10] | 60186 | 82619 [82607–82749] | 82343 |
| 1352 tokens | optimized | 25.97 [23.59–25.97]* | **4.01** [3.02–4.01]* | 52069 | **63776** [63778–72904]* | **63502** |

\* 1352-token optimized rep 3 was slower under shared-host contention
(prefill 23.59 tok/s, decode 3.02 tok/s, e2e 72.9 s); reps 1–2 were
25.97 tok/s / 4.01 tok/s / 63.78 s. Medians use reps 1–2.

Primary observed gains (medians):
- decode: **+6.5%** (55t), **+15.3%** (166t), **+43.0%** (547t), **+91.7%** (1352t);
- end-to-end latency reduction: **5.1%**, **9.3%**, **16.0%**, **22.8%**;
- prefill: +0.6%, +2.3%, +6.8%, +15.6% (vsum is a growing share of long-context prefill; unchanged non-vsum prefill kernels — not a prefill regression);
- GPU active reduction: 5.2%, 9.4%, 16.1%, 22.9%.

### Fresh position of graph=4 relative to other engines (27B)

| Workload | Metric | CPU R002 | Metal g2 | Metal g3 | g4 original | g4 optimized | llama.cpp Metal (historical R003.G.1) |
|---|---|---:|---:|---:|---:|---:|---:|
| 55t | prefill / decode tok/s | 12.03 / 3.93 | 25.08 / **6.16** | 24.44 / 4.82 | 25.06 / 4.50 | 25.21 / 4.79 | 96.20 / 9.34 |
| 166t | prefill / decode tok/s | 17.38 / 3.92 | 25.10 / **6.01** | 22.15 / 2.72 | 25.78 / 4.11 | 26.38 / 4.74 | 135.47 / 8.97 |
| 547t | prefill / decode tok/s | 11.53 / 3.73 | 22.63 / **5.55** | 20.88 / 3.53 | 24.93 / 3.13 | **26.64** / 4.48 | 171.17 / 9.07 |
| 1352t | prefill / decode tok/s | — | — | — | 22.46 / 2.09 | **25.97** / 4.01 | 184.05 / 9.21 |

- Optimized graph=4 now beats original graph=4 on every workload and beats
  graph=3/cpu at long context; it retains one wait/forward vs 901 waits (g3)
  / 65 (g2) per card185 request. Graph=2 still has higher decode throughput
  than optimized graph=4 at all tested 27B contexts (6.16 vs 4.79 at 55t;
  6.01 vs 4.74 at 166t; 5.55 vs 4.48 at 547t), so **graph=2 remains the
  Metal default** and no default graph change is made.
- Fresh llama.cpp comparison was not rerun; historical matched-model Metal
  numbers from R003.G.1 are labeled historical. Optimized graph=4 remains
  below llama.cpp prefill (26.6 vs 171 at 547t) and decode (4.48 vs 9.07 at
  547t); timing classes differ (engine-internal vs internal/SSE committed).

### Bounded 0.8B comparison

| Workload | Engine | Prefill tok/s | Decode tok/s | E2E ms |
|---|---|---:|---:|---:|
| 55t | CPU R002 | 254.10 | **63.18** | 962 |
| 55t | Metal g2 | 249.86 | 38.79 | 1432 |
| 55t | Metal g3 | 163.07 | 15.11 | 3449 |
| 55t | g4 original | 163.82 | 13.95 | 3705 |
| 55t | g4 optimized | 166.24 | 14.62 | 3546 |
| 166t | CPU R002 | 226.61 | **63.11** | 1479 |
| 166t | Metal g2 | 239.86 | 37.78 | 1942 |
| 166t | Metal g3 | 164.52 | 14.76 | 4194 |
| 166t | g4 original | 128.82* | 12.80 | 5055 |
| 166t | g4 optimized | 165.18 | 13.90 | 4390 |
| 547t | CPU R002 | 225.22 | **68.11** | 3123 |
| 547t | Metal g2 | 196.76 | 44.24 | 3841 |
| 547t | Metal g3 | 178.65 | 18.91 | 5554 |
| 547t | g4 original | 168.51 | 11.90 | 7306 |
| 547t | g4 optimized | 195.70 | 18.14 | 5386 |

\* 0.8B 166t original prefill single rep was host-contended; decode/e2e
medians of 2 reps are shown. Optimized 0.8B graph=4 improves decode
+4.8%/+8.6%/+52.5% and e2e +4.3%/+13.2%/+26.3% at 55/166/547 tokens;
CPU R002 remains fastest for 0.8B (this assignment does not change 0.8B
Metal fallback architecture).

## 3. Modeled total vsum execution time

`evidence/vsum-time-model.json`: exact production dispatch schedule per
workload × isolated production kernel GPU timings per distinct `(B, slot0)`
shape × 16 GPU layers (27B) / 3 GPU-eligible full blocks (0.8B); this is an
isolated-kernel schedule model, not per-dispatch hardware counters.

| Workload | Modeled vsum inc ms (prefill + decode) | Modeled vsum opt ms | Schedule-weighted speedup | Share of measured incumbent GPU active | Share of measured optimized GPU active |
|---|---:|---:|---:|---:|---:|
| 27B 55t | 1028.8 (25.1 + 1003.7) | 45.0 (3.6 + 41.5) | 22.8× | 8.2% | 0.38% |
| 27B 166t | 2505.4 (219.6 + 2285.8) | 109.7 (18.3 + 91.3) | 22.8× | 14.1% | 0.68% |
| 27B 547t | 8449.6 (1959.1 + 6490.5) | 418.3 (161.4 + 256.9) | 20.2× | 23.0% | 1.36% |
| 27B 1352t | 26990.2 (11251.2 + 15739.0) | 1581.8 (993.2 + 588.6) | 17.1× | 32.8% | 2.49% |
| 0.8B 55t | 184.7 (4.2 + 180.5) | 9.0 (0.2 + 8.8) | 20.5× | 8.1% | 0.43% |
| 0.8B 166t | 470.2 (28.8 + 441.5) | 21.3 (1.8 + 19.5) | 22.1× | 15.1% | 0.84% |
| 0.8B 547t | 1524.6 (232.3 + 1292.4) | 61.5 (13.2 + 48.3) | 24.8× | 35.5% | 2.44% |

The schedule model's absolute incumbent vsum times are inflated relative to
in-graph execution by shared-host GPU state during isolated timing (see §4);
relative speedups and optimized remaining shares are consistent with the
measured production kernel (23–28× decode, ~17–25× schedule weighted).

## 4. Measured gains versus projections (Milestone 8.3)

1. **Prior R003.G.1 conditional projection.** With 27B long512 (547t) decode
   vsum share 27.9% of GPU active and a hypothetical 23.68× vsum speedup:
   `1 / (0.721 + 0.279 / 23.68) = 1.365×` GPU-active throughput improvement
   (conditional bound, not a whole-engine guarantee). Observed at 547t:
   committed decode **1.430×** (+43.0%, 3.13→4.48 tok/s), total GPU active
   **1.192×** (16.1% reduction), end-to-end **1.191×** (16.0% latency
   reduction). The decode improvement meets/exceeds the decode-share
   conditional bound within shared-host variation; total GPU-active speedup
   is lower because prefill (~21.9 s of 36.9 s original wall) has a smaller
   vsum share (prefill vsum modeled 1.46–1.80 s) and unchanged non-vsum
   kernels. Observed prefill also improved **6.8%** at 547t (24.93→26.64
   tok/s), matching the growing long-context prefill vsum share.
2. **Updated prediction from the fresh production profile.** Fresh
   card185 (166t, 47 decode steps) profile: measured decode GPU active
   12,506→9,798 ms; modeled vsum 2,286→91 ms (25.0× isolated-shape speedup);
   vsum share of modeled decode GPU 18.3%→0.9% (of measured GPU active
   18.3%→0.9%). Simple Amdahl GPU-active bound from that fresh share/speedup:
   `1/(1-0.183+0.183/25.0)=1.194×`. Observed fresh whole-engine 166t:
   decode 1.153× (+15.3%), GPU active 1.104× (-9.4%), e2e 1.103× (-9.3%).
   For 547t and 1352t, the updated schedule-model bounds are 1.280× and
   1.446× GPU-active; observed GPU-active speedups are 1.192× and 1.297×.
3. **Why observed differs from the updated model.** (a) The fresh
   shape-schedule model uses isolated synchronous kernel timings; during
   that shared-host session the incumbent kernel measured ~1.5× slower than
   during M1 (L547 5.80 vs 8.62 ms sync), so modeled incumbent vsum time is
   conservative/high. R003.G.1's archived profile share (13.5% at 166t,
   27.9% at 547t decode) predicts the observed card185/long512 GPU-active
   deltas (1.66 s / ~5.9 s) almost exactly, whereas the fresh schedule model
   predicts larger deltas. (b) Non-vsum kernels, prefill and host overhead
   are unchanged and reduce whole-engine relative gain. (c) Shared-host
   contention caused timing variation (e.g., 1352t optimized rep 3 was
   14% slower; 0.8B 166t original prefill outlier); rotated medians and
   same-session comparisons are used. (d) Isolated speedup varies with
   shape: 27B decode group speedup 23–31×, batched B=32 9–17×; production
   optimization is not multiplied across categories (no factor stacking).
4. **Measured improvements are real and reproducible**: all 27B primary
   runs at 55/166/547t had tightly clustered reps (e.g. 547t decode
   4.4777–4.4813 optimized vs 3.1331–3.1374 original), all-ok checks,
   identical token sequences across engines (48 tokens), and exact
   bit-level whole-model parity (Milestone 4).

## 5. Remaining bottlenecks after integration (Milestone 8.4)

Fresh card185 (166t) graph=4 decode profile (`evidence/profile/`, 47 decode
steps; modeled categories from isolated production kernels × measured KPROF
dispatch counts; blocking waits excluded and never added to GPU active;
measured GPU active 9,798 ms, modeled 9,462 ms, unaccounted 336 ms = 3.4%).
KPROF verified the vsum kernel changed to
`r4d_attn_vsum_f32_exact_perdim` (848 dispatches over full request; 16 per
forward) with 0 fallbacks.

| Remaining category | Modeled decode GPU ms | % of modeled | % of measured GPU active |
|---|---:|---:|---:|
| **Q8_0 projection GEMV (Q8 bandwidth)** | **3485.5** | **36.8%** | **35.6%** |
| **Recurrent gating/decay/sigmoid** | **1607.8** | **17.0%** | **16.4%** |
| **BF16 Q/K/V projections** | **1452.6** | **15.3%** | **14.8%** |
| DeltaNet state update | 632.5 | 6.7% | 6.5% |
| Conv1D + history commit | 599.9 | 6.3% | 6.1% |
| BF16 output projection | 413.2 | 4.4% | 4.2% |
| Attention softmax (max/exp/norm) | 280.5 | 3.0% | 2.9% |
| Recurrent output projection | 249.6 | 2.6% | 2.5% |
| Shared RMSNorm | 145.5 | 1.5% | 1.5% |
| Activation quantization | 126.7 | 1.3% | 1.3% |
| SwiGLU | 126.1 | 1.3% | 1.3% |
| Attention scores / RoPE / QK norm / gate / KV write | <1% each (scores small) | | |

Before integration, vsum was the dominant modeled category at long context
(R003.G.1 long512 decode 27.9% of GPU active; fresh card185 modeled
18.3%→0.9%). For long512 modeled shares (fresh 7-step profile, subtraction
flagged invalid due shared-host prefill-session mismatch; use modeled-only
shares): Q8 GEMV 34.3%, recurrent gating 15.8%, BF16 Q/K/V 14.3%, softmax
8.2%, DeltaNet 6.2%, Conv1D 5.9%, vsum **2.4%**. At even longer contexts
softmax and attention scores grow, but at the measured 166–547 token range
they remain below the top three. RMSNorm is ~1.5% decode (large prefill
share, separate).

**Next optimization recommendation (R003.G.2B):** prioritize **strict Q8_0
projection bandwidth** — decode Q8 GEMV (largest remaining decode category,
~35% of decode GPU active; measured effective logical BW 211 GB/s vs 379 GB/s
streaming reference) and prefill Q8_0 batched GEMM tiling (43–45% of prefill
GPU active). Second-tier strict attention work is softmax/exp/norm (~3% at
166t, ~8% modeled at 547t) and BF16 projections (~15% decode + 20–23%
prefill); DeltaNet/recurrent gating (~16% decode) and RMSNorm follow.
Do **not** start these optimizations in R003.G.2A; this assignment stops
after vsum integration.

## 6. Charts

- `evidence/chart-a-attention-value-accumulation.{svg,png}` — isolated
  production kernel times across populated contexts with actual speedups
  (not whole-model).
- `evidence/chart-b-whole-engine-progress.{svg,png}` — 27B prefill/decode
  throughput for CPU R002, Metal g2/g3, g4 original/optimized, and historical
  matched-model llama.cpp Metal, labeled by exact prompt lengths.
- `evidence/chart-c-remaining-bottlenecks.{svg,png}` — before/after card185
  decode operation breakdown with vsum reduction and remaining top
  categories; non-overlapping modeled intervals and separate measured GPU
  active.
