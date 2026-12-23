# R003.G.1 — Why Graph=4 Decode Is Slower Than Graph=3

Scope: Qwen3.8-27B on Apple M3 Max, Metal graph=3 (`rec-deltanet`, CPU
full-attention islands) vs graph=4 (`attn-full`, strict exact GPU full-attention
with persistent KV). Structured evidence: `evidence/graph4-root-cause.json`,
`evidence/whole-engine-profile.json`, `evidence/fidelity-cost.json`,
`evidence/isolated-kernels.json`, `evidence/performance-summary.json`.

## 1. Does the degradation reproduce?

Yes, under fresh rotated sequential measurements (3 reps for 55/166/547 tokens,
2 reps for 1352; shared/contended host — see methodology):

| 27B workload | g3 decode tok/s median | g4 decode tok/s median | g3 ms/step | g4 ms/step | g4 decode penalty |
|---|---:|---:|---:|---:|---:|
| w3_short (55) | 4.63 | 4.49 | 216.1 | 222.9 | +3.2% |
| card185 (166) | 3.81 | 3.39 | 262.4 | 295.3 | +12.6% |
| long512 (547) | 4.37 | 3.13 | 228.8 | 319.6 | +39.7% |
| long1200 (1352) | 3.20 | 1.76 | 312.3 | 568.8 | +82.1% |

All generated token sequences agree across FORTHBrain engines. The penalty
grows with populated context length. Graph=4 prefill is faster at long context
(card185 profile prefill 6.44 s vs g3 6.78 s) because removing 16 CPU attention
islands avoids host sync; decode is the problem. g3 decode has wide spread
(2.55–4.75 tok/s at card185) because CPU attention is exposed to host
contention; g4 GPU work is less CPU-sensitive, so this comparison may understate
g4's relative weakness on a quiet host. The long-context trend agrees with the
archived R003.F.4D medians (e.g. long1200 g3 2.98 vs g4 1.65 tok/s) and is not
a single outlier rep.

## 2. Cost of strict attention stages and sequence scaling

Isolated production graph=4 attention kernels, B=1, one layer, production
geometry (`evidence/isolated-kernels.json`); ×16 layers gives per-token cost:

| Populated L | scores ms | softmax max ms | softmax exp ms | softmax norm ms | vsum ms | 16-layer context-stage total ms |
|---:|---:|---:|---:|---:|---:|---:|
| 55 | 0.0718 | 0.0144 | 0.0318 | 0.1034 | 0.6139 | 13.36 |
| 166 | 0.0702 | 0.0320 | 0.0295 | 0.2625 | 1.7727 | 34.67 |
| 547 | 0.0736 | 0.1646 | 0.0302 | 0.9067 | 5.7490 | 110.79 |
| 1352 | 0.1372 | 0.1463 | 0.0454 | 1.9260 | 14.3146 | 265.11 |

Attention context-stage cost scales roughly linearly with L and reaches
~111 ms/token at L=547 and ~265 ms/token at L=1352, compared with whole graph=4
decode steps of ~320 ms (long512) and ~569 ms (long1200). Value accumulation
alone is 5.75 ms/layer (16× = 92 ms/token) at L=547 and 14.31 ms/layer
(229 ms/token) at L=1352. Softmax normalization (1.30 ms/layer at L=547) is the
second-largest context-scaling strict stage. Fixed-shape attention pieces
(qk norm, RoPE, kv write, gate) do not scale and are small (~2 ms/token total
across 16 layers).

## 3. Arithmetic emulation versus inefficient algorithms/memory

Isolated strict-vs-native contrasts at L=547 (same session, `fidelity-cost.json`):

| Stage/contrast | Strict ms | Alternative ms | Speedup | Numeric difference |
|---|---:|---:|---:|---|
| Attention scores (normal FP32 same order) | 0.1259 | 0.0246 | 5.12× | 0 bit diffs (normal domain) |
| Scores strict fallback-mix | 0.1092 | 0.1259 normal | 0.87× | zero/subnormal operands |
| Softmax exp vs native Metal exp | 0.0496 | 0.00425 | 11.68× | max abs 5.96e-8 |
| Softmax strict max+exp+norm vs native fused | 1.5574 | 0.3750 | 4.15× | max abs 2.98e-8 |
| Vsum strict vs native same mapping | 7.6157 | 4.3878 | 1.74× | 0 bit diffs |
| Vsum strict vs native per-dim | 7.6157 | 0.2002 | 38.0× | 0 bit diffs |
| **Vsum strict vs strict exact output-parallel** | **7.6157** | **0.3215** | **23.68×** | **0 bit diffs** |
| Vsum fallback-mix | 7.6157 | 9.8191 | 1.29× slower | zeros/subnormals |
| Attention gate vs native f32 | 0.0656 | 0.0075 | 8.75× | max abs 4.77e-7 |
| Attention RoPE vs native f32 | 0.0120 | 0.00808 | 1.48× | 0 bit diffs |
| Q/K head RMSNorm vs native f32 | 0.0183 | 0.0117 | 1.57× | max abs 9.54e-7 |

The **strict arithmetic contract is a major cost**: exp is ~12× slower than
native, gate ~9×, scores ~5×, softmax fused ~4×. However the largest single
attention cost is value accumulation, where **strict exact FMA in a one-thread-
64-dim mapping** is 23.7× slower than a bit-identical exact output-parallel
mapping (and 38× slower than native per-dim). The strict-kernel fast mapping
change (0 bit differences) demonstrates that a large portion of vsum cost is
**implementation inefficiency**, not inherent to the strict contract. Softmax
max and norm use only **nh = 24 threads** each; vsum uses **groups×nh = 4×24 =
96 threads** (one thread handles 64 dimensions); the 40-core GPU is severely
under-filled. Scores/exp use L×nh threads (13,128 at L=547). This low
occupancy and the serialized large-accumulator loop explain why effective
vsum logical bandwidth is only ~2.3 GB/s vs the practical measured device
streaming rate of ~379 GB/s.

## 4. Memory traffic, KV access patterns and cache/layout checks

Logical (not hardware-measured) attention traffic at L=547 over 16 layers:
unique KV cache = 71.7 MB; production scores read logic = 215.1 MB K;
production vsum read logic = 215.1 MB V; probability intermediates ~5.0 MB;
KV writes 0.13 MB. Each Q head independently reads its GQA-shared KV head slice,
so scores and vsum each have **6× logical read amplification** vs unique KV
(`nh=24`, `nkv=4`). Effective logical bandwidth: scores 183 GB/s (242 GB/s at
L=1352), vsum ~2.3 GB/s — far below the measured practical read bandwidth of
~379 GB/s. Therefore vsum is compute/occupancy bound, not DRAM-bandwidth bound;
GQA amplification and intermediate materialization are a secondary memory
opportunity (shared-head tiling/caching), not the primary cause.

Persistent KV layout/capacity sensitivity at L=547, capacity 4096:
layer 0 vs layer 15 offsets: scores 73.42 vs 73.50 µs; vsum 5.751 vs 5.748 ms —
no meaningful cache-set/offset penalty. KV capacity is allocated 4096 but only
populated positions are executed; allocated-vs-populated does not explain the
scaling. Scratch buffers are pre-sized/reused; pure graph4 generation has
kv_uploads=0/kv_downloads=0 and recurrent state uploads once at context creation.

## 5. GPU scheduling, dependency stalls and host variability

At 27B card185 graph=4 the whole request has 53 command buffers (one per
forward; 6 prefill + 47 decode), 85,744 dispatches, 63,643 explicit barriers,
encode 81.4 ms, commit 0.3 ms, queue delay 31.9 ms, GPU idle gaps 173.6 ms,
true sync overhead 120.4 ms = **0.67% of wall**, GPU active 98.9% of wall.
Blocking waits (53) are the unavoidable final-logits boundary and overlap GPU
execution; there is no evidence for CPU–GPU boundary overhead causing the
decode decline. The category model reconciles to measured GPU active within
+3.2% (card185 decode) and +8.7% (long512 decode); the positive residual is an
upper bound on intra-command-buffer dispatch/barrier gaps plus interpolation
error, while modeled sums slightly exceed measured prefill (−6 to −7%) due to
synthetic-fixture fallback over-estimation. Scheduling/dependency stalls are
therefore a **minor** contributor compared with arithmetic/occupancy costs.
Graph=3 has 901 command buffers and 901 waits on the same request, 413 ms queue
delay, 3,054 ms idle gap and 676 ms true sync overhead, plus 770 ms host
`q35_attn` time (profiled CPU full attention; itself sensitive to host
contention). Replacing that CPU attention with GPU attention adds ~3.28 s of
GPU active decode time (g4 11.25 s vs g3 7.97 s), while saving only ~0.77 s of
CPU attention and ~0.12 s host sync; this net trade explains graph=3's faster
decode despite losing 94% of waits. Host variability (noise in CPU/CUDA-side
measurements, GPU state) affects absolute timing and is recorded in
`HOST-AND-MEASUREMENT-METHODOLOGY.md`; the g4 vs g3 decode penalty is consistent
across rotated fresh runs and archived data, so host variability is not its
cause.

## 6. Cause classification (A–F)

| Candidate cause | Verdict | Quantified support |
|---|---|---|
| **A. Arithmetic emulation** | **Major contributor** | Strict exp 11.7× slower than native, gate 8.75×, scores 5.12×, softmax 4.15×, exact BF16/RMSNorm/DeltaNet contracts also costly; 21–36% of wall estimated as strict-fidelity tax (Section 6 fidelity doc). |
| **B. Inefficient attention algorithm/parallelism** | **Major contributor (largest single item)** | Strict vsum one-thread/64-dim mapping uses 96 threads and takes 5.75 ms/layer at L=547 (16×=92 ms/token), vs 0.32 ms bit-identical exact output-parallel mapping (23.7×) and 0.20 ms native per-dim; softmax max/norm use 24 threads. Low occupancy, register/accumulator loop, intermediate materialization. |
| **C. Memory access / cache layout** | **Secondary** | 6× logical GQA read amplification and 215 MB logical K/V read each per token at L=547, but vsum effective logical BW is ~2.3 GB/s vs ~379 GB/s practical stream; layer offset/capacity sensitivity ~0.1%; not DRAM-bound. Layout/GQA tiling offers incremental upside. |
| **D. GPU scheduling / dependency contention** | **Minor** | 1 wait/forward, 0.67% true sync, 98.9% GPU-active wall coverage; unaccounted intra-command residual +3.2–8.7%; no evidence scheduling/barriers dominate. |
| **E. Host variability** | **Not the cause of long-context penalty** | Shared-host spread documented, CPU/g3 more affected; penalty reproduces in rotated fresh medians (g4 slower at all contexts, +82% ms/step at 1352) and archived measurements. |
| **F. Combination** | **Yes, primarily A+B with secondary C and minor D** | Exact arithmetic + low-occupancy strict attention implementation dominate; GQA memory layout and intra-buffer barriers contribute smaller shares; host variation affects measurement error, not the mechanism. |

**Answer to the central question:** eliminating 16 blocking waits saves only
~0.12 s true sync on card185, while graph=4's strict GPU attention adds ~3.28 s
of GPU execution (vsum ~1.5 s modeled, softmax/scores/gate/RoPE/qk/organization
the rest). The long-context penalty is primarily strict arithmetic emulation
combined with an inefficient low-occupancy value-accumulation/softmax
implementation — not memory bandwidth, cache layout, host jitter, or command
scheduling. Therefore a strict-contract-compatible output-parallel exact vsum
is the highest-value immediate optimization, followed by strict score/softmax/
exp implementation improvements and reducing RMSNorm/DeltaNet exact fallback
costs (see roadmap).

## 7. Reproduction

```sh
python3 experiments/r003g1-metal-performance-characterization/tools/run_fidelity_cost.py --reps 7
python3 experiments/r003g1-metal-performance-characterization/tools/build_root_cause_analysis.py
```
