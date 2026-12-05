# Estimated Performance Ceilings — R002.S

All values are **estimates** unless marked measured. The primary success metric
is complete-model decode tok/s on the actual M3 Max.

## 1. Decode ceiling (27B)

| Bound | tok/s | Basis |
|---|---|---|
| Measured current decode | **3.68–3.70** | R002.S fresh (3 passes) |
| Historical decode | 3.65–3.69 | 009I.4D |
| 100% of measured CPU DRAM ceiling (127.15 GB/s, 29.53 GB/token) | 4.31 | arithmetic floor |
| 90% of ceiling (worker tail, sync, portable ops) | 3.88 | estimate |
| Realistic complete-model ceiling (Kernel-only DRAM 100% + all other overhead ~5–8%) | **~4.0–4.2** | estimate |

Amdahl: weight GEMVs are 86.6% of decode step. Even a perfect kernel cannot
exceed the DRAM floor; kernel-side gains above ~85% ceiling are worth
~0.5–0.6 tok/s total (≈15%). Any decode candidate must therefore either
(a) raise achieved % of the DRAM ceiling (scheduling, prefetch, access
pattern) or (b) reduce bytes/token (impossible without changing weights —
out of scope). This bounds expectations: **decode speedup is capped near 1.10×
for kernel-only work**; the honest estimate is 3.9–4.2 tok/s.

## 2. Prefill ceiling (27B, batched)

| Bound | tok/s | Basis |
|---|---|---|
| Measured batched prefill (B=8) | 13.11–14.05 | 009I.4D |
| Portable elementwise/norm share | 28% | historical profile |
| If elementwise/norm fully native-parallel | +28% × (1 − achievable ILP fraction) | estimate |
| Realistic prefill upside (elementwise + norm acceleration) | **~16–18 tok/s** | estimate (conservative 1.2–1.3×) |

Because batched GEMM amortizes weight reads, elementwise work scales with
batch and becomes the dominant prefill cost on the small model (55%). Native
SIMD elementwise/normalization (candidate C) has the largest prefill upside.

## 3. BF16/FP16 projection (candidate B) ceiling

| Quantity | Value | Basis |
|---|---|---|
| BF16 GEMV share of 27B decode step | 29.0% | 009I.4A |
| Single-worker BF16 vs Q8_0 bandwidth | 21 vs 63 GB/s | R002.S |
| Binary64 accumulation contract | must preserve | R001 |
| FP64 FMA throughput (2 lanes) | 0.27 ns/instr independent | R002.S |
| If binary64 accumulate is the binding limit | ~1.09 cyc/2-lane-FMA ≈ ~3.7 flops/cyc | estimate |

BF16 path is arithmetic/latency-limited single-threaded (widening + binary64
FMA serialization), unlike Q8_0 which is sdot-throughput-friendly. Meaningful
acceleration requires either better scheduling/row-fusion of the binary64
accumulation (contract-preserving) or a documented-path change — which is not
authorized. Estimate: 1.3–1.6× isolated with independent accumulators +
row fusion; complete-model decode gain ≈ 29% × (1 − 1/1.5) ≈ **+9–10% decode**
if the contract is preserved; higher if conversion reuse is added.

## 4. Elementwise/normalization (candidate C) ceiling

| Op | Measured ns (n=17408) | FP32 SIMD potential (4-lane, ~0.27 ns/4-lane op) | Contract |
|---|---|---|---|
| silu-mul-f32 | 75 | ~5× fewer ops (but exp/sigmoid precision) | binary64 sigmoid, FP32 store |
| vec-add-f32 | 56 | ~5× | FP32 |
| rms-norm-f32 | 117 | ~5× (two passes; reduction) | binary64 sum, single rounding |

Portable ops run single-threaded scalar; NEON + pool parallel would target
5–8× isolated. On 27B prefill (28% share) → ~1.15–1.25× prefill; on 0.8B
(55% share) → ~1.3–1.5× prefill. Decode impact small (7.6% share → +2–4%).

## 5. Fusion (candidate D) ceiling

Avoiding intermediate activation round-trips (e.g., silu-mul output→projection
input, rms-norm→prep) reduces DRAM/L2 traffic and per-op call overhead.
Savings are typically 10–30% of the fused elementwise+projection path on
prefill; must preserve observable-activation boundaries (act-probe) and
hook/replaceability. Estimate: +5–15% prefill, +1–3% decode (fusion mostly
helps prefill where elementwise is hot).

## 6. AMX (candidate G) ceiling

If the undocumented matrix coprocessor were applicable and effective, matrix
operations could exceed the NEON arithmetic ceiling, but decode remains DRAM-
bound (29.5 GB/token vs 127 GB/s CPU ceiling; AMX does not raise DRAM
bandwidth). Even a successful AMX backend would not push decode past ~4.3
tok/s unless it also improves achieved bandwidth. AMX is therefore **not** the
primary decode lever; it is a high-risk, high-maintenance long-shot with
uncertain complete-model benefit — reserved for a dedicated feasibility
experiment, not this research assignment.

## 7. Combined (do not multiply independent speedups)

Decode: weight GEMV kernel tuning (bandwidth %) + BF16 binary64 scheduling +
small elementwise gains overlap on the same ~271 ms/token step; the dominant
term is DRAM bandwidth. Aggregate decode estimate: **3.9–4.2 tok/s**
(~1.05–1.15×). Prefill: elementwise/norm + fusion overlap on the same
non-GEMM time; aggregate prefill estimate: **16–18 tok/s** (~1.2–1.3×).

## 8. Confidence

- DRAM ceiling, decode numbers: measured (high confidence).
- Kernel isolated speedups: measured instruction evidence (medium-high).
- Complete-model projections: Amdahl-derived estimates (medium; must be
  validated by the Neon assignment's acceptance gates).
- AMX: documentation-level speculation (low).
