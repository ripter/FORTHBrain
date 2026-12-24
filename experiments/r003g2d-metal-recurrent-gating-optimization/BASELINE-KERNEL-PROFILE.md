# R003.G.2D — Baseline Kernel Profile (Milestone 1)

All figures are from `tools/baseline_profile.py`
(`evidence/baseline-isolated.json`, raw log `evidence/baseline-isolated.log`)
on the archived R003.G.2C production shader, Apple M3 Max 128 GB, macOS arm64,
owner `llama-server` running and untouched. Times are median GPU
`GPUStart/GPUEnd` over 9 synchronous dispatches (warmup 2); `min/max` and raw
samples are in the JSON. Shared-host outliers are retained (e.g., B=1 gate
max 2637 µs, median 696.5 µs).

## 1. Isolated incumbent kernels

| Model shape | Kernel | B=1 µs | B=32 µs | Elements B=1/32 |
|---|---|---:|---:|---:|
| 27B `n_v=48` | `ssm_gate_decay_f32_exact` | **696.5** | **692.9** | 48 / 1,536 |
| 27B | `ssm_sigmoid_f32_exact` | 8.7 | 230.2 | 48 / 1,536 |
| 27B | `ssm_decay_from_g_exact` | 234.3 | 230.0 | 48 / 1,536 |
| 0.8B `n_v=16` | `ssm_gate_decay_f32_exact` | 700.4 | 789.6 | 16 / 512 |
| 0.8B | `ssm_sigmoid_f32_exact` | 8.5 | 9.3 | 16 / 512 |
| 0.8B | `ssm_decay_from_g_exact` | 236.1 | 265.4 | 16 / 512 |

Geometry: grid `ceil(count/128)*128`, threads `(128,1,1)`; one dispatch.

## 2. Measured gate/decay component breakdown (27B)

| Probe | B=1 µs | B=32 µs | Share of full |
|---|---:|---:|---:|
| exp(x) only | 237.2 | 233.5 | ~33 % |
| softplus = exp(x)+1 then log | 480.5 | 476.6 | **68.9 %** |
| softplus × a -> g | 479.8 | 476.7 | ~69 % |
| decay = exp(g) only | 233.9 | 229.2 | **31.1 %** |
| full gate/decay | 696.5 | 692.9 | 100 % |

The full kernel ≈ (softplus + multiply) + (decay exp) within measurement
overhead; the single `math.exp`-equivalent SdDD helper costs ~233–237 µs per
thread, `sd_ln_exact` adds ~243 µs, and a second exp adds ~230 µs. Activation
memory traffic is 48×16 B = 768 B for B=1 and 24.6 KiB for B=32; effective
bandwidth is ~0.001–0.04 GB/s — clearly latency/compute-bound, not
bandwidth-bound. B=1 and B=32 have identical duration because the kernel is a
single serial per-thread dependency chain and enough GPU groups exist to hide
one dispatch wave.

## 3. Sigmoid baseline profile

`ssm_sigmoid_f32_exact` uses the incumbent DD fast path (`dd_exp_fast` +
`dd_add`/`dd_div`, margin `1e-11`). On 0.8B B=32 random normal inputs no
certificate rejection occurred (9.3 µs); on 27B B=32 one fixture element fell
back to the exact Sd path and made the whole dispatch **230.2 µs** (a single
straggler thread dominates). Measured DD max relative error against exact
sigmoid over 5,000 inputs on `|x|∈[1e-12,36]` is **7.353e-15** (`evidence/numerical-bounds.json`); the incumbent
`1e-11` margin is ~1,350× larger than needed, causing avoidable stragglers.
The exact fallback also called the archived `sd_exp_exact_hi`, whose
correctness defect is documented in `GATING-NUMERICAL-CONTRACT.md`.

## 4. Functional cost separation (qualitative per element)

* Sigmoid evaluation: one exact `exp` (or DD fast path), one add, one divide.
* SiLU: `silu_mul_f32_exact` is a separate kernel (`recurrent_gating` category
  in the archived model); unchanged by this assignment.
* Decay coefficient calculation: `softplus(alpha+dtb)*a` (Forth binary64
  sequence; gate multiply and f32 rounding are cheap; exp+log dominate).
* Exponential evaluation: two software Sd exps in gate/decay, one in
  `decay_from_g_exact`, one in sigmoid.
* Softplus/support transform: add 1 then `ln` — the other ~half of softplus.
* Conversion/rounding: final f32 RNE store and f64 RNE decay store; part of
  the exact Sd routines, no measurable standalone cost.
* Input/output materialization: 12"/16 B/element; negligible traffic.
* Graph dispatch overhead: ~5–10 µs per call baseline (small relative to 697 µs
  gate) and unchanged (same grid/threads, same one-wait graph=4 topology).
* Shared arithmetic helpers: SdDD/Sd software binary64 exp/log/wdiv dominate;
  fixed Veltkamp split and cancellation defects were found in them.
* Exact fallback execution: gate/decay has no fast path in the incumbent; the
  entire kernel is exact. Sigmoid's rare fallback thread (~230–300 µs) is the
  B=32 straggler source.

## 5. Bottleneck conclusion

The recurrent gate/decay cost is dominated by **software transcendental
arithmetic** (`exp`, `ln`, then a second `exp`) executed in emulated binary64
Sd/SdDD operations per element. Backends/geometry/materialization do not
explain it; exact-fallback frequency does not explain gate/decay (there is no
fast path), but **does** explain the 27B B=32 sigmoid stragglers. The primary
optimization target is therefore a certified faster `exp`/`log` path plus
bit-exact host-libm handling for the final decay result, and a tighter
sigmoid certificate.
