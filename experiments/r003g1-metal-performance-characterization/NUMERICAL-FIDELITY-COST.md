# R003.G.1 — Numerical Fidelity Cost (Strict vs Native/Research Alternatives)

All contrasts below are **isolated, non-production diagnostics** on Apple M3 Max
using the production shader plus `metal/r003g1-diag-kernels.metal` appended only
inside the diagnostic harness (`tools/run_fidelity_cost.py`). No approximate
kernel was added to production inference, no production contract gate was
weakened, and no fast-mode selector was created. Raw structured evidence:
`evidence/fidelity-cost.json`; strict-tax attribution:
`evidence/fidelity-tax-share.json`; Chart C visualizes the timing contrasts.

## 1. Method, domains and limitations

- Production strict kernels are dispatched with production parameter structs and
  geometry on real 27B tensor shapes and **real 27B GGUF weights** (read-only
  mmap) for BF16 projections.
- Other inputs are deterministic representative finite normal/outlier
  activations or model-shaped tensors (per contrast below), not captured
  real-model activations; numerical errors reflect that domain.
- Times are median GPUStart/GPUEnd over 5–11 synchronous dispatches (min/max in
  JSON) under shared-host conditions. The script primes a grouped Q8 control
  (209 µs before contrasts). Short-kernel absolute numbers carry shared-host
  uncertainty (~10–40% across runs); relative strict-vs-alternative comparisons
  were measured in the same process/session. Raw min/max are preserved.
- Errors are computed independently in Python against strict output on the same
  inputs: max absolute error, max scaled-relative error
  (`|alt-strict|/max(|strict|,|alt|,1e-30)`), bitwise-differing elements,
  nonfinite counts/class mismatches and distribution stats (full stats in JSON).
  BF16 `b1_dd_tree` produced zero differences on these ordinary fixtures but
  fails prior archived adversarial cancellation/NaN fixtures; it is unqualified
  research only.

## 2. BF16 projections (real 27B weights; deterministic normal+outlier FP32 activations)

| Tensor / shape | Strict `a6` ms | Alternative ms | Strict/alt speedup | Alternative | Max abs error | Max scaled-rel | Bitwise diffs |
|---|---:|---:|---:|---|---:|---:|---:|
| `output.weight` 248320×5120, B=1 | 9.823 | 7.176 | 1.37× | `b1_dd_tree` (unqualified DD research) | 0 | 0 | 0 (ordinary domain only) |
| | | 6.947 | 1.41× | `c1_f32_gemv_s32` (FP32 research) | 1.43e-6 | 5.92e-3 | 218,990 |
| | | 58.317 | 0.17× | `a5_strict_s8_u32` (pure-int strict) | 0 | 0 | 0 |
| `blk.3.attn_q` 12288×5120, B=1 | 0.992 | 0.502 | 1.98× | `b1_dd_tree` | 0 | 0 | 0 (ordinary domain only) |
| | | 0.360 | 2.75× | `c1_f32_gemv_s32` | 1.67e-6 | 1.12e-3 | 10,854 |
| `blk.3.attn_q` 12288×5120, B=32 | 14.467 | 5.859 | 2.47× | `b1_dd_tree` | 0 | 0 | 0 (ordinary domain only) |
| | | 3.573 | 4.05× | `c1_f32_gemv_s32` | 1.91e-6 | 1.78e-1 | 348,711 |
| | | 1.483 | 9.75× | `c2_f32_gemm_t8_r4_b4` (FP32 research) | 2.21e-6 | 1.19e-1 | 348,041 |

No nonfinite values occurred in any BF16 contrast. `b1_dd_tree` was faster on
all three shapes but is not strict-qualified (archived adversarial failures:
max abs ~3.969 on cancellation/NaN fixtures; `c1/c2` fail many rows). Strict
`a6` is already bandwidth-comparable on `output.weight` B=1 (only ~1.4× from
the FP32 ceiling) while the B=32 `attn_q` strict/FP32 gap is ~10×. Distribution
summaries are in JSON; FP32 alternatives shift mean/std slightly (stats recorded
per element count).

## 3. Attention operation contrasts (27B geometry, L=547, B=1 unless noted)

| Operation | Strict ms | Alternative ms | Strict/alt | Domain / notes | Max abs | Max scaled-rel | Bitwise diffs / nonfinite |
|---|---:|---:|---:|---|---:|---:|---|
| Scores (same 4-lane order) | 0.1259 | 0.0246 native FP32 | 5.12× | normal finite Q/K | 0 | 0 | 0 / 0 (normal domain) |
| Scores fallback-mix | 0.1092 (vs 0.1259 normal; 0.87×) | — | — | zeros/subnormals inserted | — | — | — |
| RoPE | 0.0120 | 0.00808 native f32 + f32 table | 1.48× | normal finite Q | 0 | 0 | 0 / 0 |
| Softmax max | 0.2049 | — | — | strict stage | — | — | — |
| Softmax exp | 0.0496 | 0.00425 native `exp` | 11.68× | same score/max | 5.96e-8 | 5.68e-7 | 8,544 / 0 |
| Softmax norm | 1.3028 | — | — | strict stage | — | — | — |
| Softmax strict total | 1.5574 | 0.3750 native fused | 4.15× | strict max+exp+norm vs conventional | 2.98e-8 | 1.02e-6 | 11,352 / 0 |
| Vsum strict (production mapping) | 7.6157 | 4.3878 native same mapping | 1.74× | arithmetic-only contrast | 0 | 0 | 0 / 0 |
| Vsum native per-dim | 7.6157 | 0.2002 | 38.0× | algorithm + native arithmetic | 0 | 0 | 0 / 0 |
| **Vsum strict exact per-dim** | 7.6157 | **0.3215** | **23.68×** | **bit-identical strict-order exact FMA** | **0** | **0** | **0 / 0** |
| Vsum native SIMD-position reduction | 7.6157 | 0.0611 | 124.6× | different order; strided V | 2.7e-7 | 4.48e-4 | 5,720 / 0 |
| Vsum strict fallback-mix | 7.6157 | 9.8191 | 1.29× | zeros/subnormals in probs | — | — | — |
| Attention gate qdim=6144 | 0.0656 | 0.0075 native f32 sigmoid | 8.75× | normal finite x/gate | 4.77e-7 | 2.09e-7 | 2,578 / 0 |
| Q/K head RMSNorm | 0.0183 | 0.0117 native f32 | 1.57× | strided Q layout | 9.54e-7 | 2.06e-7 | 2,851 / 0 |

Strict/native softmax top-1 agreement and row-sum deviations are recorded in JSON; both had 0 nonfinite values.
The dominant isolated strict attention costs are **value accumulation** (5.75 ms
at L547, scaling to 14.31 ms at L1352 per layer), **softmax normalization**
(1.30 ms), **scores** and **exact softmax exp**; native/per-dim vsum and fused
softmax are much faster but change arithmetic/rounding. Strict exact per-dim
vsum preserves bit-exact output while giving a measured 23.7× isolated speedup.

## 4. Full-row RMSNorm (cols=5120, representative normal/outlier inputs)

| B | Strict ms | Native ms | Strict/native | Strict fallback-mix ms | Fallback/normal | Max abs | Max scaled-rel | Bitwise diffs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0290 | 0.0358 | 0.81× (strict faster) | 4.318 | 148.9× | 7.63e-6 | 2.14e-7 | 3,528 |
| 32 | 1.4355 | 0.0212 | 67.6× (native faster) | 4.151 | 2.89× | 3.81e-6 | 2.30e-7 | 69,548 |

At B=1 strict launch overhead dominates and strict is comparable/faster; at
B=32 the strict 3-stage certified cascade pays a large straggler/fallback cost
(known from prior R003.F.4B evidence: ≥1 row triggers Stage 3 with ~77% chance
at B=32). Fallback-forcing inputs (zeros/subnormals) raise strict B=1 to
~4.3 ms. No nonfinite values occurred in normal-domain fixtures. This is an
exact-contract implementation cost, not merely a hardware requirement.

## 5. DeltaNet (real 27B shape; normal realistic operands, state reset each dispatch)

| B | Strict ms | Native f32 ms | Strict/native | Strict fallback (`beta=0`) ms | Fallback/normal | Output max abs / scaled-rel | State max abs / scaled-rel |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 0.3449 | 0.0147 | 23.4× | 2.016 | 5.85× | 1.43e-6 / 2.22e-4 | 1.91e-6 / 1.80e-2 |
| 4 | 0.7349 | 0.0401 | 18.3× | 7.698 | 10.48× | 6.28e-4 / 3.89e-3 | 3.91e-3 / 3.74e-2 |

Strict guards/fallback + exact arithmetic cost ~18–23× versus simple native f32
on these fixtures; beta=0 forces exact fallback and costs 5.9–10.5× more than
normal strict execution. Accelerated state drift over four tokens reaches
~3.9e-3 max abs in native state, illustrating why guards/exact fallback are part
of the strict contract. Real-model guard acceptance rate remains unmeasured
(prior C2 limitation); synthetic fixtures can over-estimate fallback cost.

## 6. How much of execution time is strict numerical arithmetic?

`tools/build_fidelity_tax_share.py` applies the measured contrast fractions
(`1 − 1/speedup`) to the whole-engine category times (using the measured
native/research alternatives as counterfactual; includes fusion/algorithm
differences in the softmax contrast and is therefore an upper-bound attribution
of "strict vs fast" cost):

| Workload / phase | GPU active ms | Estimated strict-tax GPU ms | % of measured GPU active | % of complete wall |
|---|---:|---:|---:|---:|
| card185 prefill | 6,417.9 | ~2,290 | 35.7% | 35.5% |
| card185 decode | 11,250.8 | ~2,375 | 21.1% | 20.8% |
| long512 prefill | 21,943.7 | ~7,940 | 36.2% | 36.1% |
| long512 decode | 2,328.5 | ~596 | 25.6% | 24.9% |

These are attribution estimates, not direct counters. Strict-attention kernels
and strict BF16/RMSNorm/DeltaNet fallbacks account for the majority of the tax;
Q8_0 integer projections are not part of these native contrasts (their strict
contract is exact integer dot/scale; archived free-order SIMD candidate fails
whole-model gates and remains unqualified). A large recoverable strict-only
portion exists in value accumulation: the bit-identical output-parallel exact
kernel recovers ~1,457 ms across the card185 request (~13% of decode GPU active)
and ~621 ms in the 7-step long512 decode (~27% of that GPU active).

## 7. Interpretation

1. **Performance limitations inherent to the strict contract:** exact binary64
   emulation for exp/gate/RoPE, certified BF16/RMSNorm/DeltaNet cascades and
   exact per-order FMA cannot be removed without changing the numerical
   contract or formal proofs (though exact implementations can be optimized).
2. **Inefficiencies independent of the contract:** strict vsum's one-thread-
   64-dim mapping/register spills dominate at long context; strict exact
    output-parallel vsum is 23.7× faster with 0 bit differences. Strict RMSNorm
    B=32 straggler scheduling and exact exp/softmax normalization are large
    implementation costs. These should be attacked first without relaxing
    fidelity.
3. **Fast-contract opportunity:** native FP32/BF16 alternatives offer large
   isolated gains (vsum up to 38× native per-dim, softmax 4.2×, gate 8.8×,
   BF16 QKV B=32 up to ~9.8× with `c2`), but are non-production and change
   numerical behavior; they belong only under the future qualification design
   in `FAST-CONTRACT-PROPOSAL.md`.

## 8. Reproduction

```sh
python3 experiments/r003g1-metal-performance-characterization/tools/run_fidelity_cost.py \
  --out experiments/r003g1-metal-performance-characterization/evidence/fidelity-cost.json --reps 7
python3 experiments/r003g1-metal-performance-characterization/tools/build_fidelity_tax_share.py
```
