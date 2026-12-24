# R003.G.2E Handoff — Next Optimization After Strict Recurrent Gating

R003.G.2D integrated strict recurrent gate/decay/sigmoid optimization: a
certified triple-single softplus/g fast path (`ssm_gate_decay_f32_opt`), a
tightened sigmoid certificate (`ssm_sigmoid_f32_opt`), bit-exact host-libm
exp/log ports for decay and the corrected exact reference, and new defects
found and fixed in the archived exact kernels (SdDD split/cancellation and
host-libm exp mismatch). The selector is
`FORTHBRAIN_METAL_REC_KERNEL` / `METAL_REC_KERNEL` (`inc` | `opt`, default
`opt`). Graph=2 remains the Metal default; q8opt, optimized vsum, a7 BF16 and
CPU defaults are unchanged. No push/tag/release was performed.

## 1. State to inherit

* Repository `~/dev/FORTHBrain-public`, single canonical worktree. Starting
  commit `08f2e134`; milestone commits recorded in `REPORT.md`.
* Production sources: generated `forth/metal-backend-recgating.fs` and
  `forth/metal-full-attention-recgating.fs`
  (`tools/assemble_production.py --check`), merged shader `metal/kernels.metal`
  (`tools/assemble_kernels.py --check`) assembled from archived R003.G.2C
  shader + generated `metal/r003g2d-tables.metal` +
  `metal/r003g2d-log-data.metal` + `metal/r003g2d-gate-kernels.metal`.
  Archived exact kernels retained as `*_archived` symbols; archived R003.G.2C
  experiments untouched.
* Selector/diagnostics: `/stats`, server banner/log-stats/`x_fb`,
  `metal-stats` report `rec_kernel`, opt call counts, host fallbacks and
  request/device gate/sigmoid total/fallback/guard/cert counters.
* Durable tests: `tests/test_metal_recurrent_gating_r003g2d.py` and
  `tools/run_focused_regressions_g2d.py`.

## 2. Measured facts

* Isolated (identical real activation-shape inputs, paired A/B): gate/decay
  27B **696→215 µs vs archived R003.G.2C** (3.24×; corrected exact reference
  311 µs → opt 215 µs = 1.45×); sigmoid B=32 **230→21.6 µs vs archived /
  124→21.6 µs vs corrected exact** (5.7×, removing fallback stragglers); B=1
  sigmoid 20.9→21.7 µs vs corrected exact (level; archived 8.7 µs). Full
  numbers in `PERFORMANCE-ANALYSIS.md` and `evidence/isolated.json`.
* Device cascade: real 27B/0.8B qualification activations 100 % certified fast
  path, 0 fallback; real whole-model requests have a very small number of
  on-device exact fallbacks (counts recorded per request; no host round trips).
* Correctness: kernel qualification 59,822 gate elements/119,644 words + 5,022
  decay + 6,296 sigmoid, **0 bit differences** vs Gforth, 7/7 negative
  controls, canaries/repeat clean; whole-model both models complete
  248,320-logit vectors and persistent conv/recurrent/KV state 0 diffs;
  selector switch `state-invalidated`, incremental/edited replay pass.
* Archived defects fixed: archived gate/decay differs from CPU on extreme
  softplus cancellation and host-libm exp non-correct rounding (13/5,184 real
  0.8B decay words, 142 g + 12 decay wide words). Host macOS libm exp/log are
  not correctly rounded (max 0.506/0.500 ULP, `evidence/numerical-bounds.json`), so any future certified
  transcendental must certificate against the extracted host algorithm or
  reject/invoke its bit-exact port, not merely against correct rounding.

## 3. Updated bottleneck profile (modeled, card185, graph=4 decode)

Updating the archived R003.G.2C modeled decode profile with the measured
isolated opt gate/decay/sigmoid times (all other categories unchanged; see
`PERFORMANCE-ANALYSIS.md` recalc):

| Rank | Category | Modeled after share |
|---:|---|---:|
| 1 | Strict Q8_0 projections (GEMV) | **44.4 %** |
| 2 | BF16 Q/K/V projections | **9.8 %** |
| 3 | DeltaNet state update | **8.4 %** |
| 4 | Conv1D + history commit | **7.9 %** |
| 5 | Recurrent gating/decay/sigmoid (optimized) | **7.3 %** (was 18.7 %) |
| 6 | BF16 output projection | **5.5 %** |
| 7 | Attention softmax (grows with context) | **3.7 %** at 166t; larger at 547t |
| 8 | RMSNorm | **1.9 %** decode / **12.9 %** prefill |

(All updated shares are modeled from archived KPROF counts × isolated timings,
not hardware counters; raw recalc is in `evidence/performance-analysis.json`.)

## 4. Recommended next assignment (narrow implementation task)

**R003.G.2E: strict DeltaNet state-update certified cascade** (priority 1),
with Conv1D+SiLU as a bounded secondary only if time remains. Rationale:

1. DeltaNet state update is now the third-largest modeled decode category
   (~8.4 %) and a top prefill category (~10.4 %), and R003.G.1 measured an
   **18.3–23.4×** strict-vs-native FP32 gap (and 5.9–10.5× fallback forcing).
   Prior R003.F.4C.2 already identified the exact incumbent order (four
   interleaved binary64 FMA chains `(a0+a2)+(a1+a3)+tail`, double-rounded
   state/delta) and the guard soundness constraints; the exact-cascade pattern
   proven in R003.G.2C (L1 vectorized bit-identical order or certified
   double-single, L2 triple-single refinement, L3 exact Sd fallback with
   device counters) applies directly. Scope: accelerate the strict DeltaNet
   state update in one narrow kernel, retaining the exact reference as `inc`
   and adding a selector; do not redesign the recurrence.
2. Reuse the R003.G.2D lessons: preserve raw fail/defect fixtures; qualify
   against native NEON GPU-fused incumbent and CPU; bound tree/order error not
   just real-number error; use the bit-exact host-libm exp/log ports where
   decay/gating thresholds require them; test FTZ/signed-zero/subnormal and
   binding-level 27B whole-model drivers.
3. Q8_0 GEMV decode is the largest modeled share (~44.4 %) but already runs
   at ~312–328 GB/s logical (~0.85–0.9× of the contextual 368 GB/s streaming
   read), so decode headroom is small; prefill Q8 GEMM is the second relevant
   target (47.8 % of prefill, compute/issue bound). Attention softmax/exp grows
   with context and its exact libm exp port is reusable, but `softmax` strict
   cost is mostly normalization/reduction; consider only after gate/DeltaNet.
4. Conv1D+SiLU (~7.9 % decode / ~6.1 % prefill) has the same exact-fallback
   straggler shape as BF16/DeltaNet and is a good bounded secondary candidate.

## 5. Continued strict vs new fast-contract assessment

* Strict optimization still offers meaningful remaining upside: R003.G.1
  estimated a large strict-tax share (about 21 % of card185 decode GPU active
  and 36 % of prefill) concentrated in Vsum (already optimized), RMSNorm,
  DeltaNet, Conv1D and BF16; DeltaNet+Conv1D alone are ~16.3 % of decode modeled
  time with 18–23× strict/native gaps. **Recommend one more narrow strict
  assignment (DeltaNet) before changing contracts**, because the R003.G.2C/D
  certified cascade method has repeatedly recovered most of the gap without
  weakening exactness.
* A separately qualified faster execution contract (native FP32/BF16 or
  reduced-precision tiers) remains a product/owner decision: it would change
  the numerical contract and requires a new qualification campaign; do not
  introduce it as an incidental optimization. R003.G.1 `FAST-CONTRACT-PROPOSAL.md`
  is the existing design reference.
* Reusable opportunities from this assignment:
  * `r4d_libm_exp_bits` and `r2d_libm_log_bits` bit-exact host-libm ports
    (already used by attention/gating) for any strict transcendental needing
    host libm behavior where libm is not correctly rounded.
  * Triple-single tables/functions (`r2d_ts_*`, generated
    `r003g2d-tables.metal`) and fixed-point rounding certificates for
    certified fast paths; do not silently replace shared helpers in other
    callers (softmax exp/norm) without separate numerical qualification.
  * Device stats-buffer + quiescent request-boundary counter pattern for
    reporting fast/refinement/exact rates in `/stats`, server and `x_fb`.
