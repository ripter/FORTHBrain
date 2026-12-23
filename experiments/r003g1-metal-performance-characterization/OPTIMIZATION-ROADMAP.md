# R003.G.1 — Prioritized Optimization Roadmap

This roadmap is derived from the measured whole-engine profile
(`evidence/whole-engine-profile.json`), isolated strict-vs-native fidelity
contrasts (`evidence/fidelity-cost.json`) and conditional scenario arithmetic
(`evidence/conditional-scenarios.json`, source `evidence/optimization-roadmap.json`).
It separates **measured** figures from **projected** upside. Conditional gains
use Amdahl on measured phase shares; they do not multiply independent factors
and do not account for candidate overlap. See Chart D.

## 1. Ranked candidate families

| Rank | Candidate | Measured bottleneck share | Achievable acceleration (type) | Conditional whole-engine gain | Complexity / numerical risk | 27B prefill / decode / long-context | 0.8B impact | Forth compatibility |
|---:|---|---:|---|---:|---|---|---|---|
| 1 | **Strict exact output-parallel V accumulation** | long512 decode 27.9% of GPU active (card185 decode 13.5%) | **23.68× isolated, bit-identical** (measured) | **~36% long512 decode GPU; ~17% card185 decode** (Amdahl) | Low-Medium / Very low (0 bit diffs proven; still re-qualify) | Decode high; long-context high | Both | Direct replacement inside existing Forth attention vsum dispatch; same op/tap interface |
| 2 | **Strict Q8_0 batched GEMM tiling** | Prefill Q8 GEMM 42-45% of GPU active (card185 45.2%) | Projected 1.25× strict-preserving | ~10.7% prefill GPU | High / Low-Medium (exact integer order) | Prefill high; decode none; long-context medium | Both | Forth-owned Q8 GEMM selector; no topology change |
| 3 | **Strict attention score/softmax/exp optimization** | Long-context decode: softmax 5.3%, scores 0.4% at 547; scores+softmax grow with L | Strict-preserving target 1.25× each (measured native upper bounds 5.1×/4.15×, exp 11.7×) | ~1–3% decode at medium context, more at long context (combined with #1) | Medium-High (softmax High) / Medium-High | Decode + long-context medium-high; prefill medium | Both | Same attention stage contracts; preserve taps/interventions |
| 4 | **Strict Q8_0 decode GEMV optimization** | Decode Q8 GEMV 31-34% at short/medium context (21-22% long) | Projected 1.15× (measured logical BW 211 GB/s vs 379 GB/s stream reference) | ~4.5% decode GPU | Medium / Low-Medium (exact integer/scale order) | Decode high; prefill medium | Both | Existing Q8 op/kernel selector; no topology change |
| 5 | **Strict BF16 projection improvement** | Prefill BF16 Q/K/V 20-23%; decode 9-13% | Projected 1.15× strict-preserving (measured strict a6 vs research DD/FP32 gaps are 1.4–9.8× but research unqualified) | ~3% phase; larger if only fast contract relaxed | Medium-High / Medium-High (certified EFT) | Prefill high; decode medium; long-context low-medium | 27B only | Existing BF16 op + zero-copy mmap contract |
| 6 | **KV/GQA layout + scratch residency optimization** | Attention total 34% long512 decode; scores/vsum 6× logical GQA amplification | Projected 1.10× on attention memory portion | ~3.2% long512 decode GPU | High / Low-Medium if exact order preserved | Long-context high; prefill medium | Both | Forth owns KV buffers/ownership/taps; preserve state machines |
| 7 | **Wider supported prefill batches (B>32)** | Prefill Q8 share 42-45%; prompt 547 currently 18 chunks | Projected 1.10× (halves weight reread amplification; compute-bound GEMM limits upside) | ~4.6% prefill GPU | Medium / Low-Medium (new scratch sizing/batch cap) | Prefill medium-high; long-context medium | Both | Forth owns batch config/scratch; extend qualified cap |
| 8 | **Strict DeltaNet optimization** | Decode DeltaNet update 4.0-6.1%; exact fallback overhead 5.8–10.5× when triggered | Projected 1.15× on DeltaNet (measured vs native 18–23× but strict certificate required) | ~1% decode | Medium-High / High (prior FTZ counterexamples) | Decode medium; prefill medium | 27B GPU path | Existing `op-ssm-delta` replacement boundary |
| 9 | **Strict RMSNorm exact-fallback optimization** | Prefill 11-12% of GPU active; decode 0.9-1.3% | Projected 1.15× strict-preserving; fallback-mix B32 ~2.9× normal / B1 ~149× | ~1.5% phase | Medium-High / High (3-stage exact parity) | Prefill medium; decode low | 27B higher (d=5120) | Existing `op-rmsnorm` boundary |
| 10 | **Reduced graph submission/encode overhead** | Graph4 true sync 0.67% of wall; graph3 true sync 676 ms; graph2 has 65 waits/forward | Projected 1.05× on true sync; larger impact on default graph2/3 than graph4 | ~0.03% graph4; not quantified fresh for g2/g3 | Medium / Low (scheduling only) | Graph2/3 medium; graph4 low | 0.8B fallback splits larger | Forth command-buffer ownership preserved |
| 11 | **F16 projection offload for 0.8B Metal** | Not in 27B profile; 0.8B Metal slower than CPU/llama (g4 17 vs CPU 75 tok/s card185 decode) | Projected 1.5× 0.8B Metal decode (illustrative) | 0.8B-only: ~33% illustrative; no 27B gain | Medium-High / High (exact F16 contract) | 0.8B prefill/decode high | 0.8B only | Preserve eligibility/fallback counters/taps |

Every FORTHBrain configuration, including slower ones (graph3/graph4 on 0.8B,
graph4 long-context decode), is shown honestly in `BASELINE-COMPARISON.md`.

## 2. Highest-value candidates: implementation approach and acceptance

### #1 Strict exact output-parallel V accumulation (do first)

The production kernel uses one thread per (b, head, 64-dim group): only 96
threads at B=1, each looping over all positions with a 64-element accumulator
array, and takes 5.75 ms/layer at L=547. The diagnostic
`diag_attn_vsum_f32_exact_perdim` assigns one thread per (b,h,d) and executes
the identical sequential `r4d_f32_fma_bits(pb, vv, acc)` order over positions.
Outputs are **bit-identical (0 diffs, 0 nonfinite)** and isolated time is
0.3215 ms vs 7.6157 ms (23.7×). Approach: update Forth `g4-rec-vsum` dispatch
geometry to (hd, B*nh,1) with threads (32,1,1) (or equivalent workgroup tiling),
keep exact kernel body/order unchanged, keep strict tests and profiling
invariance; measure on both models and long contexts. Acceptance: r4d vsum
fixtures 0 diffs including exceptional domains; whole-model 34 cases complete
248,320-logit 0 diffs + identical tokens; KV/state diffs 0; profiling invariance;
rotated baseline benchmark.

### #2 Strict Q8_0 batched GEMM tiling (prefill)

Q8_0 batched projections are ~45% of card185 prefill GPU active; the current
`fused2_t8_r4_b4` is already register-tiled. Profile isolated GFLOP/s/BW at real
tensors and test further exact tiling/K-blocking/coalescing while preserving the
exact per-output integer dot and scale accumulation order. Acceptance: 232/232
exact projection fixtures, whole-model complete-logit 0 diffs both models,
rotated prefill benchmark, no change to B<=32 qualification gates.

### #3 Strict attention score/softmax/exp and #4 Q8 decode

Scores are 5.1× slower than native same-order FP32 (normal domain bit-identical),
exp 11.7× slower, softmax fused 4.2×; strict preservation requires bit-exact
exact arithmetic. Hoist normal-domain guards/branching in exact f32 ops,
optimize exact libm-exp table operations and intermediate materialization
without changing arithmetic order; for Q8 decode improve coalescing/occupancy
of `f2_s32_r1` toward measured streaming bandwidth. Acceptance requires full
strict fixtures (including libm-exp 5000 and adversarial softmax), whole-model
34-case 0 diffs, and rotated benchmarks. Do not adopt native approximations in
strict mode.

## 3. Conditional scenarios (projections, not measured end-to-end)

Using measured category shares and candidate speedups summed per category
(no factor multiplication):

| Scenario | Baseline actual (fresh median) | GPU-active reduction | Conditional target (labeled projected) |
|---|---:|---:|---:|
| card185 27B g4 prefill | 22.70 tok/s | −17.6% | ~27.6 tok/s |
| card185 27B g4 decode | 3.39 tok/s | −20.9% | ~4.28 tok/s |
| long512 27B g4 prefill | 24.43 tok/s | −21.4% | ~31.1 tok/s |
| long512 27B g4 decode | 3.13 tok/s | −33.1% | ~4.68 tok/s |
| card185 27B g4 prefill — fast-contract diagnostic | 22.70 tok/s | −36.8% | ~36.0 tok/s |
| card185 27B g4 decode — fast-contract diagnostic | 3.39 tok/s | −28.5% | ~4.74 tok/s |
| long512 27B g4 prefill — fast-contract diagnostic | 24.43 tok/s | −40.0% | ~40.7 tok/s |
| long512 27B g4 decode — fast-contract diagnostic | 3.13 tok/s | −40.9% | ~5.29 tok/s |

Strict-scenario assumptions: exact output-parallel vsum (measured 23.68×),
scores/softmax 1.25× each (projected), Q8 GEMM 1.25×, Q8 GEMV 1.15×, BF16
projection 1.15×, DeltaNet 1.15×, RMSNorm 1.15×. Fast-contract diagnostic
applies measured native/research speedups to attention/BF16/RMSNorm/DeltaNet
(not production-qualified). These are **conditional Amdahl estimates**; they do
not include overlap, host overhead changes, or shared-host variability, and
must not be quoted as measured results. A realistic strict-only next-cycle
target after #1+#2+#4 is ~+15–25% decode and ~+15–20% prefill conditional on
the above assumptions; larger fast-contract upside requires separate
qualification.

## 4. Future optional Fast contract

See `FAST-CONTRACT-PROPOSAL.md`. No fast/approximate tier is implemented or
enabled. The diagnostic native alternatives (strict vsum 38× native per-dim,
softmax 4.15×, gate 8.75×, BF16 B32 up to 9.75× with `c2`) indicate meaningful
upside (~28–41% conditional whole-engine gain in the scenarios above) but
change numerical behavior and recurrent-state drift; they require the
pre-registered oracle/metric/threshold process and state-isolation safeguards
in the proposal.

## 5. Overlap and ranking caveats

- Exact vsum (#1) and attention memory layout (#6) overlap on attention
  traffic/thread mapping; do not multiply their factors. Exact vsum is measured
  bit-identical; layout changes must preserve strict order.
- Q8 decode (#4), BF16 (#5) and prefill batch width (#7) overlap with tiling
  (#2) through weight traffic; recompute shares after each accepted milestone.
- RMSNorm/DeltaNet fallback costs are data-dependent on real activations and
  were measured on synthetic fixtures; measure real fallback rates before
  investing in #8/#9 beyond simple implementation optimizations.
- Graph2 default currently beats graph4 on decode; #1 improves graph4 relative
  competitiveness but does not by itself require changing the default. Keep
  graph=2 as Metal default until a strict graph=4 path demonstrates a clear
  measured win with all gates intact.
