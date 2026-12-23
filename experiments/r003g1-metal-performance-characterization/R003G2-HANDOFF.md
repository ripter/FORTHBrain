# R003.G.2 Handoff — Small High-Value Strict Optimization Set

This handoff transfers the measured R003.G.1 baseline, profiling harness,
numerical-fidelity contrasts and prioritized candidates to the next assignment.
No production numerical behavior, defaults, graph selection or performance
claims were changed by R003.G.1. All R003.G.1 work is archived under
`experiments/r003g1-metal-performance-characterization/`.

## 1. State to inherit

- Canonical repository: `~/dev/FORTHBrain-public`, branch
  `research/metal-performance-r003g1` (merged to local `main` at assignment
  closeout). Starting commit for R003.G.1: `f7f2bb0`.
- Production Metal default remains **graph=2**; graph=3 is `rec-deltanet` (CPU
  full-attention islands); graph=4 is `attn-full` strict GPU attention with
  persistent KV. Do not change defaults in R003.G.2 unless a strict win is
  independently demonstrated under the acceptance gates below.
- Diagnostic-only artifacts (not production): generated profile bridge under
  gitignored `build/tmp/r003g1/lib/`, non-production contrast kernels in
  `experiments/r003g1-metal-performance-characterization/metal/r003g1-diag-kernels.metal`,
  and design-only `FAST-CONTRACT-PROPOSAL.md`. The archived production
  `bridge.m` is untouched.

## 2. Measured facts the next assignment must preserve/beat

Baseline is fresh rotated sequential measurement (3 reps 55/166/547 tokens, 2
reps 1352; shared host — treat absolute values as a contended-host range, see
`HOST-AND-MEASUREMENT-METHODOLOGY.md`). Structured source:
`evidence/performance-summary.json`.

| Model / engine | w3_short (55) prefill/decode tok/s | card185 (166) | long512 (547) | long1200 (1352) |
|---|---:|---:|---:|---:|
| 27B graph=4 | 25.07 / 4.49 | 22.70 / 3.39 | 24.43 / 3.13 | 22.43 / 1.76 |
| 27B graph=3 | 24.26 / 4.63 | 24.25 / 3.81 | 21.29 / 4.37 | 16.88 / 3.20 |
| 27B CPU R002 | 12.10 / 3.93 | 15.66 / 3.85 | 14.89 / 3.80 | — |
| 0.8B CPU R002 | 272.26 / 77.32 | 262.85 / 75.12 | 226.60 / 68.66 | — |
| Current llama.cpp 27B | 96.20 / 9.34 | 135.47 / 8.97 | 171.17 / 9.07 | 184.05 / 9.21 |

Key measured bottlenecks (27B graph=4, whole-engine profile):
- Prefill: Q8_0 GEMM 43–45% of GPU active, BF16 Q/K/V 20–23%, strict RMSNorm
  11–12%, DeltaNet update ~9%, value accumulation grows 0.7%→6.8% with context.
- Decode card185: Q8 GEMV 31.0%, recurrent gating 14.3%, value accumulation
  13.5%, BF16 Q/K/V 12.9%, DeltaNet update 5.6%, softmax 2.5%.
- Decode long512 (547): **value accumulation 27.9%**, Q8 GEMV 22.3%, recurrent
  gating 10.3%, BF16 Q/K/V 9.3%, softmax 5.3%.
- Graph=4 decode penalty vs graph=3 grows with context: +3.2% (55), +12.6%
  (166), +39.7% (547), +82.1% (1352) ms/step. Dominated by strict arithmetic
  emulation plus low-occupancy strict value-accumulation/softmax; not memory
  bandwidth, cache layout, host jitter or command scheduling (`true sync`
  0.67% of wall, 98.9% GPU-active coverage).
- Strict-fidelity tax estimate: 21.1% of card185 decode wall, 25.6% long512
  decode wall, 35.7%/36.2% prefill wall (upper-bound attribution; see
  `NUMERICAL-FIDELITY-COST.md`).
- Device streaming bandwidth: 378.9 GB/s read, 330.1 GB/s copy, 324.2 GB/s
  write. 27B active weights 29.52 GB (Q8 24.62 GB + BF16 4.89 GB). Q8 decode
  isolated effective logical BW 211.0 GB/s; BF16 decode 91.2 GB/s.

## 3. First target: strict exact output-parallel V accumulation (do first)

**Evidence:** At L=547 B=1 one layer, production strict value accumulation is
7.6157 ms; the diagnostic `diag_attn_vsum_f32_exact_perdim` (one thread per
(b,h,d), same sequential `r4d_f32_fma_bits(pb, vv, acc)` order over positions) is
**0.3215 ms = 23.68× faster with 0 bit differences** (`evidence/fidelity-cost.json`,
`evidence/isolated-kernels.json`). Non-production contrast kernel source:
`metal/r003g1-diag-kernels.metal`.

**Why it is first:** largest single long-context decode category; bit-identical
to strict production output; no arithmetic-contract relaxation; existing `g4`
attention vsum dispatch boundary in Forth; conditional whole-engine upside
~36% of long512 decode GPU active and ~17% of card185 decode GPU active
(Amdahl projections, not measured end-to-end — `evidence/conditional-scenarios.json`).

**Scope:** change only the production vsum dispatch geometry/workgroup and
kernel mapping in the strict graph=4 path to parallelize over output dimensions
whilst preserving the exact serial accumulation order over positions and exact
FMA bit behavior. Keep the Forth ownership/op/tap interface and existing
scratch buffers; do not introduce an approximate path; do not touch graph=2/3
or CPU paths.

**Acceptance gates (all required before claiming a win):**
1. Isolated strict vsum fixtures (including exceptional/fallback domains:
   zeros/subnormals, NaN/Inf guards) produce **0 bit differences** vs current
   production strict vsum.
2. Whole-model numerical equivalence on both models and all qualification
   cases: 34 cases complete 248,320 logits **0 diffs** and identical token
   sequences; KV/state diffs 0; no new fallbacks.
3. Profiling invariance still holds (0 logit/token diffs, identical
   cmd/dispatch/barrier counts and effective batch; reuse
   `tools/run_profiling_invariance.py` updated for the new dispatch count).
4. Rotated sequential baseline campaign (`tools/run_baseline_campaign.py`)
   shows a reproducible card185/long512 decode improvement over the fresh
   baseline, with run-to-run spread reported; no regression on prefill or 0.8B.
5. Focused regression suite and archive-integrity check pass; any new evidence
   archived under the new assignment directory; historical archives untouched.

## 4. Follow-up strict candidates (in priority order)

1. **Strict Q8_0 batched GEMM tiling (prefill).** Q8 GEMM is 43–45% of prefill
   GPU active. Target a strict-preserving 1.25× via exact tiling/K-blocking/
   coalescing without changing per-output integer dot and scale accumulation
   order. Acceptance: 232/232 exact projection fixtures, whole-model 34-case
   0 diffs both models, rotated prefill benchmark.
2. **Strict attention score/softmax/exp optimization.** Measured strict vs
   native same-session contrasts: scores 5.12×, exp 11.68×, softmax fused
   4.15×, gate 8.75×, RoPE 1.48×, Q/K head norm 1.57×. All strict-preserving
   changes must retain exact libm-exp/guard behavior (fixtures include the
   archived libm-exp 5000 and adversarial softmax tests). Do **not** adopt
   native Metal `exp` or FP32 approximations in strict mode.
3. **Strict Q8_0 decode GEMV.** Decode Q8 GEMV 22–34% of decode GPU active;
   isolated effective logical BW 211 GB/s vs 379 GB/s practical stream. Target
   exact integer/scale improvements toward streaming bandwidth; no order
   changes that fail whole-model exact gates.
4. **Strict BF16 projection decode/prefill.** Strict `a6` is within 1.4× of the
   FP32 research ceiling on `output.weight` B=1 but ~10× from `c2` on B=32
   `attn_q`. Research alternatives `b1_dd_tree`/`c1`/`c2` are **not qualified**
   (archived adversarial failures / non-zero diffs) and must not be promoted
   without a new strict proof/gate.
5. **RMSNorm / DeltaNet fallback efficiency (measure real-model trigger rates
   first).** Synthetic fixtures show strict RMSNorm B=32 ~67.6× native and
   DeltaNet strict ~18–23× native with large forced-fallback costs; real
   activation fallback rates are unmeasured. Measure rates on captured real
   model activations before optimizing beyond trivial implementation fixes.
6. **Graph/profile instrumentation reuse.** Reuse the host-only diagnostic
   bridge builder (`tools/build_profile_bridge.py`) and timeline profiler for
   any R003.G.2 work. Note the CPU stage-timer overhead caveat (host `utime`
   timers made native CPU decode 249 s vs ~12 s; CPU category attribution is
   not reliable with those timers). Profile runs require an isolated profile
   libcc cache (`build/tmp/<assignment>/profile-cache`) so the wrapper does not
   link the production library.

## 5. Deferred fast-contract work (not R003.G.2 unless separately authorized)

`FAST-CONTRACT-PROPOSAL.md` is design-only. No approximate/fast tier is
implemented, selectable, or enabled. Native per-dim vsum (38×), fused softmax
(4.15×), native exp (11.7×), gate (8.75×) and research FP32 BF16 projections
(up to 9.75× with `c2`) change numerical behavior and recurrent-state drift;
they require the pre-registered oracle/metric/threshold process, whole-model
gates, explicit tier separation and state-isolation safeguards in the proposal.
Do not port any of the diagnostic contrast kernels into production inference
without that qualification.

## 6. Reproduction quick start for R003G.2

```sh
export TMPDIR="$PWD/build/tmp/r003g2"
export XDG_CACHE_HOME="$PWD/build/cache"
python3 experiments/r003g1-metal-performance-characterization/tools/run_focused_regressions.py
python3 experiments/r003g1-metal-performance-characterization/tools/verify_archive_integrity.py
python3 experiments/r003g1-metal-performance-characterization/tools/run_baseline_campaign.py \
  --models 08b 27b --reps 3 --long-reps 2 --log-prefix r003g2-baseline
```

Before timing, follow `HOST-AND-MEASUREMENT-METHODOLOGY.md`: check shared-host
load/memory/swap, run large-model comparisons sequentially, preserve
owner-operated services, and record owned child PIDs under
`build/tmp/<assignment>/pids/` via `tools/bench-pids.py`. Treat fresh baseline
numbers as a shared-host range, never a quiet-host guarantee.

## 7. Caveats and unresolved limits

- Shared-host GPU state/contention caused 2–4× variation in some short-kernel
  measurements; final isolated/fidelity campaigns verified control probes in
  the fast state and preserved the contended first run separately.
- Kernel category times are isolated-median × dispatch-count estimates, not
  per-dispatch hardware counters; reconciliation is within roughly ±9%.
- Whole-engine profile and baseline campaign are separate shared-host sessions;
  compare deltas from the same-session control, not cross-session absolute
  wall-time precision.
- `b1_dd_tree` matched strict on ordinary fixtures but fails archived
  adversarial cancellation/NaN fixtures; do not treat the ordinary-domain
  0-diff result as a strict qualification.
- Graph=2 remains the default Metal fallback; graph=4's long-context decode
  regression must not be hidden or addressed by silently switching defaults.
