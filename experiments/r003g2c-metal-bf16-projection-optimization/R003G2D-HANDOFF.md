# R003.G.2D Handoff — Next Optimization After Strict BF16 Projections

R003.G.2C integrated one strict BF16 Metal kernel (`bf16_a7_strict_dd_cert_s8_v4`,
a three-level certified cascade) behind the selector
`FORTHBRAIN_METAL_BF16_KERNEL` (`a7` default, `inc` incumbent, `a7all` alias),
qualified it strictly (kernel + both models), measured it and merged it into
local `main` (no push/tag/release). Graph=2 remains the Metal default; CPU
defaults are unchanged.

## 1. State to inherit

* Repository `~/dev/FORTHBrain-public`, single canonical worktree. Starting
  commit `8d4abb2`; milestone commits recorded in `REPORT.md`.
* Production sources: generated `forth/metal-backend-bf16opt.fs` and
  `forth/metal-full-attention-bf16opt.fs` (`tools/assemble_production.py
  --check`), merged shader `metal/kernels.metal`
  (`tools/assemble_kernels.py --check`), candidate kernels
  `metal/r003g2c-bf16-kernels.metal`. Loaded by `forthbrain.fs` for
  `FORTHBRAIN_CONFIG=metal`; diagnostics in `/stats`, server banner/log-stats
  and `x_fb` (`bf16_kernel`, `bf16_a7_calls`, `bf16_a7_fallbacks`,
  `bf16_req_l2_rows`, `bf16_req_l3_rows`).
* Durable tests: `tests/test_metal_bf16_projection_r003g2c.py` (reduced kernel
  qualification with negative controls, selector wiring, 0.8B whole-model
  drivers; opt-in 27B selector test), `tools/run_focused_regressions_g2c.py`.
* Contracts that still hold: Q8 `q8opt`, optimized exact vsum, `bf16=auto`,
  one blocking wait per graph=4 forward, zero KV upload/download, zero
  fallbacks, `mt-exec-id` invalidation on selector change.

## 2. Measured facts to preserve / beat

* **Whole engine, 27B, graph=4, paired 5 reps:** decode time ratio 0.908–0.910
  (**+10 %**), prefill ratio 0.905–0.912 (**+10 %**); graph=2 prefill +5.6–6.2 %
  (BF16 Q only), graph=2 decode unchanged. Primary rotated 48-token medians:
  graph=4 decode +9.6…+10.5 %, prefill +8.1…+9.4 %.
* **Isolated kernel time:** K/V decode 5.2–5.6×, Q decode 1.07× (level,
  host-state dependent); prefill 1.55–3.8× by shape and batch; 30.48 → 15.56 ms
  of BF16 Q/K/V kernel time per decode token.
* **Device-measured cascade levels on real activations:** 0.6–2.4 % of rows
  enter the triple-single level, 0.006–0.016 % reach the exact integer level
  (≈1.8 rows per Q decode call, ≈0.16 per K/V decode call).
* **Numerical:** kernel qualification 2,719,253 outputs, 0 bit differences vs
  CPU / Metal incumbent / Python reference, 6/6 negative controls; whole-model
  12/12 drivers on both models (complete 248,320-logit vectors, persistent
  conv/recurrent/KV state, selector-switch invalidation, incremental/edited
  replay, taps/custom, interventions, faults/cancellation).
* **Defects found and fixed in this assignment** (do not repeat): candidate
  tail applied on all lanes (caught by K-tail fixtures); stack leak in the
  device-counter reader (caught by `DEPTH=0` checks); graph=2/3 pre-projection
  slots bound the a7 kernel with the 3-buffer encoder (caught only by the 27B
  selector driver — kernel-level qualification cannot see binding defects).

## 3. Updated bottleneck profile (modeled, card185, graph=4)

| category | decode share before → after | prefill share before → after |
|---|---:|---:|
| Q8_0 projections | 36.0 % → **39.0 %** | 41.8 % → **46.3 %** |
| Recurrent gating / decay / sigmoid | 17.2 % → **18.7 %** | 4.1 % → 4.5 % |
| BF16 Q/K/V | 15.6 % → **8.6 %** | 22.2 % → **13.8 %** |
| DeltaNet state update | 6.8 % → 7.3 % | 9.1 % → 10.1 % |
| Conv1D + history commit | 6.4 % → 7.0 % | 5.3 % → 5.9 % |
| BF16 output projection | 4.4 % → 4.8 % | 0.1 % → 0.1 % |
| Attention softmax | 3.0 % → 3.3 % | 0.3 % → 0.3 % |
| Shared RMSNorm | 1.6 % → 1.7 % | 11.3 % → **12.5 %** |

Modeled because categories come from archived KPROF counts × isolated kernel
times; absolute times are shared-host dependent.

## 4. Recommended next assignment: strict recurrent gating / decay / sigmoid

The measured second-largest decode category (18.7 % modeled, 1,607.8 ms per
47-step card185 decode) is **recurrent gating** (exact sigmoid, gate
multiplication, decay-from-g) — the category the roadmap already predicted,
now confirmed by measurement after BF16 Q/K/V dropped from 15.6 % to 8.6 %.

Suggested scope and gates for R003.G.2D:

1. Profile the three current gating kernels (`ssm_sigmoid_f32_exact`,
   `ssm_gate_decay_f32_exact`, `ssm_decay_from_g_exact`) with the same
   isolated-vs-whole-engine discipline used here; identify whether the cost is
   exact binary64 exp/ln emulation, certification/fallback, launch geometry or
   memory traffic. R003.G.1 measured native FP32 sigmoid 8.75× faster but
   numerically different — *not* a licence to relax strictness.
2. Reuse the lessons of this assignment: binding-level defects need the 27B
   whole-model selector driver; any certified fast path needs a margin that
   bounds the difference to the **CPU tree result**, not the real-number
   result; FTZ and signed-zero cases need fixtures, not arguments
   (R003.F.4C.2/.3 RMSNorm FTZ counterexamples remain the precedent).
3. Gates: strict projection qualification vs CPU incumbent + independent
   reference + negative controls; whole-model 12 drivers both models;
   paired whole-engine ≥ paired-rotation agreement; one wait per forward,
   zero KV transfers, zero fallbacks preserved.

Secondary candidates, in order of modeled time:

* **Q8_0 projections (39.0 % decode / 46.3 % prefill).** Decode is already at
  312–328 GB/s logical (≈0.85–0.9× of the contextual 368 GB/s streaming read),
  so decode headroom is small. Prefill at B=32 is compute/issue-bound
  (2.5–2.8 TFLOP/s logical); candidates are larger register tiles, K-blocking,
  or a qualified batch cap above 32 (weight re-read amplification halves).
* **DeltaNet state update (7.3 % / 10.1 %)** and **Conv1D (7.0 % / 5.9 %)**:
  exact-fallback-heavy kernels with the same shape as the BF16 problem solved
  here (a tight certified double/triple-single level ahead of the exact
  path); R003.G.1 measured 18–23× native-vs-strict gaps.
* **BF16 Q/K/V residue (8.6 % / 13.8 %).** (a) Prefill at B=32 re-reads the
  weights once per token (one-token-per-lane design); a transposed activation
  buffer with a multi-token tile could approach the weight-traffic floor while
  keeping the per-token certified accumulators. (b) The 0.015 % L3 rows are
  0.4–0.7 ms stragglers each; a branch-light select-based exact level would
  cut that by 2–4×. (c) `output.weight` (4.8 % decode) was never changed; the
  same kernel applies and is L3-rate limited rather than compute limited.
* **Attention softmax** (3.3 % at 55–166 tokens, grows with context); the
  1352-token point was not measured in this assignment.

## 5. What must not be repeated

* Do not enable fast arithmetic without strict qualification, and do not treat
  matching generated tokens as evidence of numerical equivalence.
* Do not modify historical archives; evidence goes to a new
  `experiments/r003g2d-…` directory.
* Keep graph=2 as the Metal default unless a separate whole-engine comparison
  justifies an owner decision; keep Q8 `q8opt`, optimized vsum and `a7`
  selectors and their fallbacks intact.
* No push, tag, publish or deploy without explicit owner authorization.
