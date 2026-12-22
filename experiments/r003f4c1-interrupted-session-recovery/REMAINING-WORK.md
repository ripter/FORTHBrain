# R003.F.4C.1 — Remaining Work

Ordered by dependency. Everything below is **not** required for the current
qualification claims; it is what production adoption of the recovered work
needs.

## 1. DeltaNet fast-path guard soundness (highest value)

The `s_k == 128` fast path's DD reduction order differs from the contracted
4-chain order; its guards empirically absorb that difference but a formal
bound is missing. Until then the exact fallback is the safety net.

- Derive/verify an error budget covering DD approximation **plus** the
  order-difference term (~n·2⁻⁵³·Σ|terms|), or restructure the fast-path
  reduction into the exact contract order.
- Add randomized adversarial sweeps (cancellation-focused generators,
  magnitudes near guard thresholds, large B, per-chain outliers) beyond the
  bounded fixtures in `qualify-delta.fs`.
- Preserve the existing failure-attachment discipline: any counterexample
  must be archived with its fixture, not summarized away.

## 2. Linear-core chain not yet covered by any harness

- `rmsnorm_head_f32_exact` (head-wise `ssm_norm` for DeltaNet output) — in the
  merged shader, unexercised. Needs a qualification analogous to the R4B
  RMSNorm work: bit-exact vs `op-ssm-norm`'s contract per value head.
- `rmsnorm_f32_2pass_fast/s3` ("Section 13" secondary investigation,
  recovered): the interrupted session's draft attempt at the 4B-handoff
  "B=32 straggler" idea. Decide: qualify it properly (incl. the documented
  `~4.5%`-fallback straggler analysis at B=32) or drop it as exploratory.
- `gx-rec-quant-q8`, `gx-rec-silu-mul`, `gx-rec-vec-add`, `gx-rec-rmsnorm*`
  recorders in the 4C exec graph: inherited from R4B lineage; exercised only
  by R4B's own experiment files, not by a 4C harness.

## 3. Production integration of `op-layer-linear-core` (substantial)

Requires, in order:

1. A Metal backend implementation registering the four new defers
   (`op-layer-linear-core`, `op-rec-state-reset/sync/invalidate`) and driving
   the recorder chain with per-layer offsets (RECURRENT-STATE-DESIGN.md §5).
2. `0.8B` specifics: F16 `attn_gate/beta/alpha/ssm_out` stay CPU-resident in
   the current design — decide whether to qualify an F16 GPU path or accept
   two host boundaries per linear layer (M1 inventory analysis).
3. `graph=3` topology: fuse 3 linear layers + next full-attention
   `attn_norm`/pre-projections per command buffer; incremental state reuse
   across calls.
4. Activation observation/intervention taps for the new stages
   (`GX-TAP-PRE-CONV`, `POST-CONV`, `SSM-BETA`, `SSM-G`, `SSM-QK`,
   `SSM-ATTN`, `SSM-NORM`, `SSM-GATED`) wired to `act-probe.fs` equivalents.
5. Whole-model equivalence: 0.8B + 27B logits vs CPU R002 within the existing
   acceptance gates, then and only then performance measurement.
6. Fault/lifecycle: fault injection on the new encode path (mirror R4A/R4B
   suites), including abort-with-REC-writes and context destroy ordering.

This is multi-session work. Per assignment guidance, Conv1D + DeltaNet are
retained as qualified reference components rather than forcing adoption.

## 4. Known bounded gaps in the qualified set

- `u32-arr!`-style stack-order bugs are easy to reintroduce in harnesses;
  consider extracting shared test helpers into one audited file.
- Sigmoid NaN handling relies on comparison convention (NaN≡NaN); fine for
  contract purposes, documented in CONV1D-QUALIFICATION.md §3.
- Conv1D seq coverage fixes T=5 and the 1+2+2 split; other splits are
  untested (low risk; the delta harness covers the same pattern).
- Delta unit tests used single-layer state buffers; multi-layer offset
  arithmetic is untested.
- The 11:06:41 edit to `qualify-conv1d.fs` is unreconstructable; the harness
  as-committed is a reconstruction validated from first principles.

## 5. Explicitly out of scope for this assignment (per instructions)

Unrestricted GPU optimization, full-attention offloading (Q/K norm, RoPE,
KV-cache), relaxed numerical contracts, Qwen4 support, release preparation —
none were started.
