# R003.F.4C.3 Handoff — integrating the qualified GPU-resident linear core

From: R003.F.4C.2 (strict Metal DeltaNet numerical qualification).
Branch `feature/metal-deltanet-conv1d`. This branch is still unmerged.

**First rule for the next session:** the fast path that shipped in R003.F.4C.1
is *rejected*; do not integrate it. Use the corrected kernel in
`experiments/r003f4c2-metal-deltanet-qualification/metal/r003f4c2-kernels.metal`
(with its assembled `metal/kernels.metal`). Read
`../r003f4c2-metal-deltanet-qualification/GUARD-ANALYSIS.md` first.

---

## 1. Approved / rejected candidates

| Candidate | Status for R003.F.4C.3 |
|---|---|
| `ssm_delta_f32_exact`, **corrected** (this experiment) | **approved integration candidate**, strict/exact on its domain |
| `ssm_delta_f32_exact` general path (`s_k ≠ 128`, software binary64) | approved as the exact fallback mechanism |
| `ssm_delta_f32_exact`, recovered R003.F.4C.1 fast path | **rejected** (two device-confirmed unsoundness defects) |
| `rmsnorm_head_f32_exact` (`ssm_norm`) | **not qualified** — must be qualified first (see `HEAD-NORMALIZATION.md`) |
| R003.F.4C.1 Conv1D chain (sigmoid, gate/decay, decay-from-g, conv1d+SiLU+commit_hist, L2 norm) | previously qualified; re-check any double-single hardware fast path in them against the FTZ finding (F1) before relying on it |
| `rmsnorm_f32_2pass_*` | rejected/exploratory |
| any approximate/fast-math/reduced-precision tier | **prohibited** by this and every prior FORTHBrain contract |

## 2. Supported numerical domain and dimensions of the approved kernel

* `s_k = 128` fast path: rows whose every operand is a **non-zero normal** f32
  with unbiased exponent in `[−77, 78)`, decay a normal binary64 with exponent
  in `[−60, 60]`, non-zero accumulations, and the certificate margin
  (`half_ulp − err`) exceeded with `he ≥ 27` and `err ≥ 2⁻¹²⁰`. Everything else
  falls back **per element, per row or per step** to the exact transcription.
* `s_k ≠ 128`: exact path for any `s_k ≥ 1`; `s_k = 0` and `n_v = 0` are no-ops
  (matches the incumbent's early exit).
* Verified shapes: `n_v = 48, n_k = 16` (27B), `n_v = 16, n_k = 16` (0.8B),
  `s_k ∈ {6, 7, 127, 128, 129}`, `B ∈ {1, 2, 3, 5}`, chunk splits
  `"1 2 2"`, `"2 1"`, `"1 1"`, `v_stride`/`v_col_offset` as in production.
* Not yet qualified: NaN-payload fidelity of the exact fallback versus the NEON
  reference (device canonicalises payloads); `n_k`/`n_v` combinations outside
  the above; prefill `B = 32`.

## 3. Required operation bindings

* Metal backend implementations of the four portable defers already present in
  `src/batch-config.fs` (`op-layer-linear-core`, `op-rec-state-reset`,
  `op-rec-state-sync`, `op-rec-state-invalidate`) — they are still no-ops.
* The R4C recorders in `experiments/r003f4c-metal-deltanet-conv1d/forth/
  metal-exec-graph.fs` (`gx-rec-ssm-sigmoid/gate-decay/decay-from-g/conv1d/
  commit-hist/l2/delta/rmsnorm-head/silu-mul/vec-add`) already take byte
  offsets and hazard bits; drive them from the new backend, do not re-encode
  the kernels.
* Keep `Forth` in charge of operation selection, graph construction,
  dependencies, state ownership and scheduling — no monolithic fused Metal
  inference kernel.

## 4. Per-layer persistent state

Per `RECURRENT-STATE-DESIGN.md §1/§5`:

```
state-off(layer)  = layer_index · n_v · s_k² · 4        bytes
conv -off(layer)  = layer_index · cdim · nh · 4         bytes
one gx-rec-ensure per model (nlin = 48 for 27B, 18 for 0.8B)
27B  : state 150 994 944 B and conv history 5 898 240 B per context
0.8B : state  18 874 368 B and conv history 1 327 104 B per context
```

Lifetime: created at context setup, owned per conversation, reset by
`op-rec-state-reset` (or by upload on a fresh conversation), destroyed with the
context. Layer offsets are *untested* in this assignment; the first integration
test must be a two-layer offset test at production width.

## 5. graph=3 scheduling changes

* Fuse the linear core of three consecutive linear layers plus the next
  full-attention `attn_norm`/pre-projections per command buffer.
* The DeltaNet and Conv1D recorders each consume and write persistent state;
  their hazard bits (`GX-BIT-REC-CONV-IDX`, `GX-BIT-REC-STATE-IDX`) must stay
  coordinated across command buffers, and a state write must never be visible
  to a later chunk before the command buffer is committed.
* Expected effect: the ~65 blocking waits per 27B token should drop towards
  ~17. **This is a topology forecast; measure it in R003.F.4C.3 and do not
  claim it before measurement.**

## 6. Neural-state signature and inspection boundaries

* The portable signature record was widened 48 → 52 pairs by R003.F.4C.1;
  any further hook must extend the pair list in `src/batch-config.fs` and the
  `q35m-sig`/`q35r-sig` checks (`src/qwen35-recurrent.fs` lines ~294–314).
* Required taps already exist as constants (`GX-TAP-PRE-CONV`, `POST-CONV`,
  `SSM-BETA`, `SSM-G`, `SSM-QK`, `SSM-ATTN`, `SSM-NORM`, `SSM-GATED`); wire them
  to the `act-probe.fs` equivalents and **test that a GPU-resident chain can be
  observed and intervened upon at every tap** (download of an intermediate at a
  tap must not change which operation executes).
* **User-controlled neural interventions must never be bypassed by GPU
  execution.** If a researcher replaces `op-ssm-delta` or `op-rmsnorm`, or set
  an intervention hook, the Metal path must not silently run its own kernel for
  that operation. Any fused offline kernel must be decomposed at the hook.

## 7. CPU fallback and state migration

* Fall back per layer on: guard rejection storms measured against a budget,
  `s_k ≠ 128`, non-finite scale/epsilon, or any tap that requires CPU-side
  materialisation. The CPU path needs the GPU state downloaded first
  (`gx-rec-download-to-cpu`) and, on return, re-uploaded; the ownership state
  machine (`GX-REC-CPU/GPU/BOTH-CLEAN/INVALID`) already models that.
* Incremental conversation reuse: state must be preserved across calls for the
  same conversation and reset for a new one; verify against a fresh replay.

## 8. Failure, cancellation, lifecycle

* Fault injection on the new encode path (mirror the R4A/R4B suites), including
  abort with outstanding recurrent-state writes and context-destroy ordering.
* Cancellation must leave the state in a defined ownership slot — never
  "half-written"; prefer invalidation plus reset.
* Model unload/reload must recreate pipelines/buffers and re-run
  `gx-rec-ensure`; verify that a destroyed context leaves `live_bufs = 0` /
  `live_grps = 0`.

## 9. Required end-to-end validation before any performance claim

1. Whole-model logit equality (0.8B and 27B) against the CPU R002 reference
   within the existing acceptance gates, with `MTL_DEBUG_LAYER=1` first.
2. CLI path (`cli.fs`) and OpenAI-compatible server path (`server.fs`) smoke and
   numeric runs, including incremental reuse and reset.
3. Activation/recurrent-state inspection round-trip through every new tap.
4. Only then measure performance — and split GPU execution time from
   command-submission/synchronisation overhead (this assignment could not).

## 10. Remaining CPU islands after integration (expected, to be measured)

`attn_qkv/attn_gate/ssm_beta/ssm_alpha` projections for 0.8B (`F16` policy),
full-attention paths, KV cache, final logits; the 48 Conv1D/DeltaNet islands
should disappear, but the correct number must be measured rather than inferred.

## 11. Device self-test to add

Compile and run `metal/probe_ftz.metal` at startup (or as a qualification
gate) and assert the expected DAZ/FTZ/contraction signature. The corrected
guard's absolute floor assumes exactly that device behaviour; a silent device
or compiler change invalidates the assumption.

## 12. Open work items inherited from this assignment

1. Head-normalisation qualification (`HEAD-NORMALIZATION.md`).
2. Re-examine the R003.F.4B `rmsnorm_f32_exact` Stage-1 double-single path for
   the F1 exposure (it is already integrated in production).
3. Two-context interleaved and two-layer offset persistent-state tests.
4. NaN-payload behaviour of the exact fallback versus the NEON reference.
5. Fast-path acceptance statistics on captured real activations.
