# R003.F.4C.3 — Programmable Graph=3 Validation

This document records the Milestone 3 qualification of graph=3
(`rec-deltanet`) state ownership, taps/interventions, custom-op non-bypass,
mode/backend transitions, fault recovery, cancellation and unload lifecycle.
All figures are recalculated from archived raw logs by
`tools/summarize_evidence.py` into `evidence/programmability-summary.json`
(reconciliation aid); the raw logs are the authoritative evidence.

## 1. State-unit and multi-context isolation

Harness: `forth/qualify-state-units.fs` — raw log `evidence/state-units.log`.

Result: **20/20 PASS**, `live_bufs=0 live_grps=0 depth=0 fdepth=0`.

Covered checks:

- distinct per-context Conv1D histories and DeltaNet states for two
  interleaved contexts (`ctxA_layer0_state_untouched`,
  `ctxB_layer1_state_untouched`, per-layer state/output comparisons);
- owner transitions (`ctxA/B_owner_gpu_after_encode`,
  `owner_both_clean_after_download`);
- independent reset (`ctxA_zero_after_independent_reset`,
  `ctxB_state_survives_A_reset`) and rejection of `n_lin = 0`;
- allocation-fault cleanup and retry (`injected_state_alloc_failure_caught`,
  `state_alloc_failure_no_buffer_leak`, `retry_alloc_after_fault_ok`);
- buffer/group accounting returns to baseline and zero after destroy; Forth
  stack balance (`depth=0 fdepth=0`).

## 2. Taps, interventions, custom wrappers and signatures

Harnesses: `forth/qualify-graph3-taps-custom.fs` (model runs) and the
supplemental block-0 token-0 CPU-value comparison
`evidence/debug-taps/debug-tap-compare.fs` + `debug-tap-08b.log` (all 8 taps
matched the captured CPU incumbent values bit-for-bit, `diffs=0`).

Results on both models (raw logs
`evidence/graph3-interactions/taps-custom-{08b,27b}.log`):

| Model | Tap observations | Interventions | Custom delta | Custom RMSNorm | Signature |
|---|---|---|---|---|---|
| 0.8B | 8/8, `logit_diffs=0`, exact element counts | 4/4 effect >0, restore 0 | hits=18, logit diffs 0, GPU chains 0 | hits=397, logit diffs 0 | invalidated → bound → invalidated |
| 27B | 8/8, `logit_diffs=0`, exact element counts | 4/4 effect >0, restore 0 | hits=48, logit diffs 0, GPU chains 0 | hits=2881, logit diffs 0 | invalidated → bound → invalidated |

- Observed taps: `PRE-CONV`, `POST-CONV`, `BETA`, `SSM-G`, `SSM-QK`,
  `SSM-ATTN`, `SSM-NORM`, `SSM-GATED`; element counts equal model slot sizes
  (`cd`/`nv`/`nk*sk`/`nv*sk`), identical logits to the no-tap run.
- Interventions (`GATED`, `G(pos1)`, `PRE-CONV`, `SSM-ATTN`) alter the
  compared 248,320 logits (`effect_diffs > 0`) and restore bit-identically
  (`restore_diffs=0`). Waits increase by 1 where the tap must split the
  command buffer (0.8B GATED/PRE-CONV `waits_delta=0` where the 0.8B post path
  already ends the GPU chain); 27B all four report `waits_delta=1`, and the
  8th observation (`GATED`) splits the final group without an empty-command
  submission (`mt-drop-empty-group`).
- Replacing `op-ssm-delta` or `op-rmsnorm` with an unprefixed custom word
  declines graph=3 core eligibility (`chains_delta=0`, custom hits match the
  layer-count/operation counts) and produces identical logits; restoring the
  original binding restores the GPU path and signature.
- Signature lifecycle: `SIG_INT before=-1 after_set=0 after_reset=-1`;
  custom delta signature `before=-1`, `after_bind=0`, `after_restore=-1`.
- Cleanup: `GI_LIVE_BUFS_CLOSED=0 GI_LIVE_GRPS_CLOSED=0 GI_DEPTH=0
  GI_FDEPTH=0`, `GI_DONE`.

## 3. Fault injection and recovery

### 3.1 Forth fault hooks (per model)

Harness: `forth/qualify-graph3-faults.fs` — raw logs
`evidence/graph3-interactions/faults-{08b,27b}.log`. Test-only hooks default
off; injected faults throw and unwind through normal cleanup.

| Fault | 0.8B | 27B |
|---|---|---|
| state upload (`mt-fault-rec-upload`) | caught=-1, live_grps=0, quiescent=-1 | caught=-1, live_grps=0, quiescent=-1 |
| state download (`mt-fault-rec-download`) | caught=-1, live_grps=0, quiescent=-1 | caught=-1, live_grps=0, quiescent=-1 |
| mid-layer (`mt-fault-rec-midlayer`) | caught=-1, owner=0, reset diffs=0 | caught=-1, owner=0, reset diffs=0 |
| state allocation (`gx-fault-rec-alloc`) | caught=-1, live_grps=0, reset diffs=0 | caught=-1, live_grps=0, reset diffs=0 |
| mid-generation cancellation | ngen=2, live_grps=0, quiescent=-1, reset diffs=0 | ngen=2, live_grps=0, quiescent=-1, reset diffs=0 |
| unload with open group | live_bufs=0 live_grps=0 depth=0 fdepth=0 | same |

`MID_FAULT_RESET_DIFFS=0`, `ALLOC_FAULT_RESET_DIFFS=0` and
`CANCEL_RESET_DIFFS=0` show a subsequent reset + graph=3 run matches graph=0
bit-for-bit (no stale half-written state reuse).

### 3.2 Bridge-level fault phases

Harness: `forth/qualify-graph3-fault-phases.fs` +
`tools/run_fault_phases.py`, raw logs `evidence/fault-injection/phase-*.log`,
summary `evidence/fault-injection/summary.json`.

All 9 phases passed (`normal` plus `buffer`, `group_command`,
`group_encoder`, `group_encode`, `group_barrier`, `group_commit`,
`group_wait`, `group_gpu_error`): every injected phase was caught (`-1`) or
normal completed, with `live_bufs_closed=0`, `live_grps_closed=0`,
`depth=0 fdepth=0`.

## 4. Whole-model transitions and overflow

Covered by `forth/qualify-graph3-model.fs` and documented in
[`NUMERICAL-QUALIFICATION.md`](NUMERICAL-QUALIFICATION.md) §6: graph/backend
roundtrips and incremental g3→g2 / g2→g3 transitions force full replay
(`replay_*-1`) and produce 0 differences; overflow recovery is caught
(`caught=1`) and its subsequent run matches graph=0 with 0 differences.

## 5. Reproduction

```sh
export TMPDIR=build/tmp/r003f4c3 XDG_CACHE_HOME=build/cache FORTHBRAIN_LIBDIR=build
GF=~/local/gforth-1.0.2/bin/gforth-fast
MTL_DEBUG_LAYER=1 $GF experiments/r003f4c3-metal-deltanet-integration/forth/qualify-state-units.fs
# Default model in taps-custom / faults is Qwen3.5-0.8B; for 27B set:
#   G3_MODEL=$HOME/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf G3_WORKERS=10
MTL_DEBUG_LAYER=1 $GF experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-taps-custom.fs
MTL_DEBUG_LAYER=1 $GF experiments/r003f4c3-metal-deltanet-integration/forth/qualify-graph3-faults.fs
python3 experiments/r003f4c3-metal-deltanet-integration/tools/run_fault_phases.py
python3 experiments/r003f4c3-metal-deltanet-integration/tools/summarize_evidence.py
```
