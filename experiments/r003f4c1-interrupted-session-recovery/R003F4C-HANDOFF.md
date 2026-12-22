# R003.F.4C Handoff — from the Recovery Session (R003.F.4C.1)

To the next session continuing the GPU-resident Gated DeltaNet & Conv1D work.

## Where things stand

Branch `feature/metal-deltanet-conv1d`, continuation commit = the current
branch tip (`git log --oneline -1`): the recovery content commits are
`8ddc414` → `eca5592` → `e6291b6` → `4c417a0`, followed only by trivial
documentation hash/duration records. Local `main` remains at `4d9b354`;
this branch is **not** merged and is intentionally unmerged.

**Read first:** `REPORT.md`, `CONV1D-QUALIFICATION.md`,
`DELTANET-FEASIBILITY.md`, `RECURRENT-STATE-DESIGN.md`, `REMAINING-WORK.md`
(this directory), then `experiments/r003f4c-metal-deltanet-conv1d/
OPERATION-INVENTORY.md`.

## State of the implementation

- Strict kernels exist, compile, and are **bit-exact qualified** at unit
  level: sigmoid, gate+decay, decay-from-g, conv1d+SiLU, commit_hist, L2
  (46/46 in `qualify-conv1d.fs`); DeltaNet (24/24 in `qualify-delta.fs`,
  including sequential/partial-batch/persistent-state).
- The exec graph has per-context Conv1D/DeltaNet state ownership with a
  qualified upload/download/reset lifecycle (repair history in
  RECURRENT-STATE-DESIGN.md §4 — do not reintroduce argument checks after
  locals binding).
- Production hooks exist as no-ops (`op-layer-linear-core`,
  `op-rec-state-*`); nothing is registered, so production numerics are
  unchanged (verified R4B regressions 14/14).
- `rmsnorm_head_f32_exact` and the 2-pass RMSNorm experiment are **not**
  qualified.

## How to run the qualification harnesses (from repo root)

```sh
python3 experiments/r003f4c1-interrupted-session-recovery/tools/run_conv1d_qualification.py \
        conv 300 experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs
python3 experiments/r003f4c1-interrupted-session-recovery/tools/run_conv1d_qualification.py \
        delta 300 experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-delta.fs
```

The driver confines TMPDIR/XDG_CACHE_HOME inside `build/`, records owned PIDs
via `tools/bench-pids.py`, and kills by identity only. Expected outputs:
`SUMMARY passed=46 failed=0 …` and `SUMMARY passed=24 failed=0 …`.

## Suggested next milestones (in order)

1. **DeltaNet fast-path guard work** (REMAINING-WORK §1): prove/bound the DD
   error budget including the summation-order difference, or restructure the
   reduction to the exact 4-chain order; extend randomized adversarial
   sweeps; archive counterexamples raw.
2. **`ssm_norm` (head-wise) qualification** for `rmsnorm_head_f32_exact`
   against the `op-ssm-norm` contract (use the 4B RMSNorm methodology).
3. **`op-layer-linear-core` integration design** + Metal backend
   registration, per-layer offsets, graph=3 fusion, taps, 0.8B F16 policy —
   see RECURRENT-STATE-DESIGN.md §5 and OPERATION-INVENTORY.md §4.
4. Only after (3): whole-model equivalence gates, then the R4B-style
   benchmark campaign (27B `graph=3` → target 17 waits/token).

## Discipline reminders

- Historical archives are byte-for-byte; rerun tools with redirected evidence
  (see `tools/run_r4b_focused_regressions_redirected.py` for the pattern).
- Do not relax numerical contracts; fallbacks may be made stricter, never
  looser. Failed attempts are preserved, labeled.
- The interrupted session's 11:06:41 edit to `qualify-conv1d.fs` is
  unreconstructable; the committed harness is a validated reconstruction.
- Keep invoked tools under `experiments/r003f4c1-interrupted-session-recovery/
  tools/` when they are general; experiment-specific harnesses live with the
  experiment.
