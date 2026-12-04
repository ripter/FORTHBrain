# R001.M — Research remediation and integration

## Status

**Complete — remediation and local integration verified.**

The bounded defect identified by R001.R was corrected and covered by a focused
regression. The research branch was validated with the existing R001 numerical
contracts, the portable/native focused suites, a fresh complete 27B
position-zero reference-compatible pass, and the ordinary public 27B guard. The
research branch was then integrated locally into `main` with explicit merge
commits. The final integrated tree passed the focused checks, a fresh 27B
position-zero pass, and the broad regression: **218 attempted, 218 passed, 0
failed, 0 errors, 0 skipped**. See
[integration-results.md](integration-results.md) and
[regression-results.json](regression-results.json).

## Repository state

| Item | Value |
|---|---|
| Main engineering start | `b5e57b5c5318a06d4f6043dc75f5ee3031042860` |
| Research start | `02a97661f6402bd0a9f31d6d32abfd14d8561a32` |
| Research branch | `research/numerical-fidelity-r001` |
| Initial remediation commit | `605194624742e6523ce9154020b705173101f470` |
| Staging-buffer correction commit | `a0b4e5f64af63c45171eb6fd3f1b612695e8b7fd` |
| Research documentation commits | `805f05ce0af5696cbb48e4267c930ed4925787d4`; final `ee7126ffc97a78f2714d97830705cdd1efee555a` |
| Initial integration merge | `91d6d6be5b65f7cd984c065fce0af396dc44532f` (superseded) |
| Final integration merge commit | `ffbe44f03eb554fca3ffa4b3f3153810d2c478de` |
| Final integration archive commit | recorded in the completion handoff |

The main worktree contained two pre-existing untracked recovery drafts. Their
starting checksums were:

- `tests/qwen27b-exec-009i2b.fs`:
  `14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005`
- `tests/qwen27b-generate-009i2b.fs`:
  `4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1`

They are local user files and are not part of R001.M.

## Phase 1 — Remediation

R001.R found that the research change routed recurrent gated normalisation
through `op-silu-mul` with `up == dst`. The built-ins tolerate that alias, but the
established replacement contract did not require it. A legitimate replacement
that requires disjoint buffers was reached and rejected a real model step.

The correction stages the RMS-normalised value in the existing
`q35r-b-swiglu` scratch, which is dead until the FFN overwrites it later in the
same block. The dispatched operation therefore receives disjoint gate, up and
destination buffers without adding a second buffer. The allocation is widened to
`max(d_ff, value_dim) * 4` when necessary; both tested Qwen profiles have
`d_ff > value_dim`, so their historical scratch footprint and 27B allocation
accounting are unchanged. Defaults, reference-compatible selection, hooks,
invalidation, and all other operation contracts are unchanged. See
[remediation-results.md](remediation-results.md) and
[numerical-profile-contract.md](numerical-profile-contract.md).

A new regression rejects any aliased `gate`/`up`/`dst` submission and executes
real 0.8B model steps in both default portable and reference-compatible modes.
It fails when run against the pre-remediation source at `02a9766` and passes
after the correction.

Corrected integration-facing claims are in
[corrected-claim-summary.md](corrected-claim-summary.md). Historical R001
archives were not modified.

## Phase 2 — Focused validation

| Check | Result |
|---|---|
| Strict SiLU buffer regression | **1 passed, 0 failed, 0 skipped** |
| R001 numerical contracts (4 tests) | **4 passed, 0 failed, 0 skipped** |
| State validity, replay, hooks, operation selection | covered by the four R001 contracts; passed |
| `tests.test_qwen_native_009h` | **8 passed, 0 failed, 0 skipped** |
| `tests.test_qwen_recurrent_009f` + `tests.test_qwen_ssm_009h1` | **19 passed, 0 failed, 0 skipped** |
| Ordinary public 27B guard | **1 passed, 0 failed, 0 skipped** |
| Fresh 27B token 760, position 0, reference-compatible | hidden and all 248,320 logits byte-identical to the R001 reference capture |
| Final 27B default scratch | `650240`, unchanged from the historical contract |

The 27B check is position-zero only. It does not extend the multi-token claim.
F03 was not resolved and no numerical optimisation was attempted.

## Phase 3 — Integration

The authorised local integration used `git merge --no-ff`. The initial merge
`91d6d6b` passed focused checks, but the broad regression found one historical
allocation-accounting failure: a dedicated staging buffer changed 27B recurrent
scratch from `650240` to `674816`. That failed run is preserved. The correction
on the research branch reuses the dead FFN scratch (`q35r-b-swiglu`) and restores
the historical footprint. The final merge `ffbe44f` has parents `91d6d6b` and
`ee7126f`; no conflict occurred and none was resolved silently.

The final integrated tree passed:

- the new strict buffer regression;
- all four R001 numerical contracts;
- the ordinary public 27B guard;
- a fresh complete 27B position-zero reference-compatible pass with hidden and
  all 248,320 logits byte-identical to the R001 capture;
- the broad regression: **218 attempted, 218 passed, 0 failed, 0 errors,
  0 skipped**.

The integrated tree retains:

- ordinary numerical defaults;
- the opt-in reference-compatible profile;
- independently replaceable operations;
- backend and architecture independence;
- existing experimental 27B execution;
- the ordinary public 27B guard;
- all historical experiment archives.

The two pre-existing untracked recovery drafts retained their starting checksums
and remain untracked.

## Test accounting

Research phase:

- Passed: 33 focused checks/tests (1 new regression + 4 R001 contracts + 8
  native + 19 recurrent/SSM + 1 guard).
- Failed: 0.
- Skipped: 0.

Integrated focused phase:

- Passed: 6 tests (new regression + four R001 contracts + public 27B guard).
- Failed: 0.
- Skipped: 0.

Broad integrated regression:

- Passed: 218.
- Failed: 0.
- Errors: 0.
- Skipped: 0.

The superseded first integration broad run attempted 218 tests: 217 passed and
one failed on the historical scratch-accounting contract. That raw failure is
preserved and explained in [regression-results.json](regression-results.json).

## Deliverables

- [REPORT.md](REPORT.md) — this report
- [remediation-results.md](remediation-results.md)
- [integration-results.md](integration-results.md) — completed after merge
- [numerical-profile-contract.md](numerical-profile-contract.md)
- [corrected-claim-summary.md](corrected-claim-summary.md)
- [regression-results.json](regression-results.json) — completed after broad run
- [next-experiment.md](next-experiment.md)
- [archive-integrity.json](archive-integrity.json)

## Remaining limitations

- F03 remains unresolved in pure Forth at 16/19 positions under unchanged
  criteria; the 19/19 host-libm result is diagnostic only.
- Complete 27B byte identity is established at position zero, not at arbitrary
  multi-token positions.
- Reference compatibility is limited to the tested model, execution
  configuration and workloads.
- Mathematical accuracy advantages are limited to the tested operations,
  fixtures and oracle contracts.
- Native reference-compatible kernels are not implemented.
- Interactive experimental 27B chat is not part of R001.M.

The next engineering assignment is `009I.3`, interactive experimental 27B chat.
