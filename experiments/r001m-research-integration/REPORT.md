# R001.M — Research remediation and integration

## Status

**Research remediation complete; local integration pending.**

The bounded defect identified by R001.R has been corrected and covered by a
focused regression. The research branch was validated with the existing R001
numerical contracts, the portable/native focused suites, a fresh complete 27B
position-zero reference-compatible pass, and the ordinary public 27B guard. The
authorized local integration into `main` and the broad regression run are
recorded in [integration-results.md](integration-results.md) after they occur.

## Repository state

| Item | Value |
|---|---|
| Main engineering start | `b5e57b5c5318a06d4f6043dc75f5ee3031042860` |
| Research start | `02a97661f6402bd0a9f31d6d32abfd14d8561a32` |
| Research branch | `research/numerical-fidelity-r001` |
| Remediation commit | `605194624742e6523ce9154020b705173101f470` |
| Staging-buffer correction commit | `a0b4e5f64af63c45171eb6fd3f1b612695e8b7fd` |
| Research documentation commit | recorded in integration-results |
| Integration commit | pending |
| Final integration archive commit | pending |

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
It fails on research HEAD `02a9766` and passes after the correction.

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

The 27B check is position-zero only. It does not extend the multi-token claim.
F03 was not resolved and no numerical optimisation was attempted.

## Phase 3 — Integration

Pending the authorized local merge. The intended integration is a local merge of
`research/numerical-fidelity-r001` into `main`, preserving both untracked
recovery drafts byte-for-byte and not pushing to any remote.

The integrated tree must retain:

- ordinary numerical defaults;
- the opt-in reference-compatible profile;
- independently replaceable operations;
- backend and architecture independence;
- existing experimental 27B execution;
- the ordinary public 27B guard;
- all historical experiment archives.

## Test accounting

Research phase only:

- Passed: 33 focused checks/tests (1 new regression + 4 R001 contracts + 8
  native + 19 recurrent/SSM + 1 guard).
- Failed: 0.
- Skipped: 0.

The broad integrated regression accounting is recorded separately in
[regression-results.json](regression-results.json).

## Deliverables

- [REPORT.md](REPORT.md) — this report
- [remediation-results.md](remediation-results.md)
- [integration-results.md](integration-results.md) — completed after merge
- [numerical-profile-contract.md](numerical-profile-contract.md)
- [corrected-claim-summary.md](corrected-claim-summary.md)
- [regression-results.json](regression-results.json) — completed after broad run
- [next-experiment.md](next-experiment.md)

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
