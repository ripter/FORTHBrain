# R001.M — Integration results

## Integration boundary

The project owner authorised a local Git integration of
`research/numerical-fidelity-r001` into `main`. No remote push or publication was
performed.

| Item | Commit |
|---|---|
| Main engineering start | `b5e57b5c5318a06d4f6043dc75f5ee3031042860` |
| Research start | `02a97661f6402bd0a9f31d6d32abfd14d8561a32` |
| Initial remediation commit | `605194624742e6523ce9154020b705173101f470` |
| Staging-buffer correction commit | `a0b4e5f64af63c45171eb6fd3f1b612695e8b7fd` |
| Research documentation commits | `805f05ce0af5696cbb48e4267c930ed4925787d4`; final `ee7126ffc97a78f2714d97830705cdd1efee555a` |
| Initial integration merge | `91d6d6be5b65f7cd984c065fce0af396dc44532f` (superseded) |
| Final integration merge commit | `ffbe44f03eb554fca3ffa4b3f3153810d2c478de` |
| Final integration archive commit | recorded in the completion handoff |

The first merge used `git merge --no-ff` from `b5e57b5` and produced
`91d6d6b`. Focused checks passed, but the broad regression found one historical
allocation-accounting failure: the dedicated staging buffer changed the 27B
recurrent scratch from `650240` to `674816`. The correction on the research
branch reuses `q35r-b-swiglu`, which is dead until the FFN writes it, and widens
its allocation to `max(d_ff, value_dim)`. That restores the historical scratch
footprint while keeping gate, up and destination disjoint. The final merge
produced `ffbe44f` with parents `91d6d6b` and `ee7126f`. No conflict occurred
and none was resolved silently.

## Preserved local user files

The two pre-existing untracked recovery drafts in the main worktree were not
touched by the merge:

| File | Before and after SHA-256 |
|---|---|
| `tests/qwen27b-exec-009i2b.fs` | `14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005` |
| `tests/qwen27b-generate-009i2b.fs` | `4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1` |

They remain untracked and are not part of R001.M.

## Focused verification on the integrated tree

| Check | Result |
|---|---|
| New strict SiLU buffer regression | **1 passed, 0 failed, 0 skipped** |
| All four R001 numerical contracts | **4 passed, 0 failed, 0 skipped** |
| Ordinary public 27B guard | **1 passed, 0 failed, 0 skipped** |
| Focused combined run | **6 passed, 0 failed, 0 skipped** (22.167 s) |
| Fresh 27B token 760, position 0, reference-compatible on final `main` | hidden and all 248,320 logits byte-identical to the R001 reference capture |
| Final 27B default scratch | `650240`, unchanged from the historical contract |

The integrated-tree 27B check used only `q35m-use-reference-compatible`, with
`FORTHBRAIN_PORTABLE_CORE=1` and `FORTHBRAIN_LIBDIR` unset. The resulting
SHA-256 values match the R001 reference capture:

- hidden: `d6aa798f126f870976cecc9e9aeb6d548e5753cd34becdd0910b40603ad97b31`
- logits: `4c9707b1bb7649300b02020d40644781b19ef4dd51930f7658aa169f4650a30e`

This is position-zero evidence only.

## Broad regression

Command:

```sh
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Final result: **218 attempted, 218 passed, 0 failed, 0 errors, 0 skipped**
(`OK`, 1,449.235 s). The complete log is the local ignored artifact
`build/r001m/broad-unittest.log`
(`sha256 eb2095c103f056ec966521c58ccbce0427f9004d2f590f111be46b635cf394bf`).

The superseded first integration also ran the broad suite:
**218 attempted, 217 passed, 1 failed, 0 errors, 0 skipped**. The failure was
`test_qwen27b_block_execution_009i2a.TestQwen27bBlockExecution009I2A.test_07_target_allocation_accounting`,
which reported `SCRATCH=674816` against the historical `650240`. That raw failed
run is preserved as `build/r001m/broad-unittest-initial-failed.log`
(`sha256 73fbd52cffa18ca24150941b25065525e878c1b96af152baa1cda699f944e21d`).
It directly prompted the scratch-preserving correction. Details are in
[regression-results.json](regression-results.json).

## Archive integrity

All tracked files under `experiments/` present at each pre-integration history
were checked against the integrated tree using Git blob identities.

| Base history | Files checked | Missing | Changed |
|---|---:|---:|---:|
| Main start `b5e57b5` | 788 | 0 | 0 |
| Research start `02a9766` | 824 | 0 | 0 |

Path-sorted base-manifest SHA-256 values (Git blob IDs, not worktree bytes):

- main start: `5cf41181367831b3cca916a76b70c39224134838d8faec4c14671956327edaff`
- research start: `109c6009d25b67b69ba915cfccf483b4411d6ff37ec106e03ec9bb85876dc2ba`

The final tree contains 832 tracked experiment files: 829 at the final merge
plus the three new R001.M evidence files added by this archive commit. No
historical experiment archive was modified or deleted.

## Preserved contracts

The integrated engine retains:

- ordinary precision-preserving numerical defaults;
- the opt-in `q35m-use-reference-compatible` profile;
- independently replaceable operations and state invalidation;
- backend and architecture independence;
- existing experimental 27B execution;
- the ordinary public 27B guard;
- all historical experiment archives.

No model weights, generated binaries, private configuration or ignored build
artifacts were committed. The R001 harness copied into `build/r001_1/` for the
focused tests is an ignored local test dependency only.

## Remaining limitations

- F03 remains unresolved in pure Forth at 16/19 positions under unchanged
  criteria; the host-libm 19/19 diagnostic is not implemented.
- Complete 27B byte identity is established at position zero only.
- Reference compatibility is limited to the tested model, execution
  configuration and workloads.
- Mathematical accuracy advantages are limited to tested operations, fixtures
  and oracle contracts.
- Native reference-compatible kernels are not implemented.
- Interactive experimental 27B chat is deferred to `009I.3`.
