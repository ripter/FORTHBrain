# H002 — Workspace Consolidation, Safe Cleanup, and Single-Repository Policy

Assignment: H002
Date: 2026-12-20
Status: COMPLETE

## Summary

H002 independently audited every discoverable FORTHBrain repository, worktree,
temporary directory, cache, and untracked artifact; preserved all unique local
work and Git branches; retired both remaining legacy worktrees (`r002` and
`r003`) via ordinary **non-forced** `git worktree remove`; removed the
verified byte-identical untracked duplicate
`experiments/012a-adversarial-public-review:/`; integrated the completed
R003.A and R003.B/C experimental Metal backend (`research/metal-r003` @
`326055f`) into local `main` (`51251e0b`); validated both Metal integration
(**17/17 PASS**) and the full broad regression suite (**380/380 PASS**, 0
failures, 0 errors, 0 skips); and updated `AGENTS.md` and
`docs/development-workspace.md` to permanently discontinue routine parallel
worktree development.

No pushes, tags, deployments, or publication occurred. Owner-operated inference
services (`llama-server` on port 8081 and `acestep` on port 7860) were left
untouched.

## Starting and Integration Commits

- Starting `main` (published `v0.1.0-alpha.2`): `c6605c794962a5511eb15900fdac25a21bc7bc16`
- Starting `research/metal-r003`: `326055fca51568ef17f5416cfa366e0f525ca811`
- Metal integration merge commit on local `main`: `51251e0b55862c02729eaf729ee5ee0bbd01e67f`
- Historical private archive `~/dev/FORTHBrain`: preserved untouched (`main` @ `2e8ec092ec0724f5172a999e333e0efbc2513c88`; no private objects imported into public history)

## Discovered Workspaces & Dispositions

Full structured record: [`workspace-inventory.json`](workspace-inventory.json).

- `~/dev/FORTHBrain-public` — canonical active repository (**retained**)
- `~/dev/.worktrees/FORTHBrain/r003` (`research/metal-r003` @ `326055f`, 150 MiB) — **retired non-forced**; branch retained & merged into local `main`
- `~/dev/FORTHBrain` (24 GiB) — historical private archive (**retained untouched** per policy; recovery drafts untouched)
- `~/dev/.worktrees/FORTHBrain/r002` (`research/m3-max-optimization-r002` @ `0fc0338`, 179 MiB) — **retired non-forced**; branch retained in private repo
- `~/dev/FORTHBrain-r001`, `~/dev/FORTHBrain-r002`, `~/dev/.worktrees/FORTHBrain/r001` — confirmed already absent
- `~/dev/.worktrees/FORTHBrain` — empty after retirement, removed via `rmdir`
- Unrelated worktrees (`~/dev/.worktrees/freefall-*`) — untouched

## Branch Preservation & Worktree Retirement

Full records: [`branch-preservation.json`](branch-preservation.json), [`worktree-retirement.md`](worktree-retirement.md).

- Public repo retains `main`, `research/metal-r003` (`326055f`), `development/012-adversarial-review-remediation` (`c6605c7`), `release/v0.1.0-alpha.1` (`00cc7b7`), and `release/v0.1.0-alpha.2` (`c6605c7`).
- Private repo retains `main` (`2e8ec09`), `release/v0.1.0-alpha.1` (`2e8ec09`), `research/m3-max-optimization-r002` (`0fc0338`), and `research/numerical-fidelity-r001` (`ee7126f`).
- One unreachable commit (`69ec626c`) was observed via `git fsck` in `FORTHBrain-public` — an earlier pre-finalization `011E` draft superseded by `00cc7b7`.

## Cleanup, Retained Material & Redundant Duplicate

Full records: [`artifact-cleanup-manifest.json`](artifact-cleanup-manifest.json), [`retained-artifacts.md`](retained-artifacts.md), [`external-exceptions.md`](external-exceptions.md).

- **Untracked duplicate `experiments/012a-adversarial-public-review:/`**: SHA-256 fingerprint verified (`e9405ad17a48192cb8a941f8e01d4e82717e5c74972b13b8e6852136bc224128`); all 10 content files byte-identical to tracked `experiments/012a-adversarial-public-review/` plus 2 `.DS_Store` files. Manifest archived at [`evidence/012a-duplicate-manifest.json`](evidence/012a-duplicate-manifest.json). Removed redundant directory and updated `tools/release/release-policy.json` (`"protected_untracked": []`) and `docs/releasing.md`.
- **Retained under `build/retained/`** (gitignored, segregated from public Git history, SHA-256 manifested): **186 files, 82,989,498 bytes (~80 MiB on disk)** across `legacy-r002-build`, `legacy-r002-test-reports`, `legacy-r003-build-tmp`, `tmp-011d`, `tmp-012c`, `tmp-012d`, and `tmp-012e`.
- **Removed reproducible scratch**: `build/tmp/010a1/` (3.6 GiB regenerated synthetic GGUF test fixtures), legacy empty/disposable `build/tmp/` directories, and `r002`/`r003` disposable `build/` trees. Active test/build prerequisites (`build/models/`, `build/pinned-*`, `build/llama-*`, `build/scratch-009g3/`, `build/009i1/`, `build/009i2a1/`, `build/009i2a2/`, `build/gforth-cache-*`) were preserved.

## Disk Usage (Before vs After)

Full record: [`disk-usage.json`](disk-usage.json).

| Location | Before | After |
|---|---:|---:|
| `~/dev/FORTHBrain-public` | 4.8G | 1.3G |
| `~/dev/FORTHBrain-public/build` | 4.6G | 1.1G |
| `~/dev/FORTHBrain-public/build/tmp` | 3.6G | 104K |
| `~/dev/FORTHBrain-public/build/retained` | 0B | 80M |
| `~/dev/.worktrees/FORTHBrain/r002` | 179M | removed |
| `~/dev/.worktrees/FORTHBrain/r003` | 150M | removed |
| `~/dev/FORTHBrain` | 24G | 24G (retained) |
| Filesystem free (`/System/Volumes/Data`) | 103Gi | 107Gi |

Measured net project reduction: **~3.8 GiB** (consistent with the observed +4 GiB free space change).

## Validation Results

| Suite | Result | Evidence |
|---|---|---|
| Release infrastructure (`tools/release/tests`) | **26/26 PASS** (27.6s) | inline test log |
| Metal integration (15 R003.B/C focused tests + server smoke + chat smoke) | **17/17 PASS** | [`evidence/metal-integration-tests.json`](evidence/metal-integration-tests.json) |
| Full broad regression (`python3 -m unittest discover -s tests -p 'test_*.py' -v`) | **380/380 PASS** (2506.259s, 0 fail/err/skip) | [`evidence/broad-regression-summary.json`](evidence/broad-regression-summary.json) |
| Archive integrity (`c6605c7` and `326055f`) | verified | [`archive-integrity.json`](archive-integrity.json) |
| Owned PID cleanup (`build/tmp/h002/pids/`) | 0 live owned PIDs | verified via `tools/bench-pids.py` |

CPU remains the default backend (`fb-config` defaults to `0` = auto/CPU); Metal
is strictly opt-in (`--backend metal`, `FORTHBRAIN_CONFIG=metal`, or
`fb-use-metal`). Historical R003.A and R003.B/C evidence archives were not
modified.

## Updated Permanent Policy

`AGENTS.md` and `docs/development-workspace.md` now enforce the H002
single-repository workflow inside `~/dev/FORTHBrain-public/`:

1. Start from local `main`.
2. Branch as `feature/<name>`, `fix/<name>`, or `research/<name>`.
3. Implement and validate in `~/dev/FORTHBrain-public/` (no routine worktrees/clones/external scratch).
4. Commit completed changes and evidence; merge validated features/fixes to local `main`.
5. Keep `build/tmp/<assignment-id>/`, `build/cache/`, and `build/retained/` confined inside `build/`.
6. Publish only through the authorized tag-based release process.

## Outstanding Owner Decisions

- Whether to eventually archive or delete the preserved historical private repository `~/dev/FORTHBrain` (24 GiB). Not deleted by H002.
- Whether any retained items under `build/retained/legacy-r002-*` should be permanently archived into the private repository or removed later.
