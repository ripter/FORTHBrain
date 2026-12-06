# H001 — Repository, Worktree and Agent Workspace Housekeeping

Assignment: H001
Model: DeepSeek V4 Flash Latest (OpenRouter `~deepseek/deepseek-v4-flash-latest`)
Date: 2026-12-06
Status: COMPLETE

## Scope

Workspace organization and agent housekeeping policies only. No neural
computation code, numerical contracts, hardware optimization, model files, or
repository architecture were changed. 009I.5A was not implemented. Nothing was
pushed or published.

## Summary of results

- Canonical repository verified at expected main HEAD `da846f3` (unchanged by
  H001 except for the new housekeeping commit, documentation and policies).
- R002 research worktree relocated to `~/dev/.worktrees/FORTHBrain/r002/`,
  branch `research/m3-max-optimization-r002` at expected commit `0fc0338`.
- R001 research worktree retired (normal `git worktree remove`) after verifying
  research fully committed and no unique work existed; branch
  `research/numerical-fidelity-r001` retained at `ee7126f`.
- No independent clones/forks discovered. One harness system-temp area and one
  system-tmp log inventoried and left in place for owner review.
- 77 loose legacy probe files consolidated into
  `build/tmp/h001/quarantine/009i4r3-legacy-probes/` (preserved, not deleted).
- Historical archives verified byte-identical (1331 tracked experiment files).
- Recovery drafts verified byte-identical and remain untracked.
- New permanent workspace policies added to `AGENTS.md`; new developer
  workspace guide added under `docs/`.

## Workspaces discovered

| Workspace | Type | Disposition |
|-----------|------|-------------|
| `~/dev/FORTHBrain` | canonical repository | retained |
| `~/dev/FORTHBrain-r001` | registered git worktree | retired (branch retained) |
| `~/dev/FORTHBrain-r002` | registered git worktree | relocated to `~/dev/.worktrees/FORTHBrain/r002` |
| `$TMPDIR/opencode` | harness system temp | left in place (owner review) |
| `/tmp/forthbrain-docs-focused.log` | stale test log | left in place (disposable) |

## Final directory structure

```
~/dev/
├── FORTHBrain/                    # canonical (main @ da846f3 + H001 commit)
└── .worktrees/
    └── FORTHBrain/
        └── r002/                  # R002 research worktree @ 0fc0338
```

Inside the canonical checkout, `build/tmp/h001/` provides the canonical
temporary-artifact area (scripts/, data/, images/, logs/, captures/, scratch/,
quarantine/).

## Worktrees

- Relocated: R002 → `~/dev/.worktrees/FORTHBrain/r002/` (`git worktree move`).
- Retired: R001 (`git worktree remove`, non-forced).

## Branches preserved

- `research/numerical-fidelity-r001` @ `ee7126f` (branch retained; worktree retired).
- `research/m3-max-optimization-r002` @ `0fc0338` (branch and worktree retained).

## Independent copies discovered

None. All FORTHBrain directories under `~/dev/` were the canonical repo and its
two registered worktrees.

## Unique work preserved

- R002 research branch (8 unique commits) fully preserved.
- R001 research fully merged into main history; no unique uncommitted/untracked
  work existed (checked R001.M v2 captures byte-identity and oracle log).
- Model weights preserved: R001 `build/models` were byte-identical duplicates
  of the canonical `build/models` and remain in the canonical repository.

## Temporary artifacts

- 77 legacy probe files consolidated into `build/tmp/h001/quarantine/…`.
- No files removed from the harness system temp (recent timestamps suggest
  possible concurrent use).

## Confirmed disposable artifacts removed

None beyond the retired R001 worktree directory (see above). No `git clean`,
`git reset --hard`, or unqualified deletes were used.

## Remaining artifacts requiring owner review

- `$TMPDIR/opencode` harness system temp (includes unrelated
  `pytorch-mps-evaluation`).
- `/tmp/forthbrain-docs-focused.log` (disposable).

## Measured disk space reclaimed

`df` on `~/dev`: 206Gi free before R001 retirement → 209Gi free after
(≈ 3 GiB reclaimed; R001 worktree measured at 2.5G). Reported as measured with
`df -h` before/after and `du -sh` of the removed directory. No other deletions
occurred.

## Historical archive integrity

1331 tracked files under `experiments/` SHA-256 hashed at HEAD and compared to
the working tree — byte-identical, 0 changed. See `archive-integrity.json`.

## Recovery draft integrity

| File | SHA-256 | Status |
|------|---------|--------|
| `tests/qwen27b-exec-009i2b.fs` | `14538532…45005` | byte-identical, untracked |
| `tests/qwen27b-generate-009i2b.fs` | `4f91d6a6…2fde1` | byte-identical, untracked |

## AGENTS.md policies added

Canonical repository, worktree location, temporary-file location, worktree
isolation, permanent evidence, assignment completion, worktree retirement, and
safety policies. Existing model-authorization, Git discipline and archive
preservation requirements preserved.

## Deliverables in this directory

- `REPORT.md` (this file)
- `workspace-inventory.json`
- `branch-preservation.json`
- `worktree-relocations.md`
- `artifact-cleanup-manifest.json`
- `retained-artifacts.md`
- `archive-integrity.json`
- `directory-layouts.md` (before-and-after)
- `future-housekeeping-procedure.md`
- `009i5a-prerequisites.md`

## 009I.5A prerequisites

See `009i5a-prerequisites.md`. Key facts:

- H001 main HEAD containing the full housekeeping deliverable (new main starting commit for 009I.5A): final main `3cdd62f312a7470f56b8d679a01a57d18101e98a`. Verify with `git rev-parse HEAD` before starting 009I.5A.
- R002 research commit: `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- R002 worktree: `~/dev/.worktrees/FORTHBrain/r002/`.
- R002.C architecture: `experiments/r002c-hardware-research-corrections/production-integration-architecture.md`.
- R002.C acceptance tests: `experiments/r002c-hardware-research-corrections/production-integration-acceptance-tests.md` (+ `tests/test_r002c_corrections.py`).
- New worktrees must be created at `~/dev/.worktrees/FORTHBrain/<assignment-id>/`.

## Final Git status

Canonical repository working tree clean except the two recovery drafts
(untracked, as required). See commit summary in the final report.