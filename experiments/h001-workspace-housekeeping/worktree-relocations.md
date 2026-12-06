# H001 Worktree Relocations

Assignment: H001 — Repository, Worktree and Agent Workspace Housekeeping
Date: 2026-12-06

## Canonical layout (established)

- Canonical repository: `~/dev/FORTHBrain/`
- All FORTHBrain Git worktrees: `~/dev/.worktrees/FORTHBrain/<assignment-id>/`

Assignment identifiers are lowercase (examples: `r001`, `r002`, `r003`).

## Relocation performed: R002

| Item | Before | After |
|------|--------|-------|
| Worktree path | `/Users/<user>/dev/FORTHBrain-r002` | `/Users/<user>/dev/.worktrees/FORTHBrain/r002` |
| Branch | `research/m3-max-optimization-r002` | unchanged |
| HEAD | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | unchanged (verified after move) |
| Method | — | `git worktree move` (Git-aware; preserved Git metadata) |

After relocation:

```
$ git worktree list
/Users/<user>/dev/FORTHBrain                 da846f3 [main]
/Users/<user>/dev/.worktrees/FORTHBrain/r002 0fc0338 [research/m3-max-optimization-r002]
```

Registration health verified:
- `gitdir` pointer in `.git/worktrees/FORTHBrain-r002/gitdir` points to the new path.
- Worktree `.git` link resolves back to `.git/worktrees/FORTHBrain-r002`.
- `git status` clean; `git rev-parse HEAD` = expected R002 commit.
- Research assets accessible at new location:
  - `experiments/r002-m3-max-hardware-optimization/`
  - `experiments/r002c-hardware-research-corrections/`
  - `experiments/r002r-independent-hardware-review/`
  - `experiments/r002e-research-errata/` etc.

## Retirement performed: R001

- Worktree path removed: `/Users/<user>/dev/FORTHBrain-r001`
- Method: `git worktree remove` (normal, non-forced)
- Branch `research/numerical-fidelity-r001` **retained** at `ee7126f`.
- Verification before removal:
  - `git status` clean (only gitignored `build/` and `__pycache__`).
  - `main..research/numerical-fidelity-r001` = 0 commits (research fully merged into main history).
  - No active processes using the worktree.
  - R001 build artifacts examined: the R001.M v2 captures (`27b_pos0_hidden_v2.f32`, `27b_pos0_logits_v2.f32`) are byte-identical to canonical `build/r001m/` captures (sha256 `d6aa798f…`, `4c9707b1…`), and those sha256 values are documented in the committed `experiments/r001m-research-integration/remediation-results.md`. `build/r001_1/oracle.log` records the run that wrote the committed `r001_1_results.json`. No unique uncommitted or untracked work existed.
- `build/models` inside R001 were byte-identical duplicates of canonical `build/models` (verified by checksum) and are preserved in the canonical repository.

## Procedures for future worktrees

### Create
```
mkdir -p ~/dev/.worktrees/FORTHBrain
cd ~/dev/FORTHBrain
git worktree add -b <assignment-branch> ~/dev/.worktrees/FORTHBrain/<assignment-id> main
```
Use a meaningful assignment-specific branch name (e.g. `research/...` or `assignment-...`).

### Relocate
```
git worktree move ~/dev/.worktrees/FORTHBrain/<old-id> ~/dev/.worktrees/FORTHBrain/<new-id>
```
After any move, verify with `git worktree list` and `git rev-parse HEAD` inside the moved worktree. Do not move registered worktrees with ordinary filesystem moves.

### Retire
Only after:
1. All research is committed on the branch and, where applicable, integrated into main.
2. All unique uncommitted/untracked work is committed or archived.
3. No active process uses the worktree.
4. Research branch is preserved.

```
git worktree remove ~/dev/.worktrees/FORTHBrain/<assignment-id>
```
Never use `--force` for routine retirement. Retain the research branch.

## Path references affected

Historical archives under `experiments/*` that contain the original absolute
paths (`/Users/<user>/dev/FORTHBrain-r001` etc.) were intentionally left
unchanged (assignment requirement §5). Path relocations are documented here
only.

No tracked non-archive reference to `FORTHBrain-r002` or `FORTHBrain-r001`
exists outside the historical R001/R002 experiment archives.