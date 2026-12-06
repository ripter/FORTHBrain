# H001 Recommended Future Housekeeping Procedure

Assignment: H001 — Repository, Worktree and Agent Workspace Housekeeping
Date: 2026-12-06

These procedures complement the permanent policies added to `AGENTS.md`.

## Periodic inventory (recommended: at each assignment boundary)

1. `git worktree list --porcelain` — confirm all registered worktrees are expected.
2. `git branch -avv` — confirm research branches and expected tips.
3. `git stash list` — confirm no orphaned stashes.
4. `git worktree prune --dry-run` — identify stale registrations.
5. `git fsck --no-reflogs --unreachable` — review any unreachable commits and
   confirm they are superseded, not lost work.
6. `git status` in canonical and each active worktree — confirm clean.
7. `find ~/dev/.worktrees/FORTHBrain -maxdepth 3 -type d` — confirm layout matches policy.

## Creating a research worktree

```
mkdir -p ~/dev/.worktrees/FORTHBrain
cd ~/dev/FORTHBrain
git worktree add -b <assignment-branch> ~/dev/.worktrees/FORTHBrain/<assignment-id> main
```

- Always check the branch out in the canonical worktree directory.
- Do **not** create worktrees directly under `~/dev/` or arbitrary paths.

## Committing research milestones

- Commit milestones on the assignment branch with descriptive messages.
- Archive reproducibility-critical evidence under `experiments/<assignment-id>/`
  before the assignment ends. Do not leave the only copy in `build/tmp/`.
- Use `build/tmp/<assignment-id>/` for one-off scripts, intermediate data,
  screenshots, captures, logs and disposable diagnostics.

## Relocating a worktree

```
git worktree move ~/dev/.worktrees/FORTHBrain/<old-id> ~/dev/.worktrees/FORTHBrain/<new-id>
```

Verify afterwards:
```
git worktree list
git -C ~/dev/.worktrees/FORTHBrain/<new-id> status
git -C ~/dev/.worktrees/FORTHBrain/<new-id> rev-parse HEAD
```

Never move a registered worktree with a plain `mv` when that would invalidate
Git metadata.

## Retiring a worktree

Retire only when **all** of the following hold:

1. Research fully committed on the branch; unique uncommitted/untracked work
   committed or archived.
2. Research branch retained (never delete unless explicitly authorized).
3. No active process uses the worktree (`lsof +D <path>`).
4. Cross-check for unique content (captures, evidence) before removal.

```
git worktree remove ~/dev/.worktrees/FORTHBrain/<assignment-id>
```

Do not use `--force` for routine retirement.

## Temporary artifact cleanup policy

- One-off scripts, intermediate data, images, logs, captures → `build/tmp/<assignment-id>/`.
- Delete your own confirmed disposable temporary artifacts at assignment end.
- Preserve useful evidence into `experiments/<assignment-id>/`.
- Ambiguous artifacts: preserve in `build/tmp/<assignment-id>/quarantine/` over deleting.
- Never run `git clean -fdx`, `git reset --hard`, or unqualified recursive deletes.
- Never delete unfamiliar untracked files or model weights.

## Research archival requirements

- Reproduction scripts, validated kernels, reports, summarized measurements and
  reproducibility-critical evidence: `experiments/<assignment-id>/`.
- Historical experiment documentation stays in its original archive.
- Do not store important research evidence exclusively in ignored/temporary storage.

## Reporting remaining workspaces

At assignment completion, an agent should report:

- Which worktrees remain active and which were retired/relocated this cycle.
- Research branches and tips.
- Any remaining temporary artifacts and their retention requirement.
- Whether the agent's worktree should remain active or be retired.

## Recovery drafts

The two recovery drafts (`tests/qwen27b-exec-009i2b.fs`,
`tests/qwen27b-generate-009i2b.fs`) must remain byte-identical and untracked.
Verify with the SHA-256 values recorded in `retained-artifacts.md`.