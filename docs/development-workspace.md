# FORTHBrain Development Workspaces

This guide describes the FORTHBrain repository, worktree and temporary-artifact
layout. It is the operational companion to the policies in `AGENTS.md`.

## Canonical repository

```
~/dev/FORTHBrain/
```

`main` is the authoritative development branch. Inspect any configured local
remote explicitly with `git remote -v`; do not push without explicit owner
authorization.

## Worktrees

All FORTHBrain Git worktrees live under:

```
~/dev/.worktrees/FORTHBrain/<assignment-id>/
```

Lowercase assignment identifiers, for example:

```
~/dev/.worktrees/FORTHBrain/r001/
~/dev/.worktrees/FORTHBrain/r002/
~/dev/.worktrees/FORTHBrain/r003/
```

### Create a worktree

```sh
mkdir -p ~/dev/.worktrees/FORTHBrain
cd ~/dev/FORTHBrain
git worktree add -b <assignment-branch> ~/dev/.worktrees/FORTHBrain/<assignment-id> main
```

### Relocate a worktree

```sh
cd ~/dev/FORTHBrain
git worktree move ~/dev/.worktrees/FORTHBrain/<old-id> ~/dev/.worktrees/FORTHBrain/<new-id>
```

Always use `git worktree move` (not a plain filesystem move). Verify after
relocation:

```sh
git worktree list
git -C ~/dev/.worktrees/FORTHBrain/<id> status
git -C ~/dev/.worktrees/FORTHBrain/<id> rev-parse HEAD
```

### Retire a worktree

Retire only when research is fully committed/archived, the branch is retained,
no active process uses the worktree, and no unique work remains:

```sh
cd ~/dev/FORTHBrain
git worktree remove ~/dev/.worktrees/FORTHBrain/<assignment-id>
```

Research branches are retained indefinitely; a research branch does not require
a permanently checked-out worktree.

## Current worktree state

```
$ git worktree list
~/dev/FORTHBrain                 <main-tip> [main]
~/dev/.worktrees/FORTHBrain/r002 0fc0338 [research/m3-max-optimization-r002]
```

- `main` @ canonical repository
- `research/m3-max-optimization-r002` @ `~/dev/.worktrees/FORTHBrain/r002/`
- `research/numerical-fidelity-r001` retained as a branch (worktree retired by H001)

## Temporary artifacts

Temporary project-specific scripts, data, images, logs, captures and scratch
live under the current checkout's `build/`:

```
build/tmp/<assignment-id>/
├── scripts/     # one-off investigation scripts
├── data/        # intermediate data
├── images/      # screenshots / generated images
├── logs/        # temporary benchmark and diagnostic logs
├── captures/    # intermediate captures
└── scratch/     # disposable scratch
```

`build/` is gitignored. Each worktree owns its own `build/tmp/`; do not share
mutable scratch across worktrees.

## Permanent artifact locations

| Artifact | Location |
|----------|----------|
| Reusable research evidence (reproduction scripts, validated kernels, reports, measurements) | `experiments/<assignment-id>/` |
| Production tools with ongoing purpose | `tools/` (existing structure) |
| Durable regression tests | `tests/` |
| Model files | `~/dev/localGGUF/` (do not duplicate into worktrees) |
| Current user-facing documentation | `docs/` |
| Historical experiment documentation | remains in its original archive |
| Generated build artifacts / binaries / caches | `build/` (per existing conventions) |

## Temporary artifact cleanup policy

- One-off scripts, intermediate data, screenshots, captures, temporary
  benchmarks and disposable diagnostics → `build/tmp/<assignment-id>/`.
- Promote reproducibility-critical evidence into `experiments/<assignment-id>/`
  before finishing.
- Remove your own confirmed disposable temporary artifacts at assignment end.
- Preserve ambiguous artifacts (e.g. in `build/tmp/<assignment-id>/quarantine/`)
  rather than deleting.
- Never run `git clean -fdx`, `git reset --hard`, or unqualified recursive deletes;
  never delete unfamiliar untracked files or model weights.

## Research archival requirements

Reproduction scripts, validated experimental kernel sources, research reports,
summarized measurements and evidence required to reproduce published findings
belong under `experiments/<assignment-id>/`. Do not store important research
evidence exclusively in temporary storage.

## Reporting remaining workspaces

At assignment completion, report:

- Which worktrees remain active and which were retired/relocated.
- Research branches and tips.
- Any remaining temporary artifacts and their retention requirement.
- Whether the agent's worktree should remain active or be retired.

## Recovery drafts

`tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` are
recovery drafts that must remain byte-identical and untracked. Do not commit or
modify them.