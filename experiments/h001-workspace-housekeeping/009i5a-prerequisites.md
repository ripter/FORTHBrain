# 009I.5A Handoff — Updated Repository Prerequisites

Prepared by H001 (workspace housekeeping). H001 did **not** implement 009I.5A.

## Updated prerequisites

| Prerequisite | Value |
|--------------|-------|
| New main starting commit after H001 | final main HEAD `f80c035e45e2b94840f5c563b9c07e4d37e00f7d` (H001 main; contains the full housekeeping deliverable; main was at `da846f3201be47561b40715b43b484be4ae579b1` when H001 began). Re-verify with `git rev-parse HEAD` in `~/dev/FORTHBrain` before starting 009I.5A. |
| R002 research worktree location | `~/dev/.worktrees/FORTHBrain/r002/` |
| Verified R002 research commit | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` (branch `research/m3-max-optimization-r002`) |
| R002.C architecture recommendations | `~/dev/.worktrees/FORTHBrain/r002/experiments/r002c-hardware-research-corrections/production-integration-architecture.md` and `candidate-qualification.md` |
| R002.C acceptance tests | `~/dev/.worktrees/FORTHBrain/r002/experiments/r002c-hardware-research-corrections/production-integration-acceptance-tests.md` and `tests/test_r002c_corrections.py` |
| Main-side R002.C references | `experiments/r002c-hardware-research-corrections/` is also reachable from `main` history via the R002.E errata commits; the research branch carries the complete archive |

## Workspace policy changes relevant to 009I.5A

1. Work at `~/dev/.worktrees/FORTHBrain/<assignment-id>/` — do not create a new
   FORTHBrain directory directly under `~/dev/`.
2. Temporary artifacts for 009I.5A go under `build/tmp/<assignment-id>/` in the
   **current checkout** (i.e.
   `~/dev/.worktrees/FORTHBrain/<assignment-id>/build/tmp/<assignment-id>/`).
3. Do not use the canonical repository's `build/tmp/` from an isolated research worktree.
4. Permanent/reusable research evidence goes under `experiments/<assignment-id>/`.
5. The retired R001 worktree no longer exists; R001 research branch remains
   available as `research/numerical-fidelity-r001`.

## Reproduction commands (canonical example)

```sh
# From the canonical repository, create a 009I.5A worktree on a new branch
cd ~/dev/FORTHBrain
git worktree add -b <branch> ~/dev/.worktrees/FORTHBrain/<assignment-id> main

# Verify the R002 research commit referenced by 009I.5A
git -C ~/dev/.worktrees/FORTHBrain/r002 rev-parse HEAD
# expect 0fc033800f7dcf74cbbf6a8e943dd3211779e384

# Confirm archived R002.C architecture + acceptance tests
ls ~/dev/.worktrees/FORTHBrain/r002/experiments/r002c-hardware-research-corrections/
```

## Scope restrictions carried forward

- Do not modify numerical contracts or neural computation code without a scoped 009I.5A mandate.
- Do not push or publish without explicit user authorization.