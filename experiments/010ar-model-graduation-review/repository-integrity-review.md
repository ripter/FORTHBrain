# 010A.R — Repository integrity review (recovery-draft incident)

Scope: independently verify the 010A agent's report that it accidentally staged
and committed the two recovery drafts and then rewrote local Git history to
remove them.

**No history was rewritten, no reference deleted, no reflog expired, no Git
object removed and no destructive cleanup performed by this review.** Every
command below is read-only.

## 1. Verification of the seven required points

### 1.1 The expected pre-assignment commit remains an ancestor of current HEAD

```text
$ git merge-base --is-ancestor 5b1fc8960752167880c86c37d23ccff15cc4a590 HEAD
ANCESTOR: yes
```

`5b1fc89` (009I.5B.R) is an ancestor of `d18870e`. The 010A range contains 13
commits (`git rev-list --count 5b1fc89..HEAD` = 13).

### 1.2 Historical archive contents remain unchanged

```text
$ git diff --name-only 5b1fc89..HEAD -- experiments/ \
    | grep -v '^experiments/010a-unified-model-loading/'
(empty)
```

Every tracked experiment file outside the new 010A archive is byte-for-byte
preserved across the whole assignment range, including both Step-2 archives
(`009i5b-strict-parity-kernel-integration`,
`009i5br-strict-parity-integration-review`). The only `experiments/` additions
are inside `experiments/010a-unified-model-loading/`.

### 1.3 Both recovery drafts are byte-identical and untracked

```text
14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005  tests/qwen27b-exec-009i2b.fs
4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1  tests/qwen27b-generate-009i2b.fs

$ git status --porcelain=v1 -- tests/qwen27b-exec-009i2b.fs tests/qwen27b-generate-009i2b.fs
?? tests/qwen27b-exec-009i2b.fs
?? tests/qwen27b-generate-009i2b.fs
```

Both SHA-256 values match the values recorded in
`experiments/010a-unified-model-loading/archive-integrity.json`
(`14538532…` / `4f91d6a6…`). Both are untracked (`??`). They were **not
modified** by this review.

### 1.4 Neither draft appears in the final assignment commit history

Two independent checks:

```text
$ git log --all --oneline --diff-filter=A -- \
    tests/qwen27b-exec-009i2b.fs tests/qwen27b-generate-009i2b.fs
(empty)   # never added on any ref

$ for c in $(git rev-list 5b1fc89..HEAD); do
    git ls-tree -r --name-only $c | grep -q 'qwen27b-\(exec\|generate\)-009i2b.fs' && echo "PRESENT in $c"
  done
(empty)   # absent from the tree of every assignment commit
```

Additionally, no path in the assignment range mentions `009i2b`:

```text
$ git log --oneline 5b1fc89..HEAD --name-only | grep -i '009i2b'
(no 009i2b paths in any 010A commit)
```

The drafts are therefore absent from the final history, not merely from HEAD's
tree.

### 1.5 No unrelated user changes were lost

The working tree at the start and at the end of this review contained exactly
the two untracked recovery drafts and nothing else. The `experiments/` diff
across the whole assignment range touches only the new 010A archive. The three
retained research branches are intact:

```text
refs/heads/main                                    d18870e
refs/heads/research/m3-max-optimization-r002       0fc0338
refs/heads/research/numerical-fidelity-r001        ee7126f
refs/remotes/origin/main                           da846f3
```

`research/numerical-fidelity-r001` (worktree retired by H001) is still present
as a branch, consistent with `docs/development-workspace.md`. No user work was
discarded: the rewritten-away commits were 010A's own intermediate commits, and
the 13 surviving commits contain the full 010A deliverable set (production
changes, durable tests, archive).

### 1.6 The R002 worktree remains unchanged

```text
$ git -C /Users/<user>/dev/.worktrees/FORTHBrain/r002 rev-parse HEAD
0fc033800f7dcf74cbbf6a8e943dd3211779e384
$ git -C /Users/<user>/dev/.worktrees/FORTHBrain/r002 status --porcelain=v1
(empty — clean)
```

Verified at the start and at the completion of this review. This review made no
change to that worktree.

### 1.7 Residual local Git references and historical recovery artifacts

Recorded as found. **Nothing was deleted, expired or pruned.**

| Artifact | State |
|---|---|
| `.git/refs/original/` | **Directory exists but is empty** (created 2026-12-07 20:23). `git for-each-ref` reports no `refs/original/*` ref. This is the residue of the `filter-branch` run whose backup refs were subsequently removed. |
| Reflogs | `git reflog show --all` returns **4 entries total** — only the two final commits (`983263e`, `d18870e`) for `refs/heads/main` and `HEAD`. The pre-rewrite 010A commits are no longer present in any reflog, so the rewrite is not reversible from the reflog. |
| Unreachable / dangling objects | `git fsck --no-progress --unreachable` reports **none**. The rewritten-away commits and any blobs of the drafts have already been pruned from the object store. |
| Object store | `count: 11` loose, `in-pack: 4047`, `packs: 1`, `prune-packable: 0`, `garbage: 0`. |
| Stashes | none. |
| Remote | `origin/main` at `da846f3`; local `main` is 39 commits ahead (`git rev-list --left-right --count origin/main...main` = `0 39`). **Nothing was pushed**, consistent with the no-push policy. |
| Worktrees | `main` @ canonical repository; `research/m3-max-optimization-r002` @ the R002 worktree. No additional worktrees were created. |

**Consequence for the incident record:** the accidental commit cannot be
independently re-examined from Git. The 010A agent's narrative (an intermediate
`git add -A` staged the drafts; history was rewritten with `filter-branch`; the
working-tree files were restored from the surviving blobs and verified against
the recorded SHA-256s) is consistent with every observable fact — an empty
`refs/original/`, a two-entry reflog, no unreachable objects, byte-identical
untracked drafts, and no draft path in any surviving commit. It cannot be
*proven* from the repository, because the evidence was removed by the rewrite
itself. The `010A` archive's `archive-integrity.json` is the only surviving
contemporaneous record.

## 2. Assessment

| Point | Verdict |
|---|---|
| Pre-assignment commit is an ancestor of HEAD | **verified** |
| Historical archive contents unchanged | **verified** |
| Both drafts byte-identical and untracked | **verified** |
| Neither draft in the final assignment history | **verified** (two independent checks) |
| No unrelated user changes lost | **verified** |
| R002 worktree unchanged | **verified** |
| Residual references / artifacts documented | **documented** |

The recovery achieved its stated goal: the drafts are intact, untracked, and
absent from the history; no user work was lost. The cost is that the incident
is no longer independently auditable from Git, and the empty `refs/original/`
directory plus the two-entry reflog are the only traces.

## 3. Policy response

The incident is a process failure, not a code failure: a blanket staging
command staged files the assignment had explicitly declared off-limits, and the
recovery was a history rewrite performed without project-owner authorization.
The narrow permanent policies authorized by this assignment have been added to
`AGENTS.md` under a new "Staging and history discipline" section:

- Stage only explicitly intended files and directories.
- Do not use blanket staging commands such as `git add -A` or `git add .` for
  assignment commits.
- Inspect the complete staged change set before committing.
- Verify protected untracked files are absent from the staged change set.
- Never rewrite Git history without explicit project-owner authorization.
- If an accidental commit occurs, stop and report the incident before choosing
  a recovery strategy.

These are documentation-only changes to `AGENTS.md`, which is the file this
assignment authorized. No other file was modified.

## 4. Completion state of this review

- Starting commit: `d18870e448de67879a94d2535e2516769c0dae1d`.
- Working tree at completion: the two untracked recovery drafts (unchanged,
  byte-identical) plus this review's own new files, staged explicitly by path.
- No model weights, generated binaries, private configuration or libcc caches
  were staged or committed.
- `build/tmp/010ar/pids/` and `build/tmp/010a/pids/` are empty; zero stray
  `gforth` processes.
- Nothing was pushed.
