# FORTHBrain Development Workspaces

This guide describes the FORTHBrain repository, branch workflow, and
temporary-artifact layout established by H002 and updated by H003 for the
canonical `~/dev/FORTHBrain` repository. It is the operational companion to
`AGENTS.md`.

## Canonical repository

```
~/dev/FORTHBrain/
```

`~/dev/FORTHBrain/` is the sole active FORTHBrain development repository.
`main` is the authoritative integration branch. Inspect configured remotes
explicitly with `git remote -v`; do not push without explicit owner
authorization.

Routine parallel worktree-based development is discontinued. Do not create new
worktrees, independent clones, forks, external research directories, or
external temporary project directories without explicit owner authorization.

The former two-repository arrangement was retired by H003. Do not create a
second FORTHBrain repository, clone, or worktree; historical material remains in
`experiments/` and the H003 migration evidence (`experiments/h003-canonical-repository/`).

## Branch workflow

1. Begin from current local `main`.
2. Create an appropriate branch:
   - `feature/<name>` — planned feature or optimization work
   - `fix/<name>` — bug fixes
   - `research/<name>` — exploratory research (may remain unmerged)
3. Implement and validate directly inside `~/dev/FORTHBrain/`.
4. Commit completed changes and meaningful evidence.
5. Merge validated feature/fix branches into local `main` via ordinary Git
   merge operations.
6. Begin the next assignment from local `main`.
7. Publish only through the separately authorized tag-based release process
   (`docs/releasing.md`).

Do not create a separate branch or worktree for every minor subtask.

## Repository-relative layout

```
FORTHBrain/
├── experiments/          # Permanent scientific evidence & archives
├── assets/               # Repository assets & visualizations
└── build/                # Gitignored reproducible outputs, caches, scratch
    ├── tmp/
    │   └── <assignment-id>/
    │       ├── pids/     # Owned process tracking (tools/bench-pids.py)
    │       └── ...       # Disposable scripts, logs, captures, checkpoints
    ├── cache/            # Shared tool caches (e.g. XDG_CACHE_HOME / libcc)
    └── retained/         # Unique local material retained during housekeeping
                          # (segregated from publishable Git history; manifested)
```

Verify that `build/` remains excluded by `.gitignore` before placing temporary,
cache, or retained artifacts there.

Where controllable, keep temporary and cache environment variables confined to
the canonical repository:

```sh
export TMPDIR="$PWD/build/tmp/<assignment-id>"
export XDG_CACHE_HOME="$PWD/build/cache"
```

Do not redirect system-wide settings or unrelated applications. External tools
such as macOS, Gforth, or coding harnesses may necessarily create
system-managed artifacts outside the repository; document those exceptions
instead of creating additional project-specific external scratch directories.

## Permanent artifact locations

| Artifact | Location |
|----------|----------|
| Reusable research evidence (reproduction scripts, validated kernels, reports, measurements) | `experiments/<assignment-id>/` |
| Production tools with ongoing purpose | `tools/` |
| Durable regression tests | `tests/` |
| Model files | `~/dev/localGGUF/` (read-only; do not move or duplicate) |
| Current user-facing documentation | `docs/` |
| Historical experiment documentation | remains in its original archive |
| Generated build artifacts / binaries / caches | `build/` |
| Retained unique local artifacts not yet suitable for publication | `build/retained/` (with `MANIFEST.json`) |

## Cleanup and assignment completion

- Place disposable scripts, logs, captures, test fixtures, and checkpoints in
  `build/tmp/<assignment-id>/`.
- Promote reproducibility-critical evidence into `experiments/<assignment-id>/`
  before finishing.
- Remove confirmed disposable temporary artifacts at assignment end.
- Preserve uncertain or unique local material under `build/retained/` with a
  documented manifest (never delete silently).
- Never run `git clean -ffdx`, `git reset --hard`, or unqualified recursive
  deletes; never delete unfamiliar untracked files or model weights.
- Verify at completion: commits, branch topology, `git status`, `git worktree list`,
  owned process cleanup (`build/tmp/<assignment-id>/pids/`), retained local
  artifacts, and confirmation that no unauthorized external project directories
  were created.
- Never assume a previous housekeeping report proves current workspace
  integrity.

## Historical note

Prior to H002 (December 2026), research worktrees were placed under
`~/dev/.worktrees/FORTHBrain/<assignment-id>/` against the former private and
public repositories. H002 verified and retired both remaining worktrees via
ordinary non-forced `git worktree remove`, retaining all research branches
intact. H003 then retired the former private archive and renamed the sole
public repository to `~/dev/FORTHBrain/`. See
`experiments/h002-workspace-consolidation/REPORT.md` and
`experiments/h003-canonical-repository/REPORT.md` for the full records.
