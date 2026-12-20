# H002 — External Artifact Exceptions & System-Managed Caches

This document lists external locations discovered during bounded H002 inspection
that were **not** created by H002 and remain outside `~/dev/FORTHBrain-public/`.

## Retained Historical Private Archive

| Path | Size | Reason Retained |
|---|---:|---|
| `~/dev/FORTHBrain` | ~24 GiB | Historical private repository archive (`main` @ `2e8ec09`, `research/m3-max-optimization-r002` @ `0fc0338`, `research/numerical-fidelity-r001` @ `ee7126f`). Preserves untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs`) and branding concept files. Do not delete without separate explicit owner approval. |

## Owner-Managed Model Library

| Path | Reason Retained |
|---|---|
| `~/dev/localGGUF/` | Read-only owner GGUF model library. Referenced via symlinks or `FORTHBRAIN_QWEN35_08B` / `FORTHBRAIN_QWEN38_27B`. Never moved or duplicated. |

## System-Managed / External Tool Locations (Not Project-Created External Scratch)

| Path | Size | Explanation |
|---|---:|---|
| `~/.cache/gforth` | 3.1 MiB | Pre-existing Gforth default libcc cache from earlier runs. All H002 and future runs pass `XDG_CACHE_HOME=~/dev/FORTHBrain-public/build/cache`. |
| `~/.local/share/gforth` | 436 KiB | Gforth interactive history file (managed by Gforth). |
| `~/.gforth` | 1.1 MiB | Pre-existing Gforth user `libcc-named` directory from prior tool installs. |
| `$TMPDIR/opencode` | — | Coding harness system-managed temp directory (also previously noted in H001). Not owned by H002; left untouched. |
| `$TMPDIR/com.apple.MetalPerformanceShadersGraph` | — | macOS Metal framework system-managed cache. |

## Discovery Coverage and Limitations

Inspected (bounded, targeted):
- `~/dev/` top-level entries matching `forth` (case-insensitive)
- `~/dev/.worktrees/` and `~/dev/.worktrees/FORTHBrain/`
- `git worktree list --porcelain` for both `FORTHBrain-public` and `FORTHBrain`
- `git branch -a -vv`, `git stash list`, `git remote -v`, `git fsck --no-reflogs --unreachable`
- `/tmp` and `$TMPDIR` filtered for `forth|r00|h00|metal|gforth|opencode`
- `~/.cache/gforth`, `~/.local/share/gforth`, `~/.gforth`
- `~/dev/FORTHBrain-public/build/` and `build/tmp/`
- Active processes (`ps aux` filtered for inference/Forth/Metal tools)

Not scanned (out of scope / unrelated personal data):
- Unrelated user directories (`~/Desktop`, `~/Documents`, `~/Downloads`, etc.)
- Unrelated repositories and worktrees (`~/dev/.worktrees/freefall-*`, `~/dev/crForth`, `~/dev/gforth`, `~/dev/pforth`, etc.)
- Other users' home directories or system caches beyond the filtered `/tmp` and `$TMPDIR` checks.
