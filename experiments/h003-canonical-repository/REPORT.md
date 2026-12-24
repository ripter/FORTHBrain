# H003 — Canonical Repository Migration

Date: 2026-12-24
Status: COMPLETE

## Summary

The former private archive `~/dev/FORTHBrain` was deleted at the owner's
request and the former public repository `~/dev/FORTHBrain-public` was renamed
to `~/dev/FORTHBrain`. H003 updated the active workspace policy and paths,
repaired active build caches and Metal/native artifacts, reran build,
real-model chat, release-infrastructure and site validations, audited surviving
backup material, and archived this record. Historical experiment archives under
`experiments/` were not modified; the only experiment-tree change is this new
`experiments/h003-canonical-repository/` directory.

No push, tag, release, publication, deployment, or other development assignment
was performed. The owner-operated `llama-server` was not touched.

## Starting State

* Canonical path after rename: `~/dev/FORTHBrain`.
* Starting commit: `e76a2870e13d06ca9eb7a95ce994c872639b2311` (`main`, clean).
* Git remote: `git@github.com:ripter/FORTHBrain.git`.
* Single worktree: `/Users/chrisrichards/dev/FORTHBrain`.
* `~/dev/FORTHBrain-public` was absent; the old private archive was absent.

## Changes

* `AGENTS.md`: canonical repository set to `~/dev/FORTHBrain`; all development,
  experiments and temporary project artifacts must stay inside it; retained
  ordinary feature branches with no new worktrees/clones; recorded H003
  retirement of the two-repository arrangement.
* `docs/development-workspace.md`: updated canonical path, branch workflow,
  repository tree name, and historical note; documented H003 retirement.
* `PUBLICATION-CHECKLIST.md`: updated active owner commands from
  `FORTHBrain-public` to `FORTHBrain`.
* No active docs, source, configuration, tools, scripts, launchers or tests
  outside `experiments/` and historical build scratch contain
  `FORTHBrain-public` after the update.

## Build / Cache / Path Repair

* Active Gforth caches: updated 558 generated cache files under
  `build/cache`, `build/gforth-cache-009`, `build/gforth-cache-010` and
  `build/gforth-cache-010b` (646 scanned; 0 stale `FORTHBrain-public` strings
  remain in active caches).
* Clang module cache under `build/cache/clang-modules` was stale/corrupt after
  the rename and was rebuilt.
* `build/libforthbrain_metal.dylib` had an old-path install name; the native and
  Metal builds were rebuilt from the renamed root. All active `build/*.dylib`
  install names now use `/Users/chrisrichards/dev/FORTHBrain`, with zero stale
  old-root install names.
* Model symlinks in `build/models/` point to the read-only
  `~/dev/localGGUF/` library and resolve correctly.
* Active symlink audit: 0 broken symlinks and 0 symlinks to the old root.
* Historical/disposable build material under `build/retained/` and
  `build/tmp/` still contains 44 files with old-path log/reference text; these
  are historical or disposable, not active components. Historical experiment
  archives are untouched.

## Historical Backup / Recoverability Audit

H002 recorded that the deleted private repository contained branches:

* `main` at `2e8ec092ec0724f5172a999e333e0efbc2513c88` (also
  `release/v0.1.0-alpha.1`);
* `research/m3-max-optimization-r002` at
  `0fc033800f7dcf74cbbf6a8e943dd3211779e384`;
* `research/numerical-fidelity-r001` at
  `ee7126ffc97a78f2714d97830705cdd1efee555a`;
* recovery drafts preserved in that directory.

A search of the home tree found no FORTHBrain `.bundle`, `.tar`, `.tgz` or
`.zip` archive, no Time Machine/local snapshots, and no alternate
FORTHBrain repository/worktree. Those three private commit hashes/refs are
absent from the surviving repository's Git object database. Therefore the
deleted private repository's unique research branches and recovery drafts do
not remain recoverable from any discovered copy; only material independently
present in the surviving repository remains.

## Validation Results

| Check | Result | Evidence |
|---|---|---|
| Native build (`bench/build-engine.sh`) | PASS — 16 Forth-authored ARM64 engine libraries | `evidence/native-build.log` |
| Metal build (`make -B metal-build`) | PASS — exit 0 | `evidence/metal-build.log` |
| Bounded real-model chat smoke | PASS — Qwen3.5-0.8B graph=4 Metal, `rec_kernel=opt`, 4-token bound, clean `/quit` exit 0 | `evidence/metal-chat-smoke.log` |
| Release infrastructure tests | PASS — 26/26 | `evidence/release-infrastructure-tests.log` |
| Static site validation | PASS — 300 links checked | `evidence/site-validation.log` |
| Publication validator for alpha.2 | Not applicable to post-alpha.2 HEAD; release infrastructure tests pass | noted in `evidence/workspace-audit.json` |
| Git remote | `git@github.com:ripter/FORTHBrain.git` | `evidence/workspace-audit.json` |
| Worktree state | single worktree `/Users/chrisrichards/dev/FORTHBrain` | `evidence/workspace-audit.json` |
| Historical experiment archives | 0 tracked historical experiment files changed | `archive-integrity.json`, `evidence/workspace-audit.json` |

## Permanent Workspace Policy

All future FORTHBrain development, experiments, tests, generated artifacts,
build outputs, caches, temporary scratch and archived evidence must stay
inside `~/dev/FORTHBrain`. Work uses ordinary feature branches; do not create
additional worktrees, clones or external project directories.
