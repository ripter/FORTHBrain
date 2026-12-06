# H001 Retained Artifacts

Assignment: H001 — Repository, Worktree and Agent Workspace Housekeeping
Date: 2026-12-06

This document lists what H001 retained, why, and the exact preserved identities
used for later verification.

## Retained research branches

| Branch | Tip | Worktree |
|--------|-----|----------|
| `research/numerical-fidelity-r001` | `ee7126ffc97a78f2714d97830705cdd1efee555a` | retired (branch retained) |
| `research/m3-max-optimization-r002` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | retained at `~/dev/.worktrees/FORTHBrain/r002/` |

## Retained recovery drafts (must remain byte-identical and untracked)

| File | SHA-256 |
|------|---------|
| `tests/qwen27b-exec-009i2b.fs` | `14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005` |
| `tests/qwen27b-generate-009i2b.fs` | `4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1` |

These were verified byte-identical before H001 changes and remain untracked
(`git status` shows them as `??`). H001 did **not** commit them.

## Retained historical experiment archives

All 1331 tracked files under `experiments/` at HEAD were SHA-256 hashed; the
working tree is byte-identical to the HEAD tree (`git status -- experiments/`
clean). See `archive-integrity.json` in this directory.

## Retention of R002 research assets at the new worktree location

The relocated R002 worktree (`~/dev/.worktrees/FORTHBrain/r002/`) retains:

- `experiments/r002-m3-max-hardware-optimization/` (kernels, tools, evidence, integration recommendations)
- `experiments/r002c-hardware-research-corrections/` (architecture recommendations, acceptance tests)
- `experiments/r002r-independent-hardware-review/`
- `experiments/r002e-research-errata/`
- `experiments/r002p-hardware-research-preparation/`
- `experiments/r002s-m3-max-optimization-spike/`
- `experiments/r002v-claims-verification/`
- `experiments/r002b-benchmark-round/`

## Legacy temporary probes preserved in quarantine

77 one-off probe/scratch files that previously sat loose at the repository
`build/tmp/` root were consolidated (moved, not deleted) to:

`build/tmp/h001/quarantine/009i4r3-legacy-probes/`

Their evidence is committed under `experiments/009i4r3-pool-safety/evidence/`.
These paths are gitignored (`build/` ignore rule).

## R001 build content that was removed with the retired worktree

The retired R001 worktree directory contained generated build artifacts
(`build/`, 2.4G) whose research-relevant outputs are preserved:

- R001.M v2 captures byte-identical to canonical `build/r001m/` captures and
  documented in committed `experiments/r001m-research-integration/remediation-results.md`.
- `build/r001_1/oracle.log` records the run producing the committed
  `experiments/r001-numerical-fidelity/r001_1_oracle/r001_1_results.json`.
- `build/models/` were byte-identical duplicates of canonical `build/models/`
  (verified via SHA-256), so no model weights were lost.

## Retained for owner review

- Harness system temp directory `$TMPDIR/opencode` — left in place (includes
  unrelated `pytorch-mps-evaluation`); recent timestamps indicate possible
  concurrent use.
- `/tmp/forthbrain-docs-focused.log` — reproducible test log; disposable.