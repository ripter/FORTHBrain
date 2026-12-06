# H001 Before-and-After Directory Layouts

Assignment: H001 — Repository, Worktree and Agent Workspace Housekeeping
Date: 2026-12-06

## Before

```
~/dev/
├── FORTHBrain/                 # canonical repository, main @ da846f3, 18G (build/)
├── FORTHBrain-r001/            # registered worktree, research/numerical-fidelity-r001 @ ee7126f (2.5G)
└── FORTHBrain-r002/            # registered worktree, research/m3-max-optimization-r002 @ 0fc0338 (179M)

Additional FORTHBrain-related artifacts found:
├── $TMPDIR/opencode/           # harness temp: empty scaffolds, cmake junk, small diagnostics (447M incl. unrelated)
└── /tmp/forthbrain-docs-focused.log

Inside canonical build/:
└── build/tmp/                  # 77 loose one-off probe/scratch files at tmp root (308K)
```

## After

```
~/dev/
├── FORTHBrain/                 # canonical repository, main @ da846f3 (unchanged HEAD; policy + docs updated by H001)
└── .worktrees/
    └── FORTHBrain/
        └── r002/               # relocated R002 worktree, research/m3-max-optimization-r002 @ 0fc0338 (unchanged HEAD)

Removed:
├── FORTHBrain-r001/            # retired (git worktree remove); branch retained

Inside canonical build/:
└── build/tmp/
    └── h001/                   # new canonical per-checkout temp area for H001 assignments
        ├── scripts/
        ├── data/
        ├── images/
        ├── logs/
        ├── captures/
        ├── scratch/
        └── quarantine/
            └── 009i4r3-legacy-probes/   # 77 preserved legacy one-off probes

Unchanged (outside scope):
├── $TMPDIR/opencode/           # retained - active harness temp
└── /tmp/forthbrain-docs-focused.log
```

## Registered worktrees before → after

| Worktree | Before | After |
|----------|--------|-------|
| main | `~/dev/FORTHBrain` | `~/dev/FORTHBrain` |
| R001 | `~/dev/FORTHBrain-r001` | retired |
| R002 | `~/dev/FORTHBrain-r002` | `~/dev/.worktrees/FORTHBrain/r002` |

## Branches before → after

| Branch | Before | After |
|--------|--------|-------|
| main | da846f3 | da846f3 (plus new H001 commit) |
| research/numerical-fidelity-r001 | ee7126f (worktree) | ee7126f (branch only, no worktree) |
| research/m3-max-optimization-r002 | 0fc0338 (worktree) | 0fc0338 (relocated worktree) |
| origin/main | da846f3 | da846f3 |