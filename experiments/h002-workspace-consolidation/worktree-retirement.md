# H002 — Worktree Retirement Record

All retirements used ordinary **non-forced** `git worktree remove` after verifying
clean tracked/untracked Git state, branch reachability, and preservation of any
unique ignored build artifacts.

## Retired Worktrees

### 1. `~/dev/.worktrees/FORTHBrain/r002`

- Parent repository: `~/dev/FORTHBrain` (historical private archive)
- Branch: `research/m3-max-optimization-r002`
- HEAD commit: `0fc033800f7dcf74cbbf6a8e943dd3211779e384`
- Pre-retirement Git status: clean (zero tracked/untracked modifications; ignored `build/` and `__pycache__/` only)
- Size before retirement: ~179 MiB
- Ignored artifact audit:
  - `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (88 MiB): byte-identical duplicate of `FORTHBrain-public/build/models/SmolLM2-135M-Instruct-Q4_0.gguf` (SHA-256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`)
  - `build/r002c/` (4 files, 25,401 B) and `build/r002r/` (4 files, 19,984 B): 100% duplicated in `r002/experiments/`
  - `build/r002/` (78 unique non-archived files, 36,225,943 B): copied & SHA-256 verified to `build/retained/legacy-r002-build/` (segregated from public Git history)
  - `build/test-reports/` (14 unique non-archived files, 254,902 B): copied & SHA-256 verified to `build/retained/legacy-r002-test-reports/`
  - Remaining `build/*.dylib`, `build/*.o`, `build/*.s`, `build/gforth-cache-*`, `__pycache__/`: confirmed reproducible build products
- Removal: removed confirmed disposable `build/` and `__pycache__/`, then `git -C ~/dev/FORTHBrain worktree remove ~/dev/.worktrees/FORTHBrain/r002` (non-forced)
- Post-retirement verification:
  - `git -C ~/dev/FORTHBrain worktree list` lists only `~/dev/FORTHBrain` (`2e8ec09 [main]`)
  - Branch `research/m3-max-optimization-r002` retained at `0fc0338`
  - Branch `research/numerical-fidelity-r001` retained at `ee7126f`

### 2. `~/dev/.worktrees/FORTHBrain/r003`

- Parent repository: `~/dev/FORTHBrain-public` (canonical active repository)
- Branch: `research/metal-r003`
- HEAD commit: `326055fca51568ef17f5416cfa366e0f525ca811`
- Pre-retirement Git status: clean (zero tracked/untracked modifications; ignored `build/` and `__pycache__/` only)
- Size before retirement: ~150 MiB
- Ignored artifact audit:
  - `build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`: symlink to `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (target untouched)
  - `build/tmp/`: 11 files (2,988,973 B) duplicated in `experiments/r003bc-first-hybrid-inference/evidence/`; 19 unique diagnostic logs (44,709 B) copied & SHA-256 verified to `build/retained/legacy-r003-build-tmp/`
  - Remaining `build/*.dylib`, `build/*.o`, `build/*.s`, `build/tmp/r003bc/cache/`, `build/tmp/r003bc/native-only-libs/`, `__pycache__/`: confirmed reproducible build products
- Removal: removed confirmed disposable `build/` and `__pycache__/`, then `git -C ~/dev/FORTHBrain-public worktree remove ~/dev/.worktrees/FORTHBrain/r003` (non-forced)
- Post-retirement verification:
  - `git -C ~/dev/FORTHBrain-public worktree list` lists only `~/dev/FORTHBrain-public`
  - Branch `research/metal-r003` retained at `326055f` (and merged into local `main` at `51251e0`)

## Empty Container Directory Removed

- `~/dev/.worktrees/FORTHBrain` was empty after removing `r002` and `r003` and was removed with `rmdir`.
- Unrelated worktrees (`~/dev/.worktrees/freefall-instant-open`, `~/dev/.worktrees/freefall-securefield-remaining`) were untouched.

## Previously Known Legacy Paths Confirmed Absent

- `~/dev/FORTHBrain-r001` — absent
- `~/dev/FORTHBrain-r002` — absent
- `~/dev/.worktrees/FORTHBrain/r001` — absent
