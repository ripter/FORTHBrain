# FORTHBrain 011C — Sanitized Publication Repository Validation

**Target Repository:** `~/dev/FORTHBrain-public`  
**Original Canonical Repository:** `~/dev/FORTHBrain`  
**Equivalence Evidence:** [`history-equivalence-validation.json`](history-equivalence-validation.json)

---

## 1. History & Tree Equivalence Checks (`C_EXPORT` vs. `P_EXPORT`)

| Check | Result | Detail |
|---|---|---|
| **Commit count** | `220 == 220` | Exact 1-to-1 correspondence across complete ancestry |
| **DAG parent topology** | `true` (`topology_exact_match`) | Every commit parent maps identically from `C_EXPORT` to `P_EXPORT` |
| **Author & committer timestamps** | `true` (`timestamps_exact_match`) | Zero timestamp drift |
| **Commit subjects & messages** | `true` (`subjects_exact_match`) | Preserved verbatim |
| **Source & asset tree path set** | `3,139 == 3,139` | Zero dropped or extra files |
| **Untouched files (byte-identical SHA-1)** | `2,431 / 3,139` | All production Forth/ARM64 code, `README.md`, `LICENSE`, `docs/`, `site/`, `assets/`, and binary `.gz`/`.bin`/`.png`/`.ico` blobs |
| **Sanitized files (Category C)** | `708 / 3,139` | Syntax validated (`json.loads`, `ET.fromstring`, `compile`, `csv.reader`) with `0` errors |
| **Copyright attribution** | Retained | `Copyright (c) 2026 Chris Richards` in `LICENSE`, `THIRD_PARTY_NOTICES.md`, `README.md`, `site/` |

---

## 2. Reference, Isolation & Configuration Hygiene

- **References present (`git for-each-ref`):** ONLY `refs/heads/main` and `refs/heads/release/v0.1.0-alpha.1` (synchronized).
- **Tags:** `0` tags (`v0.1.0-alpha.1` deferred until independent MiniMax M4 final review passes).
- **Backup / replace / stash / reflog / alternates:** `0` backup refs, `0` replace refs, `0` stashes, reflogs expired (`--expire=now --all`), `git gc --prune=now --aggressive` completed, `.git/objects/info/alternates` absent (standalone object store).
- **Excluded research refs:** `research/numerical-fidelity-r001` and `research/m3-max-optimization-r002` absent from `~/dev/FORTHBrain-public`.
- **Protected recovery drafts:** `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` absent from `~/dev/FORTHBrain-public`.
- **Repo-local Git config:** `user.name = Chris Richards`, `user.email = 121869+ripter@users.noreply.github.com` (global `~/.gitconfig` untouched).
- **Remote (`git remote -v`):** `origin -> git@github.com:ripter/FORTHBrain.git` (old Codeberg remote absent).
