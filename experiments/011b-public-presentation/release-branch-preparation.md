# FORTHBrain 011B — Release Branch Preparation (`release/v0.1.0-alpha.1`)

**Proposed release version:** `v0.1.0-alpha.1` *(subject to final owner approval)*  
**Proposed release branch:** `release/v0.1.0-alpha.1` *(created locally at the reviewed `011B` completion commit on `main`)*  
**Publication status:** **LOCAL PREPARATION ONLY — BLOCKED FOR EXTERNAL PUBLICATION**

---

## 1. Ancestry & Branch Verification

- **Expected starting `main` commit:** `9216312e3473c6376f7e85d7cde9bd4141e1b5fa` (verified).
- **Required verified ancestors:**
  - `d9cd09ced3673a169201a8690c039670cc334ba2` (`009I.6.R2`, local Qwen4 release-claims audit)
  - `4dc2180b047c4ff56a549663849e4a729974c257` (`009I.6.R`, MiniMax-M4 independent CPU verification)
  - `b986f5661a6c65921f27caec1127ef951031f41b` (`009I.6`, native elementwise implementation)
- **R002 research worktree:** `/Users/<user>/dev/.worktrees/FORTHBrain/r002/` preserved untouched at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`.
- **Protected recovery drafts:** `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` preserved byte-identical and untracked.
- **Branch creation discipline:**
  - Verified `refs/heads/release/v0.1.0-alpha.1` did **not** exist prior to creation.
  - Created via non-destructive `git branch release/v0.1.0-alpha.1 HEAD` (retaining full development ancestry, leaving `main` checked out and untouched).
  - **No** force operations, **no** orphan snapshot, **no** history rewrite, **no** Git tag, **no** `git push`.

---

## 2. Outstanding Publication Gates

Even though technical release engineering (`011A`) and public presentation (`011B`) are complete, `release/v0.1.0-alpha.1` **MUST NOT be pushed publicly** until:

1. **Category D privacy remediation:** Historical `ripter <personal-gmail>` author/committer headers across `213+` reachable commits are resolved via an owner-authorized mailmap/filter-repo export (or explicit alternative approved by Chris Richards).
2. **Category C owner review:** Owner confirms disposition of `<host>.local` (`002`/`003`/`003a`), `ps` app lists (`001a`–`003a`), `h001` `<redacted-handle>` remote URL, and `experiments/` `/Users/<user>/` paths.
3. **Open release decisions (`owner-decisions.md`):** Final version/branch name, logo/visual identity, domain/repo host, public security contact, and final announcement wording.
4. **Independent final release review:** Recommended scope documented in [`final-review-handoff.md`](final-review-handoff.md).
