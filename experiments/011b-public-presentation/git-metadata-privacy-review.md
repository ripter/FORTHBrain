# FORTHBrain 011B — Historical Git Metadata Privacy Review

**Status:** **Publication Blocker Identified (Category D)**  
**History mutation performed in 011B:** **None** (canonical repository and commit hashes preserved verbatim).

---

## 1. Distinct Author & Committer Identities in Reachable History

Inspecting `git log --all --format='%an <%ae> | %cn <%ce>'` establishes **two** distinct identities across all reachable commits (`main`, `research/numerical-fidelity-r001`, `research/m3-max-optimization-r002`, and proposed `release/v0.1.0-alpha.1`):

1. **`<legacy-handle> <[redacted-personal-email]>`** *(masked; owner's personal Gmail address)*
   - Appears in **both Author and Committer** headers on **`213`+ commits** reachable from `main` / `release/v0.1.0-alpha.1` (and `217`+ across `--all`).
   - **Category D — Unapproved PII:** The owner authorized public attribution as **`Chris Richards`** and explicitly has **not** authorized disclosing personal email addresses.
2. **`MiniMax-M4 <noreply@minimax.local>`**
   - Appears in **both Author and Committer** headers on **`2` historical commits** (independent verification commits).
   - **Category B — Harmless technical metadata:** Non-routable `.local` placeholder address.

---

## 2. Scope Check: Metadata Only vs. File Content & Commit Messages

- **Commit messages:** `0` email addresses, `0` `/Users/` paths, and `0` `<legacy-handle>` handles appear in any commit subject or body.
- **File blobs (current `HEAD` & reachable history):** `0` occurrences of the owner's personal Gmail address appear in any tracked file or historical blob. (The only email string inside any blob is `noreply@minimax.local` cited in `011A`'s `publication-audit.md`.)
- **Conclusion:** The personal email exposure is **strictly confined to Git commit `author` and `committer` metadata headers**.

---

## 3. Why Neither Future Config Nor Branching Solves This

1. **Future `noreply` email is insufficient alone:** Setting a GitHub/Codeberg noreply address (e.g. `<id+username@users.noreply.github.com>`) in local repo config prevents personal email leaks in *future* commits, **not** in the `213+` historical commits already in history. *(Per assignment rules, global Git config was not modified.)*
2. **Creating `release/v0.1.0-alpha.1` does NOT conceal ancestors:** Because `release/v0.1.0-alpha.1` preserves full development ancestry (`main`), pushing `release/v0.1.0-alpha.1` exposes every ancestor commit object and its author/committer headers on the remote.

---

## 4. Recommended Minimal Remediation (Requires Explicit Owner Authorization)

To preserve the genuine `215+`-commit development sequence and `experiments/` archives while removing the personal Gmail address before any public push:

- **Recommended option (Non-destructive export mirror):**
  1. Leave `/Users/<user>/dev/FORTHBrain` (`main` and research branches) **completely intact** with original hashes preserved.
  2. Export a bare/mirror clone to a temporary publication staging directory and run **`git filter-repo --mailmap <mailmap-file>`** mapping `ripter <personal-email>` -> `Chris Richards <noreply-address>` (or `Chris Richards <public-project-noreply>`).
  3. Optionally strip/decide on Category C items (`<host>.local`, `h001` `<redacted-handle>` remote URL, pre-011A `/Users/<user>/` blobs) only if the owner wants them filtered too.
- **Tradeoff explicitly disclosed:** Rewriting author/committer headers changes **every historical commit SHA-1 hash** in the exported public mirror relative to the private canonical `main` branch (`9216312...`, etc.), and commit hashes cited inside historical `experiments/*/REPORT.md` files will match the canonical private repo rather than the remapped public mirror unless documented in a release mirror note.
- **Alternative if owner rejects any hash change:** An orphan/curated snapshot (not authorized unless explicitly chosen by the owner) would lose the genuine commit history.
