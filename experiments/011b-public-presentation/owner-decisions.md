# FORTHBrain 011B — Owner Decisions Required Before Publication

The project owner has **already decided** (and this assignment implements without re-asking):
- Publish complete genuine development history (conditional on privacy verification), rather than a curated snapshot.
- Keep `main` as primary development branch and prepare a dedicated local release branch (`release/v0.1.0-alpha.1` proposed).
- Retain the MIT license with `Copyright (c) 2026 Chris Richards`.
- Disclose extensive AI-assisted development, participating models, and tracked expenditure (`AI-DEVELOPMENT.md`, `docs/development-costs.*`).
- Defer Metal GPU and Qwen4 inference until after initial public release preparation.

---

## Remaining Decisions Requiring Owner Confirmation / Action

| # | Decision Item | Provisional / Recommended Choice | Notes |
|---|---|---|---|
| 1 | **Historical Git metadata privacy remediation (PUBLICATION BLOCKER)** | Export a non-destructive public mirror via `git filter-repo --mailmap` replacing `ripter <personal-gmail>` with `Chris Richards <public-noreply>` | Required before pushing any full-history public branch (`213+` commits carry personal Gmail in author/committer headers; see `git-metadata-privacy-review.md`). Changes commit hashes in the public mirror while leaving canonical `main` intact. |
| 2 | **Category C identifying metadata disposition** | Retain `experiments/` as-is OR include in `filter-repo` blob scrub | Decide whether `<host>.local` (`002`/`003`/`003a`), `ps` app lists (`001a`–`003a`), `<redacted-handle>` Codeberg remote (`h001`), and `/Users/<user>/` paths in `experiments/` are acceptable in the public mirror. |
| 3 | **Final release version & branch name** | `v0.1.0-alpha.1` / `release/v0.1.0-alpha.1` | Local branch created; no tag or remote push performed. |
| 4 | **Final logo & visual identity** | Concept 1 (Stack Lattice, `assets/branding/`) | Three concepts presented (`concept-1`, `concept-2`, `concept-3`); all provisional until owner selection. |
| 5 | **Final domain name & static host** | None registered yet (`site/` uses empty `BASE_URL`) | Confirm whether to register a domain (`CNAME` omitted) and deploy `site/` (e.g., GitHub Pages). |
| 6 | **Public GitHub repository / organization** | Blank in `site/config.js` & `.github/ISSUE_TEMPLATE/config.yml` | Confirm target public URL and update `REPO_URL` / issue config link before launch. |
| 7 | **Public security & support contact** | Private vulnerability advisories + designated email (`SECURITY.md`) | Currently marked as an open release decision; do not invent an email. |
| 8 | **Final announcement wording & publication date** | Drafts in `docs/announcements/` & `docs/releases/v0.1.0-alpha.1.md` | Review Bluesky thread, `r/Forth` post (full/short), and verify current `r/Forth` rules before manual submission. |
| 9 | **Final independent release review & push authorization** | See `final-review-handoff.md` | Explicit owner authorization required before any push, tag, release, or announcement. |
