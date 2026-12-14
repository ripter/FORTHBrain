# FORTHBrain — Sustainable Post-Release Development Workflow

This document defines how development continues cleanly after `v0.1.0-alpha.1` publication without re-exposing private commit history or requiring repeated historical sanitization.

---

## 1. Repository Roles & Locations

| Repository | Local Path | Role | Git History / Email |
|---|---|---|---|
| **Private Archival Repository** | `~/dev/FORTHBrain` | Read-only historical archive preserving original commit hashes (`<= 011C`), `r001`/`r002` research branches, and `tests/qwen27b-{exec,generate}-009i2b.fs`. | Original un-sanitized commit hashes; Codeberg `origin` untouched. **Do NOT push to GitHub or merge into the public repo.** |
| **Sanitized Public & Future Development Repository** | `~/dev/FORTHBrain-public` | Active future development & release repository (`origin = git@github.com:ripter/FORTHBrain.git`). | Sanitized public commit hashes; repo-local `Chris Richards <121869+ripter@users.noreply.github.com>`. |

- **How to distinguish them:** Run `git remote -v` and `git config --local user.email`. `FORTHBrain-public` points `origin` to `git@github.com:ripter/FORTHBrain.git` and uses `121869+ripter@users.noreply.github.com`.
- **Where future commits go:** All post-release commits, branches, tags, PRs, and GitHub pushes happen **only** in `~/dev/FORTHBrain-public` (or fresh clones of `git@github.com:ripter/FORTHBrain.git`). Never merge or cherry-pick raw commits directly from `~/dev/FORTHBrain` into `~/dev/FORTHBrain-public` in a way that imports unsanitized ancestors.

---

## 2. Maintaining Git Privacy Going Forward

1. Keep repo-local identity configured in `FORTHBrain-public`:
   ```sh
   git config user.name "Chris Richards"
   git config user.email "121869+ripter@users.noreply.github.com"
   ```
2. Keep GitHub's **Keep my email addresses private** and **Block command line pushes that expose my email** enabled in GitHub Email settings.
3. Because `FORTHBrain-public`'s entire history is already clean, **ordinary future releases require no repeated historical sanitization**.
4. Continue running `python3 -m unittest tests.test_config_portability_011a` and `python3 experiments/011c-final-publication-preparation/scripts/audit-public-privacy.py --repo . --ref main` before releases so no local developer paths or secrets enter new commits.

---

## 3. Branching, Releases, Tagging & Website Deployment

- **Primary development branch:** `main`.
- **Creating a future release branch (e.g., `v0.2.0`):**
  ```sh
  git checkout main
  git pull --ff-only origin main
  git checkout -b release/v0.2.0
  ```
- **Merging release fixes back into `main`:** Merge `release/v0.2.0` cleanly via `git checkout main && git merge --no-ff release/v0.2.0` (never force-push).
- **Tagging after final release verification:**
  ```sh
  git tag -a v0.2.0 -m "FORTHBrain v0.2.0"
  git push --atomic origin refs/heads/release/v0.2.0:refs/heads/release/v0.2.0 refs/tags/v0.2.0:refs/tags/v0.2.0
  ```
- **Website deployment:** Update `on.push.branches` in `.github/workflows/deploy-pages.yml` on the new release branch and permit that branch in GitHub **Settings -> Environments -> `github-pages`**. `main` continues to remain un-deployed so unfinished work is never published accidentally.

---

## 4. Appending Research Archives, Ledgers & R002 Continuation

- **Appending future experiments:** Add new directories under `experiments/<assignment-id>/` in `FORTHBrain-public` using the public sanitized commit hashes. Never alter historical `experiments/` records.
- **Updating ledgers:** Append incremental entries to `docs/development-costs.json` (syncing verbatim to `site/data/development-costs.json`), `docs/development-costs.md`, and `AI-DEVELOPMENT.md` without exposing private billing details.
- **Handling `R002` safely:** Do **not** automatically reattach or merge `~/dev/.worktrees/FORTHBrain/r002/` (`0fc033800f7dcf74cbbf6a8e943dd3211779e384`) into `FORTHBrain-public`, as its ancestor commits retain unsanitized metadata. When resuming M3 Max optimization later, cherry-pick specific patches or port changes cleanly onto a fresh branch in `FORTHBrain-public` using the verified original-to-public commit mapping in `history-equivalence-validation.json`, and cite the private `0fc0338` reference if needed.
- **Protected recovery drafts:** `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` remain private and untracked in `~/dev/FORTHBrain`; never copy or stage them into `~/dev/FORTHBrain-public`.
- **Deferred secondary mirror (Codeberg):** Remain deferred until Codeberg's LLM-related hosting policy is clarified; the codebase and static site have no hard GitHub runtime dependency outside the optional `.github/workflows/deploy-pages.yml` deployment file.
