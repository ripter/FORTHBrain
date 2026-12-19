# FORTHBrain `v0.1.0-alpha.2` Publication Checklist (Owner Action Guide)

This checklist covers the manual steps needed to publish FORTHBrain `v0.1.0-alpha.2` from the prepared `~/dev/FORTHBrain-public` repository. **Nothing has been pushed, tagged, published, deployed, or announced by the preparation agent.**

## Completed During `012E` Preparation

- [x] Corrected the active adversarial-review article's benchmark-ratio paragraph: both pooled-ratio sets are reproducible; single-row extrema (`1.721`/`1.571`/`1.408`/`1.392`) and cell-median extrema (`1.79`/`1.58`/`1.47`/`1.45`) are distinct statistics, with the row-extreme bound retained as the more conservative separation claim.
- [x] Corrected or retired the four flagged announcement files, swept current ready-to-post material for stale/matched-thread RSS, `expf`, "only archived", mixed-suite, activation-scope, unsupported-figure, and superiority wording, and separated historical alpha.1 drafts from current alpha.2 material.
- [x] Added a portable repository-relative successor for the historical 012B recalculation script without modifying the archived 012B file.
- [x] Ran the full discovered regression suite with all three supported models configured and completed bounded Qwen3.8-27B validation (results in `experiments/012e-alpha2-release-preparation/`; see its `REPORT.md`).
- [x] Synchronized README, release notes, FAQ/history/AI-development pages, website, cost ledger (`$311.27` metered AI lower bound + `$67.40` domain = `$378.67` combined subtotal, cutoff `2026-12-19`), and GitHub Pages workflow (now includes `release/v0.1.0-alpha.2`).
- [x] Verified historical archives, original adversarial-review digests, protected colon staging directory, `main`/`release/v0.1.0-alpha.1`/`v0.1.0-alpha.1` tag unchanged, and no production-code changes during `012E`.
- [x] Created the local release branch `release/v0.1.0-alpha.2` at the verified release candidate; `main` and all alpha.1 references remain unchanged. No alpha.2 tag was created.

---

## Remaining Owner Actions (In Order)

### Before the push

1. **Review the candidate and deployment surface:**
   - Inspect `README.md`, `docs/releases/v0.1.0-alpha.2.md`, `docs/releases/github-release-v0.1.0-alpha.2.md`, `docs/announcements/ready-to-post/`, and `experiments/012e-alpha2-release-preparation/REPORT.md`.
   - Preview locally: `python3 -m http.server --directory ~/dev/FORTHBrain-public/site 8765` -> `http://127.0.0.1:8765/`.
2. **Confirm GitHub identity/privacy account settings remain correct** (from alpha.1): private email enabled, command-line email blocking enabled, noreply address `121869+ripter@users.noreply.github.com` unchanged.
3. **Confirm the GitHub Pages deployment configuration:**
   - Repository **Settings -> Pages -> Build and deployment -> Source** must be **GitHub Actions** (already configured for alpha.1; website/DNS need no new records unless alpha.1 deployment was never completed).
   - Repository **Settings -> Environments -> `github-pages` -> Deployment branches and tags**: currently likely restricted to `release/v0.1.0-alpha.1`; **add/allow `release/v0.1.0-alpha.2`** before or immediately after the push. This is the remaining manual GitHub action required for the updated workflow to deploy from the alpha.2 branch.
4. **Verify the exact candidate topology and run validation:**
   ```sh
   cd ~/dev/FORTHBrain-public
   git status --short --branch
   test "$(git rev-parse --abbrev-ref HEAD)" = "release/v0.1.0-alpha.2"
   test "$(git rev-parse refs/heads/main)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
   test "$(git rev-parse refs/heads/release/v0.1.0-alpha.1)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
   test "$(git rev-parse refs/tags/v0.1.0-alpha.1^{})" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
   git merge-base --is-ancestor main release/v0.1.0-alpha.2 && echo "alpha.2 descends from main: OK"
   git merge-base --is-ancestor v0.1.0-alpha.1 release/v0.1.0-alpha.2 && echo "alpha.2 descends from alpha.1: OK"
   python3 experiments/012e-alpha2-release-preparation/probes/validate_012e_release.py
   git log --oneline --decorate -8 release/v0.1.0-alpha.2
   ```
   If `git fetch origin` is safe and desired, also confirm the remote `main` is still fast-forwardable to this candidate (no remote changes outside this history).

### Tag and publish (guarded, atomic, fast-forward only)

The release candidate is the tip of `release/v0.1.0-alpha.2`. `main` is still at the published alpha.1 commit `00cc7b7…` locally, so the owner finalization is a **fast-forward merge** of `main`, not a force push.

```sh
cd ~/dev/FORTHBrain-public
RC=$(git rev-parse release/v0.1.0-alpha.2)
test -n "$RC"
test "$(git merge-base --is-ancestor main "$RC"; echo $?)" = "0" || { echo "main is not an ancestor; stop"; exit 1; }

# Create the annotated tag on the exact verified candidate (public repo-local identity).
test -z "$(git tag -l v0.1.0-alpha.2)" || { echo "alpha.2 tag already exists; stop"; exit 1; }
git tag -a v0.1.0-alpha.2 -m "FORTHBrain v0.1.0-alpha.2" "$RC"
test "$(git rev-parse v0.1.0-alpha.2^{commit})" = "$RC" && echo "tag points at release candidate: OK"
git cat-file -p v0.1.0-alpha.2 | sed -n '1,8p'

# Fast-forward main to the verified release candidate (never force).
git switch main
git merge --ff-only "$RC"
test "$(git rev-parse main)" = "$RC" && echo "main fast-forwarded: OK"
git switch release/v0.1.0-alpha.2

# Atomic push of ONLY the intended public references.
# No --force, no --mirror, no --all; alpha.1 branch/tag are left untouched.
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.2:refs/heads/release/v0.1.0-alpha.2 \
  refs/tags/v0.1.0-alpha.2:refs/tags/v0.1.0-alpha.2
```

**No force push** is proposed or required. If any guard fails or a non-fast-forward rejection occurs, **stop** and inspect; do not force push.

### After the push

5. **Confirm the Pages workflow deployed from `release/v0.1.0-alpha.2`:**
   - The workflow `.github/workflows/deploy-pages.yml` triggers on pushes to `release/v0.1.0-alpha.2` and uploads `site/`; its job guard accepts that branch.
   - In **Actions**, confirm the Pages workflow run for the pushed `release/v0.1.0-alpha.2` branch succeeded (if GitHub Pages Source was not enabled earlier, enable **Source = GitHub Actions** and re-run). If the `github-pages` environment rejected the branch, add `release/v0.1.0-alpha.2` to its allowed deployment branches and re-run.
   - The alpha.1 branch/tag and released alpha.1 text remain unchanged.
6. **Verify the live website and repository artifacts:** `https://forthbrain.org/`, `benchmarks.html`, `ai-development.html`, `faq.html`, `history.html`, `site/data/development-costs.json`, `favicon`, SVG/PNG assets, HTTPS, and `https://github.com/ripter/FORTHBrain`.
7. **Create the GitHub Release** for `v0.1.0-alpha.2` from the pushed tag using `docs/releases/github-release-v0.1.0-alpha.2.md`.
8. **Publish the prepared announcements manually** from `docs/announcements/ready-to-post/` (`bluesky-thread.txt`, `reddit-r-forth.md`, `general-announcement.md`, `ai-assisted-development-article.md`) and optionally the owner-reviewed `docs/announcements/ready-to-review/adversarial-review-article.md`. Update the repository social preview only if desired; the approved Colon Definition identity is unchanged.

Future alpha deployments remain automatic once the account-level domain verification, Pages Source, and environment branch rule are configured; add the new `release/v*` branch to both `on.push.branches` and the `github-pages` environment rule when introducing a future release branch.
