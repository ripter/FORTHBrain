# FORTHBrain `v0.1.0-alpha.2` Publication Checklist (Owner Action Guide)

This checklist covers the owner actions for the prepared `~/dev/FORTHBrain-public`
alpha.2 candidate using the permanent tag-based release process established by
`012F`. **Nothing has been pushed, tagged, merged into `main`, published,
deployed, or announced by the preparation agents.** `main`, `release/v0.1.0-alpha.1`,
and `v0.1.0-alpha.1` remain at `00cc7b73dc85ee37de948a1273708928ffdbb232`; no
`v0.1.0-alpha.2` tag exists.

Three states are distinct:

- **Release readiness** — `make release-check` passes locally (read-only).
- **Publication** — `make release` completes its atomic push of `main` + the new tag.
- **Hosted deployment** — the tag-triggered GitHub Actions runs subsequently
  succeed, the GitHub Release exists, and the public website visibly shows the
  version. Publication alone does not prove hosted deployment succeeded.

## Completed During `012F` Preparation

- [x] Replaced version-specific GitHub Pages release-branch triggers and guards
  with permanent `v*` semantic-version tag triggers (`.github/workflows/deploy-pages.yml`):
  tag validation before publication, exact tagged-commit checkout, `site/`-only
  artifact upload, preserved pinned actions/permissions, non-cancelling
  concurrency plus a highest-published-tag guard so an older release cannot
  overwrite a newer one.
- [x] Added tag-triggered idempotent GitHub Release creation
  (`.github/workflows/create-github-release.yml`): creates from the tagged
  commit's matching `docs/releases/github-release-v0.1.0-alpha.2.md`, marks
  prereleases as prereleases, uses built-in `GITHUB_TOKEN` with job-scoped
  `contents: write`, and never duplicates/overwrites existing releases.
- [x] Added permanent release tooling under `tools/release/` and root `Makefile`
  targets: `make release-check VERSION=...`, `make release VERSION=...`, and
  optional read-only `make release-status VERSION=...` with semantic-version
  precedence, preflight/publication safety checks, annotated-tag creation,
  atomic `main`+tag push, and explicit failed-push recovery (no force/rebase/
  history rewrite/blanket staging/tag replacement).
- [x] Documented permanent branch/tag conventions and one-time GitHub setup in
  [`docs/releasing.md`](docs/releasing.md), [`AGENTS.md`](AGENTS.md), and
  [`PUBLICATION-CHECKLIST.md`](PUBLICATION-CHECKLIST.md).
- [x] Updated alpha.2 release notes, website/FAQ/history/AI-development
  surfaces, announcements, cost ledger (`docs/development-costs.json` and
  byte-identical `site/data/development-costs.json`), and evidence manifest
  (`docs/releases/v0.1.0-alpha.2.evidence.json`). Recorded the owner-confirmed
  `012E` charge of `$0.51` in place of its unknown row (no duplicate counting):
  **`$225.33`** tracked since `008E`, **`$311.78`** metered AI lower bound +
  `$67.40` domain = **`$379.18`** combined documented subtotal (cutoff
  `2026-12-19`). `012F` has no recorded/invented dollar cost (unknown excluded).
- [x] Preserved historical archives (including `012E`), original adversarial
  review digests, and the protected untracked
  `experiments/012a-adversarial-public-review:/` directory. Engine production
  and existing test files remain unchanged from the recorded `012E` validation
  (`380/380` regression and bounded 27B numerical/server evidence remain
  applicable; manifest verifies no production changes after validated content
  commit `538a53b0…`).
- [x] Added focused release-infrastructure regression tests (disposable local
  Git repos + local bare remote; no production remote contact):
  `tools/release/tests/test_release_infrastructure.py`; results and workflow
  validation archived in `experiments/012f-release-automation/`.
- [x] Advanced local `release/v0.1.0-alpha.2` by ordinary fast-forward to the
  final `012F` commit on `development/012-adversarial-review-remediation`.
  `main` remains at published alpha.1 `00cc7b7…`; no alpha.2 tag was created;
  nothing was pushed.

---

## Remaining Owner Actions (In Order)

### 1. Review the candidate and one-time configuration (~once)

1. **Review the candidate:** inspect `README.md`,
   `docs/releasing.md`, `docs/releases/v0.1.0-alpha.2.md`,
   `docs/releases/github-release-v0.1.0-alpha.2.md`,
   `docs/releases/v0.1.0-alpha.2.evidence.json`,
   `experiments/012f-release-automation/REPORT.md`, and the prepared
   announcements in `docs/announcements/ready-to-post/`.
2. **Confirm GitHub identity/privacy settings** remain correct (from alpha.1):
   private email enabled, command-line email blocking enabled, repo-local Git
   identity `Chris Richards <121869+ripter@users.noreply.github.com>`.
3. **One-time GitHub configuration (do not repeat per release):**
   - Repository **Settings -> Pages -> Build and deployment -> Source** must be
     **GitHub Actions** (already configured for alpha.1; custom domain/DNS need
     no new records).
   - Repository **Settings -> Environments -> `github-pages` -> Deployment
     branches and tags**: add one rule with **Ref type: Tag** and **name
     pattern `v*`**, then **Add rule** and save. **This is a tag rule, not a
     branch rule.** Remove old per-release branch rules (e.g.
     `release/v0.1.0-alpha.1` / `release/v0.1.0-alpha.2`). No future release
     needs another environment edit.
   - Recommended immutable-tag protection: repository tag ruleset targeting
     `v*` restricting updates/deletions (and consider Release immutability).
   - No new secrets or paid services are required. Actions are already enabled.
     The release workflow declares job-level `contents: write` using built-in
     `GITHUB_TOKEN`; default read-only workflow permissions are fine unless an
     organization/repository policy blocks write requests.

### 2. Confirm topology and run read-only preflight

```sh
cd ~/dev/FORTHBrain-public
git status --short --branch
test "$(git rev-parse --abbrev-ref HEAD)" = "release/v0.1.0-alpha.2"
test "$(git rev-parse release/v0.1.0-alpha.2)" = "$(git rev-parse HEAD)"

test "$(git rev-parse refs/heads/main)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/heads/release/v0.1.0-alpha.1)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/tags/v0.1.0-alpha.1^{})" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/tags/v0.1.0-alpha.1)" = "24609968c5a12da944995e32b018a2608746b084"

git merge-base --is-ancestor main release/v0.1.0-alpha.2 && echo "alpha.2 descends from main: OK"
git merge-base --is-ancestor v0.1.0-alpha.1 release/v0.1.0-alpha.2 && echo "alpha.2 descends from alpha.1: OK"

# Non-publishing preflight (may fetch remote refs; creates no tags/pushes/deployments)
make release-check VERSION=v0.1.0-alpha.2
```

Preflight verifies semantic version/absence/precedence, clean tracked/staged
tree, unexpected untracked blocking, protected untracked preservation, intended
remote URL, both local and remote `main` fast-forwardability, active version
consistency, matching release notes/evidence, required publication validators,
evidence scope/no production changes after validation, historical archive
integrity, privacy, Git author identity, and tag-only workflow configuration.
It prints the candidate commit, current `main`, proposed version, validation
results, and intended operations. **Preflight never publishes.**

### 3. Publish when ready (owner-authorized; no interactive prompt)

```sh
cd ~/dev/FORTHBrain-public
make release VERSION=v0.1.0-alpha.2
```

`make release` repeats all preflight checks immediately, then captures the exact
validated candidate commit, fast-forwards local `main` to it, creates the
annotated `v0.1.0-alpha.2` tag at that commit, verifies resolution, and
atomically pushes only `refs/heads/main` and `refs/tags/v0.1.0-alpha.2`. It does
not push `release/v0.1.0-alpha.2` (release branches are optional), force-push,
rebase, rewrite history, stage untracked files, replace existing tags, or delete
branches/tags. If the atomic push fails, it reports that publication did **not**
succeed and prints recovery instructions; the local tag is retained and must not
be silently deleted/replaced. Do not use force-push.

### 4. Verify hosted deployment and GitHub Release asynchronously

Publication success prints GitHub Actions, GitHub Release, and website URLs but
does not mean hosted deployment has completed. Wait for both tag-triggered
workflow runs and verify:

```sh
make release-status VERSION=v0.1.0-alpha.2
```

- **Actions:** `Deploy FORTHBrain Website to GitHub Pages` (tag `v0.1.0-alpha.2`)
  and `Create FORTHBrain GitHub Release from Version Tag` both succeed.
- **GitHub Release:** `https://github.com/ripter/FORTHBrain/releases/tag/v0.1.0-alpha.2`
  exists, is marked as a prerelease, and uses
  `docs/releases/github-release-v0.1.0-alpha.2.md` as its body.
- **Public website:** `https://forthbrain.org/`, `benchmarks.html`,
  `ai-development.html`, `faq.html`, `history.html`,
  `site/data/development-costs.json`, favicon, SVG/PNG assets, HTTPS, and the
  repository page visibly correspond to `v0.1.0-alpha.2`.

If a workflow run fails, inspect the run and use GitHub's re-run (or guarded
tag-only `workflow_dispatch` from the tag ref after the workflow file is on
`main`). Do not create/delete/move tags or force-push to fix a hosted run. If
the `github-pages` environment rejects the tag, apply the one-time **Tag `v*`**
rule from step 1 and re-run the workflow.

### 5. Announcements (manual, after site/release are live)

Publish the prepared announcements manually from
`docs/announcements/ready-to-post/` (`bluesky-thread.txt`,
`reddit-r-forth.md`, `general-announcement.md`,
`ai-assisted-development-article.md`) and optionally the owner-reviewed
`docs/announcements/ready-to-review/adversarial-review-article.md`. Update the
repository social preview only if desired. Preserve the alpha.1 tag/release
branch and historical archives unchanged.
