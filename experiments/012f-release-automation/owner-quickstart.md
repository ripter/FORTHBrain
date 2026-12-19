# 012F — Owner Quick-Start: Publish `v0.1.0-alpha.2`

> **Not executed by the preparation agent.** No alpha.2 tag exists; nothing was
> pushed, merged into `main`, published, or deployed. `main`,
> `release/v0.1.0-alpha.1`, `v0.1.0-alpha.1` remain at
> `00cc7b73dc85ee37de948a1273708928ffdbb232`. The local
> `release/v0.1.0-alpha.2` branch was fast-forwarded to the final `012F` commit
> on `development/012-adversarial-review-remediation`.

## One-time GitHub configuration (do once, not per release)

1. Repository **Settings -> Pages -> Build and deployment -> Source** =
   **GitHub Actions** (already set for alpha.1; custom domain/DNS unchanged).
2. Repository **Settings -> Environments -> `github-pages` -> Deployment
   branches and tags** -> **Add deployment branch or tag rule**:
   - **Ref type: Tag** (not Branch)
   - **Name pattern: `v*`**
   - **Add rule** and save.
   - Remove old per-release branch rules (`release/v0.1.0-alpha.1`,
     `release/v0.1.0-alpha.2`). Do not add a branch rule for future versions and
     do not update this environment rule per release.
3. Recommended immutable-tag protection: create a repository tag ruleset (or
   legacy protected-tag rule) for `v*` restricting updates and deletions;
   consider GitHub Release immutability. This enforces that published tags are
   never moved/deleted/reused.
4. No new secrets or paid dependencies. The release workflow uses built-in
   `GITHUB_TOKEN` with job-scoped `contents: write`; default read-only workflow
   permissions are acceptable unless organization/repository policy blocks
   write requests. If a policy blocks write, allow workflows to request
   `contents: write` for the release workflow.

## Exact commands to publish alpha.2

```sh
cd ~/dev/FORTHBrain-public
git status --short --branch
git switch release/v0.1.0-alpha.2
test "$(git rev-parse HEAD)" = "$(git rev-parse release/v0.1.0-alpha.2)"
test "$(git rev-parse refs/heads/main)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/heads/release/v0.1.0-alpha.1)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/tags/v0.1.0-alpha.1^{})" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/tags/v0.1.0-alpha.1)" = "24609968c5a12da944995e32b018a2608746b084"

# Read-only preflight (may fetch remote refs; no tags/pushes/merges/deployments)
make release-check VERSION=v0.1.0-alpha.2

# Publish the exact validated candidate (owner execution authorizes the release;
# repeats all preflight checks, fast-forwards local main, creates annotated tag,
# atomically pushes only main + tag). Never force-pushes.
make release VERSION=v0.1.0-alpha.2

# Read-only status after asynchronous hosted workflows complete
make release-status VERSION=v0.1.0-alpha.2
```

## After publication (asynchronous hosted deployment)

Publication succeeds when the atomic push succeeds. Hosted deployment and
GitHub Release creation are asynchronous and must subsequently succeed:

- `Deploy FORTHBrain Website to GitHub Pages` workflow run for tag
  `v0.1.0-alpha.2` succeeds.
- `Create FORTHBrain GitHub Release from Version Tag` workflow run succeeds;
  `https://github.com/ripter/FORTHBrain/releases/tag/v0.1.0-alpha.2` exists,
  is marked prerelease, and uses `docs/releases/github-release-v0.1.0-alpha.2.md`.
- `https://forthbrain.org/` visibly shows `v0.1.0-alpha.2` and updated cost data
  (`$311.78` metered AI lower bound, `$379.18` combined with `$67.40` domain).

If the atomic push fails, follow the recovery instructions printed by
`make release` (inspect remote refs with `git ls-remote`; retain the local
annotated tag; never force-push or delete/recreate the tag). If a hosted
workflow fails, re-run it in Actions or use guarded tag-only `workflow_dispatch`
from the tag ref after the workflow file is on `main`; do not recreate tags.
Post announcements manually from `docs/announcements/ready-to-post/` only after
the site/release are live.
