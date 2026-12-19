# 012E — Owner release instructions for `v0.1.0-alpha.2`

> **Not executed.** Nothing in this document was pushed, tagged, published, deployed,
> or announced. The preparation agent created only the local branch
> `release/v0.1.0-alpha.2` at the verified release candidate; `main`,
> `release/v0.1.0-alpha.1`, and `v0.1.0-alpha.1` were left unchanged.

## 1. Verified topology to expect

Starting commit: `777688f64e6f66cbf54cd1753ab4fe618c598848` (`012D`).
`release/v0.1.0-alpha.2` is the final commit containing this archive and all `012E`
milestone commits. It descends (fast-forward only) from published alpha.1:

```
v0.1.0-alpha.1 / main / release/v0.1.0-alpha.1 = 00cc7b73dc85ee37de948a1273708928ffdbb232
  -> dbbc816 (012A) -> b661e97 (012B) -> 6198f9d .. cc808d0 (012C)
  -> 777688f (012D) -> 012E milestone commits -> release/v0.1.0-alpha.2 (release candidate)
```

No `v0.1.0-alpha.2` tag exists yet. Do not force-push.

## 2. Pre-publication guards and local checks

```sh
cd ~/dev/FORTHBrain-public

# Repository/identity safety
test "$(git rev-parse --show-toplevel)" = "$HOME/dev/FORTHBrain-public"
git status --short --branch
git remote -v

# The release candidate and unchanged published alpha.1 references
RC=$(git rev-parse release/v0.1.0-alpha.2)
echo "RC=$RC"
test "$(git rev-parse refs/heads/main)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/heads/release/v0.1.0-alpha.1)" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
test "$(git rev-parse refs/tags/v0.1.0-alpha.1^{})" = "00cc7b73dc85ee37de948a1273708928ffdbb232"
git merge-base --is-ancestor main "$RC" && echo "main is an ancestor of the candidate: OK"
git merge-base --is-ancestor v0.1.0-alpha.1 "$RC" && echo "alpha.1 tag is an ancestor: OK"

# Final bounded validation (archive integrity, links, costs, claims, workflow, evidence)
python3 experiments/012e-alpha2-release-preparation/probes/validate_012e_release.py
```

If the remote has changed since alpha.1, stop and reconcile before tagging; do not use
force-push.

## 3. Create the annotated tag and publish atomically

```sh
cd ~/dev/FORTHBrain-public
RC=$(git rev-parse release/v0.1.0-alpha.2)

# Guard against an existing alpha.2 tag
test -z "$(git tag -l v0.1.0-alpha.2)" || { echo "v0.1.0-alpha.2 tag already exists; stop"; exit 1; }

# Annotated tag with the repo-local public identity
git tag -a v0.1.0-alpha.2 -m "FORTHBrain v0.1.0-alpha.2" "$RC"
test "$(git rev-parse v0.1.0-alpha.2^{commit})" = "$RC" && echo "tag points at release candidate: OK"
git cat-file -p v0.1.0-alpha.2 | sed -n '1,8p'

# Fast-forward local main to the verified candidate (no force)
git switch main
git merge --ff-only "$RC"
test "$(git rev-parse main)" = "$RC" && echo "main fast-forwarded: OK"
git switch release/v0.1.0-alpha.2

# Atomic push of exactly three intended references; no force/--all/--mirror
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.2:refs/heads/release/v0.1.0-alpha.2 \
  refs/tags/v0.1.0-alpha.2:refs/tags/v0.1.0-alpha.2
```

`release/v0.1.0-alpha.1` and its tag remain untouched on the remote.

## 4. GitHub Pages deployment and remaining manual actions

`.github/workflows/deploy-pages.yml` was updated in `012E`:

- `on.push.branches` includes `release/v0.1.0-alpha.2` (alongside the alpha.1 branch).
- The `validate_and_stage` job condition accepts `refs/heads/release/v0.1.0-alpha.2`
  (as well as earlier release branches).
- It still validates required site pages, exact cost-ledger parity, SVG XML, and
  local asset routes, then uploads `site/`.

Therefore pushing `release/v0.1.0-alpha.2` triggers the workflow and deploys from that
branch **if** the repository's GitHub Pages configuration permits it. Remaining manual
GitHub actions:

1. Confirm **Settings -> Pages -> Build and deployment -> Source = GitHub Actions**
   (already required for alpha.1).
2. Update **Settings -> Environments -> `github-pages` -> Deployment branches and tags**
   to add/allow `release/v0.1.0-alpha.2`; if the environment rule still allows only
   alpha.1, the alpha.2 deployment job will be blocked until this is changed.
3. Confirm the workflow run for `release/v0.1.0-alpha.2` succeeds (or re-run it after
   the environment rule update).
4. Create the GitHub Release from tag `v0.1.0-alpha.2` using
   `docs/releases/github-release-v0.1.0-alpha.2.md`.
5. Post the ready-to-post announcements manually after the site/repository are live.

No DNS changes are needed if alpha.1's `forthbrain.org` custom-domain setup is already
complete; verify HTTPS and the updated `v0.1.0-alpha.2` pages after deployment.
