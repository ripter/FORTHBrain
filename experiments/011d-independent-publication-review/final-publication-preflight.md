# 011D — Final Publication Preflight and Command Set

> **Status: NOT EXECUTED.** This document provides the exact preflight and publication commands for
> the reviewed sanitized repository. The reviewing agent did not create the tag, did not create a
> remote repository, and did not push.

---

## 1. Preconditions (Owner Decisions)

Before running anything below, the owner should resolve or explicitly accept the bounded items in
[`REPORT.md`](REPORT.md) §3 — in particular **C-1** (0.8B counter-example figures) and **D-1**
(GitHub Actions Node 24 pins). None of them blocks the repository push itself, but the release tag
should point at a candidate whose public claims the owner has approved.

---

## 2. Preflight (run inside `~/dev/FORTHBrain-public`)

```sh
cd ~/dev/FORTHBrain-public

# 1. Correct repository, remote and identity
git rev-parse --show-toplevel
git remote -v                      # expect: origin git@github.com:ripter/FORTHBrain.git
test ! -f .git/objects/info/alternates && echo "no alternates: OK"
git config --local user.name       # expect: Chris Richards
git config --local user.email      # expect: 121869+ripter@users.noreply.github.com

# 2. Only the intended references exist
git for-each-ref                   # expect ONLY refs/heads/main and refs/heads/release/v0.1.0-alpha.1
git tag -l                         # expect empty before tagging
git status --short --branch        # expect clean

# 3. Branch relationship (main must not be ahead of the release branch)
git merge-base --is-ancestor main release/v0.1.0-alpha.1 && echo "main is an ancestor: OK"
git log --oneline -1 main
git log --oneline -1 release/v0.1.0-alpha.1

# 4. Independent verification evidence still passes on the exact commit to be tagged
python3 experiments/011c-final-publication-preparation/scripts/audit-public-privacy.py \
  --repo . --ref release/v0.1.0-alpha.1
python3 experiments/011c-final-publication-preparation/scripts/validate-release-011c.py --repo .
python3 -m unittest tests.test_config_portability_011a

# 5. Remote state
gh repo view ripter/FORTHBrain --json isEmpty,isPrivate,url   # expect empty (or explicitly approved)
```

If the owner chooses to bring `main` level with the release branch (optional, fast-forward only):

```sh
git push origin release/v0.1.0-alpha.1:main   # fast-forward; never use --force
```

---

## 3. Tag Creation (Annotated, Public Identity)

```sh
cd ~/dev/FORTHBrain-public

git tag -a v0.1.0-alpha.1 -m "FORTHBrain v0.1.0-alpha.1"

# Verify the tag points at the exact reviewed release commit
test "$(git rev-parse v0.1.0-alpha.1^{commit})" = "$(git rev-parse release/v0.1.0-alpha.1)" \
  && echo "tag points at the release tip: OK"

# Verify public tagger metadata (annotated tag object)
git cat-file -p v0.1.0-alpha.1 | sed -n '1,8p'
# expect: tagger Chris Richards <121869+ripter@users.noreply.github.com> <timestamp>
```

The tag **must** be created in `~/dev/FORTHBrain-public`, which carries the repo-local public
identity. A fresh clone does not inherit that identity and would tag with the global identity.

---

## 4. Publication Command

```sh
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
  refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
```

Properties verified for this repository and remote:

- Publishes **only** the three approved references; no `--all`, `--mirror`, or force flags.
- **No force push** is required — the remote must be empty (or in an explicitly approved state).
- `--atomic` prevents a partial publication.
- No object outside the three refs is transmitted; the repository contains no unreachable objects.

**Outstanding owner action:** `ripter/FORTHBrain` does not yet exist. Create it **empty** (no
auto-generated README, license, or `.gitignore`) before running the push.

---

## 5. Immediately After the Push

1. **Settings → Pages → Source → GitHub Actions** (required before any deployment can succeed).
2. Re-run the Pages workflow if its first run preceded step 1.
3. **Settings → Environments → `github-pages`** → restrict deployment branches to
   `release/v0.1.0-alpha.1`.
4. **Settings → Pages → Custom domain** → `forthbrain.org` → Save.
5. Configure Namecheap DNS (four apex `A`, four apex `AAAA`, `www` `CNAME` → `ripter.github.io`;
   remove parking/redirect records) **after** step 4.
6. Wait for certificate provisioning, then enable **Enforce HTTPS**.
7. Upload `assets/branding/social-preview-github.png` as the repository social preview.
8. Create the GitHub Release from the pushed tag using
   `docs/releases/github-release-v0.1.0-alpha.1.md`.

See [`deployment-readiness-review.md`](deployment-readiness-review.md) for the full rationale.
