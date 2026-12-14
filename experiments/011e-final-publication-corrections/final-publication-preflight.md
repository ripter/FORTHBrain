# 011E — Final Publication Preflight and Command Set

> **Status: NOT EXECUTED.** Nothing in this document has been run against a remote. The owner must
> create the empty repository, verify the domain at the account level, create the annotated tag, run
> the atomic push, configure GitHub Pages, and finish DNS/HTTPS as described. The `ripter/FORTHBrain`
> repository and `forthbrain.org` DNS are not assumed to exist or be configured.

**Target remote:** `git@github.com:ripter/FORTHBrain.git`
**Finalized release commit (attach the tag to this commit):** see
[`REPORT.md`](REPORT.md) §5 / completion report.

---

## 1. Corrected Overall Sequence

1. **Before the push:** enable GitHub email privacy; create the **empty** `ripter/FORTHBrain`
   repository (no README/license/`.gitignore`); verify `forthbrain.org` at the **account** level
   (profile **Settings → Pages → Add a domain**; add the GitHub-generated
   `_github-pages-challenge-ripter` TXT in Namecheap; verify on GitHub; keep the TXT permanently).
2. **Push:** run the preflight below, create the annotated tag, run the atomic push.
3. **After the push:** enable **Settings → Pages → Source → GitHub Actions** (required before any
   deployment can succeed); restrict the `github-pages` environment to `release/v0.1.0-alpha.1`;
   confirm/rerun the initial workflow; **then** set the custom domain `forthbrain.org` on the
   repository; **then** add the Namecheap `A`/`AAAA`/`www CNAME` records; wait for the TLS
   certificate; enable **Enforce HTTPS**; verify the site.
4. **Finish:** create the GitHub Release; post the ready-to-post announcements.

Do **not** point the site DNS records at GitHub Pages before the custom domain is assigned on the
repository (domain-takeover precaution). The first push alone does not make the website live.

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

# 4. Independent verification evidence passes on the exact commit to be tagged
python3 experiments/011c-final-publication-preparation/scripts/audit-public-privacy.py \
  --repo . --ref release/v0.1.0-alpha.1
python3 experiments/011c-final-publication-preparation/scripts/validate-release-011c.py --repo .
python3 -m unittest tests.test_config_portability_011a

# 5. Remote state
gh repo view ripter/FORTHBrain --json isEmpty,isPrivate,url   # expect empty (or explicitly approved)
```

---

## 3. Tag Creation (Annotated, Public Identity)

```sh
cd ~/dev/FORTHBrain-public

git tag -a v0.1.0-alpha.1 -m "FORTHBrain v0.1.0-alpha.1"

# Verify the tag points at the exact finalized release commit
test "$(git rev-parse v0.1.0-alpha.1^{commit})" = "$(git rev-parse release/v0.1.0-alpha.1)" \
  && echo "tag points at the release tip: OK"

# Verify public tagger metadata (annotated tag object)
git cat-file -p v0.1.0-alpha.1 | sed -n '1,8p'
# expect: tagger Chris Richards <121869+ripter@users.noreply.github.com> <timestamp>
```

The tag **must** be created in `~/dev/FORTHBrain-public`, which carries the repo-local public
identity. A fresh clone does not inherit that identity and would tag with the global identity.

---

## 4. Publication Command (atomic; only the three approved refs)

```sh
git push --atomic origin \
  refs/heads/main:refs/heads/main \
  refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
  refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
```

- Publishes **only** `main`, the dedicated release branch, and the release tag.
- **No force push** is required — the remote must be empty (or in an explicitly approved state).
- `--atomic` prevents a partial publication.
- No object outside the three refs is transmitted (the repository contains no unreachable objects).

---

## 5. Immediately After the Push

1. **Settings → Pages → Source → GitHub Actions** (required before any deployment can succeed).
2. Confirm the Pages workflow run succeeded; **re-run it** if its first run preceded step 1.
3. **Settings → Environments → `github-pages`** → restrict deployment branches to
   `release/v0.1.0-alpha.1`.
4. **Settings → Pages → Custom domain** → `forthbrain.org` → **Save** (before pointing DNS).
5. Configure Namecheap DNS **after** step 4: four apex `A` (`185.199.108.153` … `185.199.111.153`),
   four apex `AAAA` (`2606:50c0:8000::153` … `8003::153`), one `www` `CNAME` → `ripter.github.io`;
   remove parking/redirect records; no wildcard records; keep the account-level TXT.
6. Wait for GitHub's TLS certificate (Enforce HTTPS can take up to 24 h), then enable
   **Enforce HTTPS**.
7. Verify:
   ```sh
   dig +short A forthbrain.org
   dig +short AAAA forthbrain.org
   dig +short CNAME www.forthbrain.org
   curl -I https://forthbrain.org
   ```
8. Upload `assets/branding/social-preview-github.png` as the repository social preview.
9. Create the GitHub Release from the pushed tag using
   `docs/releases/github-release-v0.1.0-alpha.1.md`.
10. Post the announcements from `docs/announcements/ready-to-post/`.

Future release deployments are automatic once account-level verification and repository Pages
configuration are complete.
