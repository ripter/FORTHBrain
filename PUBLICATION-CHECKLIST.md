# FORTHBrain `v0.1.0-alpha.1` Publication Checklist (Owner Action Guide)

This checklist covers only the practical steps needed to publish FORTHBrain `v0.1.0-alpha.1` from the prepared `~/dev/FORTHBrain-public` repository.

## Completed During `011C` Preparation
- [x] Approved **Colon Definition** logo integrated across `assets/branding/`, `README.md`, and `site/` (`docs/visual-identity.md`).
- [x] Official domain (`https://forthbrain.org`), primary GitHub URL (`https://github.com/ripter/FORTHBrain`), and separated expenditure (`$305.99` AI API + `$67.40` domain = `$373.39` combined subtotal, including the `011D` independent review) updated across all docs, release notes, announcements, and website JSON/HTML.
- [x] Isolated sanitized publication repository created at `~/dev/FORTHBrain-public` with full 220-commit development history preserved, personal email metadata & Category C machine-identifying breadcrumbs remediated, and private archival bundle verified.
- [x] GitHub Pages deployment workflow committed (`.github/workflows/deploy-pages.yml`, restricted to `release/v0.1.0-alpha.1`) and bounded technical/website validation passed (`0` live owned PIDs).

---

## Remaining Owner Actions (In Order)

### Before the push (account-level prerequisites)

1. **Review and approve the final branding & presentation:**
   - Preview locally: `python3 -m http.server --directory ~/dev/FORTHBrain-public/site 8765` -> `http://127.0.0.1:8765/`
   - Inspect `README.md`, `docs/releases/github-release-v0.1.0-alpha.1.md`, and `docs/announcements/ready-to-post/`.
2. **Complete GitHub identity privacy setup:**
   - GitHub **Settings -> Emails**: enable **Keep my email addresses private** and **Block command line pushes that expose my email**, and confirm your noreply address matches `121869+ripter@users.noreply.github.com`.
3. **Create the empty public GitHub repository:**
   - Create `ripter/FORTHBrain` on GitHub as an **empty** repository (do **not** initialize with README, license, or `.gitignore`).
   - Optionally enable **Private vulnerability reporting** under **Settings -> Advanced Security** (`SECURITY.md`).
4. **Verify the custom domain at the account level (`forthbrain.org`):**
   - GitHub profile **Settings -> Pages -> Add a domain**; GitHub generates a unique TXT value for `_github-pages-challenge-ripter`.
   - Add exactly that TXT record in Namecheap **Advanced DNS** (remove any parking/redirect records first), wait for propagation, click **Verify** on GitHub, and **keep the TXT record permanently**.
   - Do **not** add the `A`/`AAAA`/`CNAME` site records yet (they come after the custom domain is set on the repository).

### Push

5. **Run the preflight, create the tag, and publish (`experiments/011d-independent-publication-review/final-publication-preflight.md` §2–4):**
   - From `~/dev/FORTHBrain-public`, after preflight passes:
     ```sh
     git tag -a v0.1.0-alpha.1 -m "FORTHBrain v0.1.0-alpha.1"
     git push --atomic origin \
       refs/heads/main:refs/heads/main \
       refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
       refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
     ```

### After the push (repository configuration & DNS)

> The first push alone does **not** make the website live: GitHub Pages must be enabled (Source = **GitHub Actions**) before the workflow can deploy. If the workflow ran before Pages was enabled, re-run it after enabling Pages.

6. **Enable GitHub Pages (Source = GitHub Actions):**
   - `ripter/FORTHBrain` -> **Settings -> Pages -> Build and deployment -> Source -> GitHub Actions**.
7. **Restrict the `github-pages` deployment environment:**
   - **Settings -> Environments -> `github-pages` -> Deployment branches and tags** -> allow only `release/v0.1.0-alpha.1`.
8. **Run/confirm the initial deployment:**
   - **Actions** tab: confirm the Pages workflow run succeeded; if it ran before step 6, re-run it now.
9. **Assign the custom domain on the repository (before pointing DNS):**
   - **Settings -> Pages -> Custom domain** -> `forthbrain.org` -> **Save** (DNS check shows as pending until the records below propagate).
10. **Configure Namecheap DNS** (after step 9, per `experiments/011c-final-publication-preparation/namecheap-dns-setup.md` Phase B values, in the corrected order):
    - Four apex `A` records (`185.199.108.153` … `185.199.111.153`).
    - Four apex `AAAA` records (`2606:50c0:8000::153` … `8003::153`).
    - One `www` `CNAME` -> `ripter.github.io` (no repository name, no wildcard records).
    - Keep the account-level TXT record; do not use `CNAME` on `@`.
11. **Provision HTTPS and enforce it:**
    - Wait for GitHub's TLS certificate (Enforce HTTPS can take up to 24 h to become available), then enable **Enforce HTTPS**.
12. **Verify the website and repository:**
    - `dig +short A forthbrain.org`, `dig +short AAAA forthbrain.org`, `dig +short CNAME www.forthbrain.org`, `curl -I https://forthbrain.org`, and `https://github.com/ripter/FORTHBrain` (HTML, SVG/PNG assets, `favicon`, HTTPS, `data/development-costs.json`).
    - Upload `assets/branding/social-preview-github.png` as the repository social preview.

### Finish

13. **Create the GitHub Release:**
    - Create the `v0.1.0-alpha.1` GitHub Release from the pushed `v0.1.0-alpha.1` tag using `docs/releases/github-release-v0.1.0-alpha.1.md`.
14. **Publish the prepared announcements manually:**
    - Post from `docs/announcements/ready-to-post/` (`bluesky-thread.txt`, `reddit-r-forth.md`, `general-announcement.md`, `ai-assisted-development-article.md`).

Future release deployments are automatic once the account-level domain verification and repository Pages configuration are complete: push the next `release/v*` branch and the same workflow deploys it (bump `on.push.branches` and the environment rule when a new release branch is introduced).
