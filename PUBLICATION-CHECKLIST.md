# FORTHBrain `v0.1.0-alpha.1` Publication Checklist (Owner Action Guide)

This checklist covers only the practical steps needed to publish FORTHBrain `v0.1.0-alpha.1` from the prepared `~/dev/FORTHBrain-public` repository.

## Completed During `011C` Preparation
- [x] Approved **Colon Definition** logo integrated across `assets/branding/`, `README.md`, and `site/` (`docs/visual-identity.md`).
- [x] Official domain (`https://forthbrain.org`), primary GitHub URL (`https://github.com/ripter/FORTHBrain`), and separated expenditure (`$304.44` AI API + `$67.40` domain = `$371.84` combined subtotal) updated across all docs, release notes, announcements, and website JSON/HTML.
- [x] Isolated sanitized publication repository created at `~/dev/FORTHBrain-public` with full 220-commit development history preserved, personal email metadata & Category C machine-identifying breadcrumbs remediated, and private archival bundle verified.
- [x] GitHub Pages deployment workflow committed (`.github/workflows/deploy-pages.yml`, restricted to `release/v0.1.0-alpha.1`) and bounded technical/website validation passed (`0` live owned PIDs).

---

## Remaining Owner Actions (In Order)

1. **Review and approve the final branding & presentation:**
   - Preview locally: `python3 -m http.server --directory ~/dev/FORTHBrain-public/site 8765` -> `http://127.0.0.1:8765/`
   - Inspect `README.md`, `docs/releases/github-release-v0.1.0-alpha.1.md`, and `docs/announcements/ready-to-post/`.
2. **Complete GitHub identity privacy setup:**
   - GitHub **Settings -> Emails**: enable **Keep my email addresses private** and **Block command line pushes that expose my email**, and confirm your noreply address matches `121869+ripter@users.noreply.github.com`.
3. **Create the empty public GitHub repository:**
   - Create `ripter/FORTHBrain` on GitHub as an **empty** repository (do **not** initialize with README, license, or `.gitignore`).
   - Optionally enable **Private vulnerability reporting** under **Settings -> Advanced Security** (`SECURITY.md`).
4. **Complete independent final verification (MiniMax M4):**
   - Run a fresh MiniMax M4 verification against `~/dev/FORTHBrain-public` using `experiments/011c-final-publication-preparation/independent-final-review-handoff.md`.
5. **Complete pre-push domain verification & DNS setup (`forthbrain.org`):**
   - Follow Phases A and B of `experiments/011c-final-publication-preparation/namecheap-dns-setup.md` (add GitHub's account-level `_github-pages-challenge-ripter` `TXT` record in Namecheap Advanced DNS, verify domain on GitHub, and configure the 4 `A`, 4 `AAAA`, and `www` `CNAME` -> `ripter.github.io` records; remove Namecheap parking/redirect records).
6. **Create the final release tag & execute the explicit publication command (only after steps 1–5 pass):**
   - Run preflight (`experiments/011c-final-publication-preparation/release-preflight.md`), then from `~/dev/FORTHBrain-public`:
     ```sh
     git tag -a v0.1.0-alpha.1 -m "FORTHBrain v0.1.0-alpha.1"
     git push --atomic origin \
       refs/heads/main:refs/heads/main \
       refs/heads/release/v0.1.0-alpha.1:refs/heads/release/v0.1.0-alpha.1 \
       refs/tags/v0.1.0-alpha.1:refs/tags/v0.1.0-alpha.1
     ```
7. **Complete post-push GitHub Pages & HTTPS setup:**
   - In `ripter/FORTHBrain` -> **Settings -> Pages**, set Source to **GitHub Actions** (ensure `Settings -> Environments -> github-pages` allows `release/v0.1.0-alpha.1`), set Custom domain to `forthbrain.org`, and check **Enforce HTTPS** once TLS provisioning completes.
   - Upload `assets/branding/social-preview-github.png` in repository **Settings -> General -> Social preview**.
8. **Verify the public website and repository:**
   - Check `https://github.com/ripter/FORTHBrain` and `https://forthbrain.org` (HTML, SVG/PNG assets, `favicon`, HTTPS, and `data/development-costs.json`).
9. **Create the GitHub Release:**
   - Create the `v0.1.0-alpha.1` GitHub Release from the pushed `v0.1.0-alpha.1` tag using `docs/releases/github-release-v0.1.0-alpha.1.md`.
10. **Publish the prepared announcements manually:**
    - Post from `docs/announcements/ready-to-post/` (`bluesky-thread.txt`, `reddit-r-forth.md`, `general-announcement.md`, `ai-assisted-development-article.md`).
