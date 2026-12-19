# FORTHBrain Static Website (`site/`)

Dependency-free static website for FORTHBrain (`v0.1.0-alpha.2`), published to **[https://forthbrain.org](https://forthbrain.org)** from approved release branches via GitHub Pages (`.github/workflows/deploy-pages.yml`).

- **Zero external dependencies:** No JS frameworks, no CDNs, no external font requests, no analytics or tracking, and no server-side database or accounts.
- **Canonical data alignment:** All benchmark numbers match `experiments/011a-public-release-engineering/authoritative-release-claims.md` and `docs/benchmarks.md`; `site/data/development-costs.json` is an exact copy of `docs/development-costs.json`.
- **Relative asset & route paths:** All internal links and `assets/*` paths resolve cleanly both at `http://127.0.0.1:8765/` during local preview and at the `https://forthbrain.org/` custom-domain root.

## Local Preview

From the repository root:

```sh
python3 -m http.server --directory site 8765
```

Then open `http://127.0.0.1:8765/` in a browser.

## Deployment & Custom Domain Notes

- **Automatic deployment workflow:** `.github/workflows/deploy-pages.yml` validates `site/` and deploys strictly on pushes to the approved release branches (`release/v0.1.0-alpha.1`, `release/v0.1.0-alpha.2`; plus guarded `workflow_dispatch`), never silently publishing unfinished `main` commits.
- **Custom domain (`forthbrain.org`):** Account-level GitHub verification (`_github-pages-challenge-ripter`), Namecheap DNS records, and GitHub Repository Settings -> Pages -> Custom domain / Enforce HTTPS are documented in `experiments/011c-final-publication-preparation/namecheap-dns-setup.md`. Do **not** commit an unverified `site/CNAME` prematurely when deploying via GitHub Actions.
