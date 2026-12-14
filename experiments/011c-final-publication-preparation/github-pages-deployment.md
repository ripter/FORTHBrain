# FORTHBrain 011C — GitHub Pages Automatic Deployment Configuration

**Workflow file:** [`.github/workflows/deploy-pages.yml`](../../.github/workflows/deploy-pages.yml)  
**Artifact directory:** `site/` (dependency-free static HTML/CSS/JS/SVG/PNG/ICO/JSON)

---

## 1. Workflow Security & Scope Design

- **Branch restriction:** Automatic deployment triggers **only** on `push` to `release/v0.1.0-alpha.1` (plus manual `workflow_dispatch` guarded by `github.ref == 'refs/heads/release/v0.1.0-alpha.1' || startsWith(github.ref, 'refs/heads/release/v')`). Unfinished development commits on `main` and arbitrary `pull_request` events never trigger deployment.
- **Official pinned GitHub Pages actions (v4/v5/v3/v4):**
  - `actions/checkout@v4`
  - `actions/configure-pages@v5`
  - `actions/upload-pages-artifact@v3` (`path: site`)
  - `actions/deploy-pages@v4`
- **Least-privilege permissions:** `contents: read`, `pages: write`, `id-token: write`.
- **Single-flight concurrency:** `group: pages`, `cancel-in-progress: false` (prevents cancelling in-flight production deployments).
- **Pre-upload validation step:** Runs inline Python checks verifying all 7 HTML pages, `styles.css`, `config.js`, exact parity of `site/data/development-costs.json` with `docs/development-costs.json`, valid XML for all `site/**/*.svg`, allowed static file extensions only, zero `gmail.com` / developer home paths, zero external analytics/CDNs/fonts, and existence of every referenced local asset/route.
- **Artifact isolation:** Uploads **only** `site/`; repository-only files (`experiments/`, `.git/`, scripts, `build/`) are excluded from the Pages artifact.

---

## 2. Required Owner Account/Repository Configuration (Post-Repo-Creation)

A workflow file alone does not enable GitHub Pages or configure custom-domain DNS. In `https://github.com/ripter/FORTHBrain`:
1. **Pages Source:** Open **Settings -> Pages -> Build and deployment -> Source** and select **GitHub Actions**.
2. **Environment Branch Policy (`github-pages`):** Under **Settings -> Environments -> `github-pages` -> Deployment branches and tags**, restrict allowed branches to **Selected branches** and add `release/v0.1.0-alpha.1` (and future approved release patterns such as `release/v*` when ready).
3. **Future release branches:** Update `.github/workflows/deploy-pages.yml` (`on.push.branches`) on the new release branch (e.g., `release/v0.2.0`) and ensure `github-pages` environment rules permit it.
4. **No remote workflow was triggered during `011C`.**
