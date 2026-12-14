# FORTHBrain 011C — Final Static Website & Pages Artifact Validation

**Target Directory:** `~/dev/FORTHBrain-public/site`  
**Local Preview Command:**
```sh
python3 -m http.server --directory ~/dev/FORTHBrain-public/site 8765
# Open http://127.0.0.1:8765/
```

---

## 1. Local HTTP & Artifact Validation Results

| Check | Coverage | Observed Result |
|---|---|---|
| **Local `http.server` route & asset sweep** | `33` GET requests (`/` + all `7` HTML pages + `styles.css` + `config.js` + `data/development-costs.json` + all `22` files under `site/assets/`) | **33/33 `200 OK`** (`0` missing assets or 404s) |
| **Approved Colon Definition branding** | `<picture>` navbar (`website-header-{light,dark}.svg`) + hero logo (`forthbrain-logo-{light,dark}.svg`) + favicons (`favicon.svg`, `favicon-32.png`, `favicon-180.png`, `favicon.ico`) | Verified on all 7 pages |
| **Domain & repository URLs** | `<link rel="canonical" href="https://forthbrain.org/...">`, Open Graph (`og:url`, `og:image`), Twitter cards, `site/config.js` (`BASE_URL`, `REPO_URL`), nav/footer GitHub links | Verified on all 7 pages |
| **Cost ledger parity** | `site/data/development-costs.json` vs `docs/development-costs.json` | Byte-identical (`$304.44` AI API + `$67.40` domain = `$371.84` combined subtotal; `is_complete_project_cost: false`) |
| **SVG XML & PNG metadata** | `41` repo SVGs (`ET.parse`), all `site/assets/*.png` chunks | `0` XML errors, `0` metadata chunks |
| **Zero external dependencies / tracking** | CSS, JS, HTML inspection | `0` external fonts, `0` CDNs, `0` analytics/tracking scripts, `0` `/Users/` paths, `0` `gmail.com` strings |
| **GitHub Pages workflow & artifact isolation** | `.github/workflows/deploy-pages.yml` | Triggers on `release/v0.1.0-alpha.1` (+ guarded `workflow_dispatch`), least-privilege permissions, uploads strictly `path: site` |
| **Responsive CSS** | `site/styles.css` | Fluid `.grid`, `.table-wrap` horizontal scroll, `@media (max-width: 800px)` mobile header/typography rules, light/dark `prefers-color-scheme` support |
