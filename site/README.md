# FORTHBrain Static Website (`site/`)

Lightweight, dependency-free static website for FORTHBrain (`v0.1.0-alpha.1` proposed).

- **Zero external dependencies:** No JS frameworks, no CDNs, no external font requests, no analytics or tracking, and no server-side database or accounts.
- **Canonical data alignment:** All benchmark numbers match `experiments/011a-public-release-engineering/authoritative-release-claims.md` and `docs/benchmarks.md`; `site/data/development-costs.json` is an exact copy of `docs/development-costs.json`.

## Local Preview

From the repository root:

```sh
python3 -m http.server --directory site 8765
```

Then open `http://127.0.0.1:8765/` in a browser.

## Configuring Repository URL & Future Custom Domain

1. **Repository links:** Set `REPO_URL` (and optionally `BASE_URL`) in `site/config.js` once the public repository URL is confirmed. Until then, pages link cleanly within `site/` and document relative repository paths without assuming an unconfirmed domain or GitHub organization.
2. **GitHub Pages or static hosting:** Point GitHub Pages (or another static host) to `site/` (or deploy `site/` via a static build workflow).
3. **Custom domain (optional, after domain registration):**
   - Do **not** add a `CNAME` file until you have registered and verified DNS ownership of the domain.
   - Once registered, configure DNS `A`/`ALIAS` or `CNAME` records at your DNS provider, set the custom domain in your static host settings, and enforce HTTPS.
