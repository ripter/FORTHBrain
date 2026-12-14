# FORTHBrain 011B — Static Website Validation

**Date:** `2026-12-14`  
**Target directory:** [`site/`](../../site/)

---

## 1. Architecture & Dependency Checks

- **Zero external frameworks, CDNs, or analytics:** Verified zero external `http://`, `https://`, or `//` `href`/`src` attributes across all `7` HTML pages (`index.html`, `benchmarks.html`, `programmable.html`, `architecture.html`, `ai-development.html`, `history.html`, `faq.html`). (`https://huggingface.co/...` appears only inside the plain-text `<pre>` model download snippet on `index.html`.)
- **Domain neutrality:** Verified zero `CNAME` file and zero assumed ownership of `forthbrain.com`, `forthbrain.org`, or any final GitHub repository URL. `site/config.js` leaves `BASE_URL` and `REPO_URL` blank until owner confirmation and acts only as progressive enhancement.
- **Data parity:** Confirmed `site/data/development-costs.json` is byte-for-byte identical to `docs/development-costs.json`, and all benchmark numbers (`20.43`, `19.25`, `4.044`, `4.004`, `10.82`, `11.58`, `2.734`, `2.733`, `27.72`, `52.47`, `29.56`, `155.3`, `45.3`) match `experiments/011a-public-release-engineering/public-benchmark-results.md` and `docs/benchmarks.md`.

---

## 2. Responsive Layout & Live Local Server Verification

- **CSS checks (`site/styles.css`):** Verified `@media (max-width: 800px)` responsive breakpoint, `prefers-color-scheme: dark` theme support, flexible `.grid` (`repeat(auto-fit, minmax(260px, 1fr))`), and horizontal overflow wrappers (`.table-wrap`, `pre { overflow-x: auto }`).
- **Live HTTP verification (`python3 -m http.server --directory site 18765`):** Served all `7` HTML pages and `13` unique referenced local assets (`styles.css`, `config.js`, SVGs, favicons, `data/development-costs.json`) across `27` HTTP `GET` checks — **27/27 returned HTTP `200 OK`**, and the temporary server terminated cleanly after checks.

---

## 3. Local Preview Command

```sh
python3 -m http.server --directory site 8765
```

Open `http://127.0.0.1:8765/` in desktop or mobile browser viewports.
