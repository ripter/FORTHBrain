# FORTHBrain 011C — Official Website & Domain Integration

**Official Domain:** `forthbrain.org`  
**Official Website:** `https://forthbrain.org`  
**Primary GitHub Repository:** `https://github.com/ripter/FORTHBrain`  
**Deferred Secondary Mirror:** Codeberg *(deferred until LLM-related hosting policies are clarified)*

---

## 1. Integrated Presentation Surface

All active project presentation files were updated to reference `https://forthbrain.org` and `https://github.com/ripter/FORTHBrain`, without claiming the remote site or repository is already live prior to publication:

- **Root & Community Docs:** `README.md`, `CONTRIBUTING.md`, `SECURITY.md`, `docs/visual-identity.md`, `docs/faq.md`, `docs/benchmarks.md`, `docs/demonstrations.md`, `.github/ISSUE_TEMPLATE/config.yml`.
- **Release Notes:** `docs/releases/v0.1.0-alpha.1.md` and `docs/releases/github-release-v0.1.0-alpha.1.md`.
- **Announcements & Ready-to-Post Copy:** `docs/announcements/{bluesky-thread,reddit-r-forth,general-announcement,ai-assisted-development-article}.md` and `docs/announcements/ready-to-post/*`.
- **Static Website (`site/`):**
  - `site/config.js`: sets `BASE_URL: "https://forthbrain.org"` and `REPO_URL: "https://github.com/ripter/FORTHBrain"`.
  - `site/styles.css`: aligned to the Colon Definition palette (`#278c72`/`#34b392` green and `#5288be`/`#68a4df` blue) with responsive navbar sizing for desktop and mobile.
  - All 7 HTML pages (`index.html`, `benchmarks.html`, `programmable.html`, `architecture.html`, `ai-development.html`, `history.html`, `faq.html`):
    - `<link rel="canonical" href="https://forthbrain.org/...">`
    - Complete Open Graph (`og:type`, `og:site_name`, `og:title`, `og:description`, `og:url`, `og:image` `https://forthbrain.org/assets/social-preview-github.png`) and Twitter Card (`summary_large_image`) tags.
    - Relative favicon (`assets/favicon.svg`, `assets/favicon-32.png`, `assets/favicon.ico`, `assets/favicon-180.png`) and header logo (`assets/website-header-{light,dark}.svg`) paths that resolve identically under `http://127.0.0.1:8765/` and `https://forthbrain.org/`.
    - Zero external fonts, zero CDNs, zero analytics/tracking scripts, zero `/Users/` developer paths, and no premature `site/CNAME` file.
