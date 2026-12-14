# FORTHBrain 011B — Presentation Validation Summary

**Validator script:** [`scripts/validate-presentation.py`](scripts/validate-presentation.py)

## Checks Executed & Verified

1. **Markdown relative link integrity:** Verified `244` non-external relative links across `README.md`, `AI-DEVELOPMENT.md`, `CONTRIBUTING.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`, `docs/**/*.md`, and `experiments/011b-public-presentation/*.md` resolve to existing targets (`0` broken links).
2. **SVG & PNG asset integrity:**
   - Parsed all `28` `.svg` files under `assets/` and `site/` as valid XML.
   - Verified PNG pixel dimensions via `sips`: `social-preview-github.png` (`1280×640`), `social-card-bluesky.png` (`1200×675`), `social-card-square.png` (`1080×1080`), `favicon-32.png` (`32×32`), `favicon-180.png` (`180×180`).
   - Visually inspected rendered social cards, architecture diagram, and benchmark charts via `read_file` and stripped PNG metadata with `magick -strip`.
3. **Bluesky character limits (`docs/announcements/bluesky-thread.md`):** Programmatically verified all `9` posts are `<= 270` characters (`247`–`266` chars), preserving >= `34` chars of headroom under Bluesky's 300-grapheme limit for URLs.
4. **Prohibited claims & PII checks:** Verified zero occurrences of `1.07e-7`, `8.29e-7`, `gmail.com`, `/Users/<user>`, unqualified superiority phrasing, or vectorized SiLU claims across all presentation, website, and SVG files.
5. **Portability regression test (`tests/test_config_portability_011a.py`):** Executed full `3/3` test suite with GCC-built Gforth `1.0.2` (`0` failures, `0` skips).
6. **Cost ledger parity:** Confirmed `docs/development-costs.json` and `site/data/development-costs.json` are identical and reconcile to `$217.99` (post-`008E`) / `$304.44` (non-overlapping lower bound).
