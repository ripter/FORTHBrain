# 011D — Owner Launch Checklist

Short, actionable sequence. Nothing here has been executed by the reviewing agent.

## Before tagging (decide or fix)

- [ ] **C-1** — Decide on the 0.8B counter-example figures (`155.3` vs `45.3 tok/s`): correct them
      with archived values, re-measure, or keep only the ratio. See `claims-and-cost-review.md` §2.
- [ ] **D-1** — Bump the four GitHub Actions pins to Node 24 majors in
      `.github/workflows/deploy-pages.yml` (or accept deprecation warnings):
      `checkout@v4→v5+`, `configure-pages@v5→v6`, `upload-pages-artifact@v3→v5`, `deploy-pages@v4→v5`.
- [ ] **H-1** — Correct `2,431 / 708` to `2,424 / 715` in the two 011C prose documents.
- [ ] **C-2** — Append an `011D` entry to `docs/development-costs.json` and `docs/development-costs.md`.

## Publish

- [ ] Enable GitHub email privacy (keep addresses private; block pushes exposing your email).
- [ ] Create the **empty** `ripter/FORTHBrain` repository (no README/license/`.gitignore`).
- [ ] Run the preflight in `final-publication-preflight.md` §2.
- [ ] Create the annotated tag `v0.1.0-alpha.1` and verify it points at the release tip and carries
      the public tagger identity.
- [ ] Run the atomic push of `main`, `release/v0.1.0-alpha.1`, and the tag.

## Website

- [ ] **Settings → Pages → Source → GitHub Actions** (required; the push alone does not publish).
- [ ] Re-run the workflow if its first run preceded that setting.
- [ ] Restrict the `github-pages` environment to `release/v0.1.0-alpha.1`.
- [ ] **Settings → Pages → Custom domain** → `forthbrain.org` → Save.
- [ ] Then add Namecheap DNS: four apex `A`, four apex `AAAA`, `www` `CNAME` → `ripter.github.io`;
      remove parking/redirect records; no wildcard records.
- [ ] Wait for the certificate, then enable **Enforce HTTPS**.
- [ ] Upload `assets/branding/social-preview-github.png` as the repository social preview.

## Finish

- [ ] Create the GitHub Release from the tag using
      `docs/releases/github-release-v0.1.0-alpha.1.md`.
- [ ] Post the announcements from `docs/announcements/ready-to-post/`.
- [ ] Verify `https://github.com/ripter/FORTHBrain` and `https://forthbrain.org`.
