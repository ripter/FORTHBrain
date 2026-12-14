# FORTHBrain `v0.1.0-alpha.1` Launch Checklist

**Current Status:** **NOT READY TO PUBLISH** — Technical & presentation preparation complete (`011A` + `011B`), **blocked on Category D historical Git commit metadata privacy remediation and owner sign-off**.

---

## Pre-Publication Gates

- [x] `011A` technical release engineering & `375/375` broad regression verified (`9216312`)
- [x] Copyright updated to `Copyright (c) 2026 Chris Richards` under MIT (`LICENSE`, `THIRD_PARTY_NOTICES.md`)
- [x] Provisional visual identity, diagrams, benchmark charts, and demo captures created & validated (`assets/`)
- [x] Root landing page (`README.md`), `AI-DEVELOPMENT.md`, `docs/development-costs.{md,json}`, `docs/benchmarks.md`, `docs/faq.md`, community templates, release notes, and launch kit drafted & cross-checked
- [x] Lightweight static website built & HTTP-verified locally (`site/`)
- [x] Local release candidate branch `release/v0.1.0-alpha.1` created without rewriting `main`
- [ ] **Owner decisions confirmed** (`owner-decisions.md`: version/branch, logo, domain, repo URL, security contact, announcement wording)
- [ ] **Category D historical email remediation executed** on a separate publication export (`git filter-repo --mailmap` replacing personal Gmail across `213+` commits) & re-audited (`privacy-audit.py --ref <public-branch>` -> Status `A` or owner-approved `B`)
- [ ] **Independent final release review** completed against `final-review-handoff.md`
- [ ] **Owner explicit publication authorization** -> push single verified branch & tag `v0.1.0-alpha.1`, upload GitHub social preview (`assets/branding/social-preview-github.png`), enable static site hosting, and post approved announcements manually.

---

## Local Preview Instructions (For Owner Review)

1. **Preview static website locally:**
   ```sh
   python3 -m http.server --directory site 8765
   # Open http://127.0.0.1:8765/
   ```
2. **Re-run safe privacy audit (prints only masked emails & counts):**
   ```sh
   python3 experiments/011b-public-presentation/scripts/privacy-audit.py --ref release/v0.1.0-alpha.1
   ```
3. **Re-run presentation & archive checks:**
   ```sh
   python3 experiments/011b-public-presentation/scripts/validate-presentation.py
   python3 experiments/011b-public-presentation/scripts/verify-archive-integrity.py
   ```
