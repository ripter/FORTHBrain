# 011D — Website and Deployment Readiness Review

**Purpose:** Verify `.github/workflows/deploy-pages.yml`, the static website, and the prepared
domain/DNS instructions against current official GitHub Pages and Namecheap documentation, and
provide the shortest accurate owner sequence.

---

## 1. Workflow Verification

| Check | Result |
|---|---|
| Automatic deployment restricted to the intended release branch | PASS — `on.push.branches: [release/v0.1.0-alpha.1]` |
| Manual dispatch cannot deploy an unauthorized branch | PASS — job-level guard `if: github.ref == 'refs/heads/release/v0.1.0-alpha.1' \|\| startsWith(github.ref, 'refs/heads/release/v')`; a dispatch from `main` skips the job |
| Only `site/` is deployed | PASS — `actions/upload-pages-artifact` with `path: site` |
| Permissions | PASS — `contents: read`, `pages: write`, `id-token: write` (least privilege for Pages) |
| Secrets | PASS — none required (OIDC `id-token`) |
| Concurrency | PASS — `group: pages`, `cancel-in-progress: false` |
| Pre-upload validation | PASS — required files, cost-JSON parity, SVG validity, allowed extensions, no analytics/CDN/font references, and existence of every referenced local asset |
| Repository artifacts published as website content | None — only `site/` is uploaded; `experiments/`, `.git/`, `build/`, and scripts are excluded |

**Finding D-1 (bounded):** all four pinned actions resolve to the **Node 20** runtime, which GitHub
removed from Actions runners on 2026-09-23 (actions declaring `node20` are force-run on Node 24 with
a deprecation warning):

| Pinned | Runtime | Current major | Runtime |
|---|---|---|---|
| `actions/checkout@v4` | `node20` | `v5`/`v7` | `node24` |
| `actions/configure-pages@v5` | `node20` | `v6` | `node24` |
| `actions/upload-pages-artifact@v3` | composite → `upload-artifact@v4` (`node20`) | `v5` | composite → `upload-artifact@v7` |
| `actions/deploy-pages@v4` | `node20` | `v5` | `node24` |

The workflow has never been run remotely, so the first deployment is also its first real test. The
owner should either bump the four pins before tagging (a four-line change on the release branch), or
accept deprecation warnings in the first public Actions run. The pinned majors are still maintained
(each received 2026 releases), so this is a bounded readiness item, not a blocker.

---

## 2. Static Website Verification

Served locally from `site/` and inspected independently of the workflow's own validation:

- **33/33** files served with HTTP `200`.
- **0** broken local references, including in-page anchors.
- All internal links and `assets/*` references are **relative**, so they resolve both at a subpath
  and at the `https://forthbrain.org/` custom-domain root.
- **0** external trackers, CDNs, or font requests; external links are limited to `forthbrain.org`
  and `github.com/ripter/FORTHBrain` (plus one plain-text model download URL).
- No private information: the full-history privacy scan covers every `site/` blob and found none.
- No `site/CNAME` file — correct for a GitHub Actions publishing source (GitHub stores the custom
  domain in repository settings; a committed `CNAME` is ignored and not required).

---

## 3. Domain and DNS Instructions — Reviewed Against Current Documentation

| Prepared instruction | Official guidance | Result |
|---|---|---|
| Account-level TXT verification at `_github-pages-challenge-<user>` before pointing DNS | GitHub: verify in **profile** Settings → Pages → Add a domain; keep the TXT record permanently | Correct |
| Apex `A` records `185.199.108.153`, `.109.153`, `.110.153`, `.111.153` | Identical in current GitHub docs | Correct |
| Apex `AAAA` records `2606:50c0:8000::153` … `8003::153` | Identical; GitHub recommends keeping `A` records alongside | Correct |
| `www` `CNAME` → `ripter.github.io` (no repository name) | Identical | Correct |
| Remove Namecheap parking/URL-redirect records | Namecheap: remove conflicting records for the same host; GitHub: remove provider default records | Correct |
| No wildcard DNS records | GitHub explicitly warns against wildcards | Correct |
| No `CNAME` on `@` | Correct (apex must use `A`/`AAAA`/`ALIAS`) | Correct |
| HTTPS via GitHub Pages, then **Enforce HTTPS** | GitHub: the option can take up to 24 hours to become available | Correct |
| Domain-takeover precautions | Verified domain + add the custom domain to the site **before** pointing DNS | **See D-2** |

**Finding D-2 (bounded):** the prepared sequence configures Namecheap DNS (Phase B) *before* the
custom domain is added to the repository (Phase C). GitHub's current guidance is the reverse —
*"Make sure you add your custom domain to your GitHub Pages site before configuring your custom
domain with your DNS provider"* — to avoid a takeover window. Account-level verification mitigates
the risk, but the corrected order is simpler and safer.

**Finding D-3 (sequencing):** GitHub Pages must be enabled (**Settings → Pages → Build and
deployment → Source → GitHub Actions**) before the workflow can deploy. **The first push alone will
not make the website live.** If the workflow runs before Pages is enabled, the deployment step
fails; the run must then be repeated after enabling Pages.

---

## 4. Shortest Accurate Owner Sequence (Website)

1. Create the empty `ripter/FORTHBrain` repository.
2. Push `main`, `release/v0.1.0-alpha.1`, and the tag (see `final-publication-preflight.md`).
3. **Settings → Pages → Source → GitHub Actions** (required before any deployment can succeed).
4. **Settings → Environments → `github-pages` → Deployment branches and tags** → restrict to
   `release/v0.1.0-alpha.1` (defence in depth; the workflow already guards the branch).
5. Re-run the workflow if the first run failed before Pages was enabled; confirm a successful
   deployment.
6. **Settings → Pages → Custom domain** → `forthbrain.org` → Save (GitHub will report the DNS check
   as pending).
7. In Namecheap **Advanced DNS**, add the four apex `A` records, the four apex `AAAA` records, and
   the `www` `CNAME` → `ripter.github.io`; remove any parking/redirect records for `@` and `www`.
8. Wait for DNS propagation and certificate provisioning, then enable **Enforce HTTPS**.
9. Verify: `dig +short A forthbrain.org`, `dig +short AAAA forthbrain.org`,
   `dig +short CNAME www.forthbrain.org`, `curl -I https://forthbrain.org`.

Do not point DNS at an unclaimed or unconfigured destination, and do not use wildcard records.

---

## 5. Branding Verification (Presentation)

- The authoritative `assets/branding/forthbrain-colon-definition.svg` is **byte-identical** to the
  owner-supplied `assets/branding/concepts/forthbrain-colon-definition.svg`
  (SHA-256 `6b58b3a1…bbe82`), and both the SVG and PNG are byte-identical to the private originals.
- All 25 active branding/site SVGs reproduce the approved geometry exactly: eight lattice nodes,
  the green colon at `x=20`, and the green semicolon at `x=240`, in the approved two-colour palette
  (`#278c72` / `#5288be` on light surfaces; lighter tints `#34b392` / `#68a4df` on dark surfaces for
  contrast).
- `README.md` uses the approved header; every site page uses the approved header, and the index uses
  the approved logo with alt text "FORTHBrain Colon Definition logo". Favicons and social graphics
  derive from the same geometry.
- The three rejected concepts are retained as historical records only and are **not** referenced by
  any active presentation surface.
- No PNG metadata chunks and no SVG author/metadata traces exist in any generated public asset.
- The logo was not redesigned.
