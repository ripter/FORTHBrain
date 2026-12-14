# 011E — Deployment Workflow Validation

Purpose: verify `.github/workflows/deploy-pages.yml` against current official GitHub Actions
releases, replace the Node 20 pins with current supported Node 24 versions, and validate the
workflow and deployment artifact locally without triggering any remote run.

---

## 1. Context: Node 20 Removal

GitHub retired the Node 20 runtime on **2026-09-23**
([changelog](https://blog.github.com/changelog/2026-09-23-node-20-is-no-longer-available-in-github-actions/)).
Actions declaring `node20` are force-run on Node 24 with deprecation warnings; the temporary
`ACTIONS_ALLOW_USE_UNSECURE_NODE_VERSION` opt-out is gone. All four previously pinned actions
resolved to Node 20.

---

## 2. Current Official Stable Releases (verified 2026-12-14)

Verified via the GitHub Releases API and by inspecting each pinned tag's `action.yml` (including the
composite-action dependency of `upload-pages-artifact`).

| Action | Releases API (latest stable) | Runtime in `action.yml` |
|---|---|---|
| `actions/checkout` | `v5.1.0`, `v6.1.0`, `v7.0.1` | `node24` (all) |
| `actions/configure-pages` | `v6.0.0` | `node24` |
| `actions/upload-pages-artifact` | `v5.0.0` | composite; uploads via `actions/upload-artifact@bbbca2ddaa…` (`# v7.0.0`), which is `node24` |
| `actions/deploy-pages` | `v5.0.1` | `node24` |

Composite-action dependency check:

- `upload-pages-artifact@v3` → `actions/upload-artifact@v4` (**node20**) — deprecated.
- `upload-pages-artifact@v4` → `actions/upload-artifact@ea165f8d…` (**node20**) — deprecated.
- `upload-pages-artifact@v5.0.0` → `actions/upload-artifact@bbbca2ddaa5d8feaa63e36b76fdaad77386f024f`
  (`# v7.0.0`, **node24**) — supported.

Version choice: the 011D review recommended `checkout@v5+`, `configure-pages@v6`,
`upload-pages-artifact@v5`, `deploy-pages@v5`. This assignment pins the current stable releases
`checkout@v5.1.0`, `configure-pages@v6.0.0`, `upload-pages-artifact@v5.0.0`,
`deploy-pages@v5.0.1`. (`checkout` also has newer stable majors `v6`/`v7`; `v5.1.0` is the lowest
current stable that satisfies the review's `v5+` requirement and minimizes behavior drift for a
first deployment, while `v6`/`v7` remain available future bumps. All three are `node24`.)

---

## 3. Pins Applied (immutable commit SHAs with readable comments)

| Step | Pin | Comment |
|---|---|---|
| Checkout repository | `actions/checkout@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09` | `# v5.1.0` |
| Setup Pages | `actions/configure-pages@45bfe0192ca1faeb007ade9deae92b16b8254a0d` | `# v6.0.0` |
| Upload Pages artifact | `actions/upload-pages-artifact@fc324d3547104276b827a68afc52ff2a11cc49c9` | `# v5.0.0` |
| Deploy to GitHub Pages | `actions/deploy-pages@368f82528645a54fb793d4d04e342629a3f51346` | `# v5.0.1` |

All four SHAs confirmed present as the tag commits via `git ls-remote` against
`github.com/<owner>/<repo>.git` (immutable, not guessable major numbers).

---

## 4. Workflow Properties (retained unchanged)

- Automatic deployment restricted to `release/v0.1.0-alpha.1` (`on.push.branches`) and guarded manual
  dispatch (job-level `if: github.ref == 'refs/heads/release/v0.1.0-alpha.1' ||
  startsWith(github.ref, 'refs/heads/release/v')`).
- Deploys **only** `site/` (`upload-pages-artifact` with `path: site`).
- Least-privilege permissions: `contents: read`, `pages: write`, `id-token: write`.
- No secrets; OIDC `id-token` only.
- Single-flight concurrency (`group: pages`, `cancel-in-progress: false`).
- Static website validation before upload: required files, `docs/`↔`site/` cost-JSON parity, all
  `site/**/*.svg` XML-valid, allowed extensions only, no `gmail.com`, no real developer home paths
  (P-2 regex), no analytics/CDN/font references, every referenced local asset exists.
- No arbitrary third-party setup scripts; only first-party `actions/*` are used.

---

## 5. Local Validation Performed

1. **YAML parse** of `.github/workflows/deploy-pages.yml` — valid (Ruby `psych`), expected jobs
   (`validate_and_stage`, `deploy`) and permissions.
2. **Inline workflow validation logic** executed locally against `site/` — PASS (required pages,
   JSON parity, SVG parse, extensions, privacy regexes, asset existence).
3. **`validate-release-011c.py --repo .`** — PASS after cost-summary and workflow-pin assertions
   were updated to the 011D-inclusive totals and the Node 24 SHAs (the script is the repository's
   live release-validation harness, not a historical archive).
4. **Portability test** (`tests.test_config_portability_011a`) — PASS (3/3).
5. **Activation-demo and portable-startup suites** (`tests.test_activation_demo_011a`,
   `tests.test_portable_startup_011a`) — PASS, confirming no production behavior change.
6. **Bluesky lengths** — 9 posts each ≤ 300 chars (validated by `validate-release-011c.py`).

No remote workflow was triggered; no GitHub Pages setting was changed remotely; no DNS, repository,
or tag action was performed.

---

## 6. Deployment Sequencing (D-2/D-3) — Verified Against Official Docs

Official GitHub Pages documentation (fetched 2026-12-14):

- **Custom domain:** "Make sure you add your custom domain to your GitHub Pages site before
  configuring your custom domain with your DNS provider." Account-level verification is recommended
  *before* adding the domain to the repository.
- **Publishing source:** with a custom GitHub Actions workflow the Source must be **GitHub Actions**
  under **Settings → Pages → Build and deployment**; GitHub Pages does not associate a specific
  workflow, but the Pages settings link to the most recent deploying run.
- **Enforce HTTPS** can take up to 24 hours to become available.

The owner checklist (`PUBLICATION-CHECKLIST.md`) and this archive's
[`final-publication-preflight.md`](final-publication-preflight.md) encode the corrected order:
(1) account-level TXT verification before the push; (2) push; (3) enable Pages Source = GitHub
Actions; (4) restrict the `github-pages` environment to `release/v0.1.0-alpha.1`; (5) confirm/rerun
the initial deployment; (6) assign the custom domain on the repository; (7) then configure Namecheap
DNS; (8) HTTPS provisioning + Enforce HTTPS; (9) final verification. The first push alone does not
make the website live.
