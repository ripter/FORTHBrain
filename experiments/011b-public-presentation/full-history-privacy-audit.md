# FORTHBrain 011B — Full-History Privacy & PII Audit

**Audit target:** Full working tree + complete reachable Git history (`215`+ commits on `main` / proposed `release/v0.1.0-alpha.1`, `223`+ across `--all` refs, `3,625`+ unique reachable blobs, tags, filenames, commit messages, author/committer metadata, and image/PNG metadata)  
**Reproducible audit script:** [`scripts/privacy-audit.py`](scripts/privacy-audit.py)  
**Machine-readable coverage summary:** [`privacy-audit-coverage.json`](privacy-audit-coverage.json)  
**Publication privacy verdict:** **Category C — Public release is BLOCKED until historical personal email metadata in reachable commits is remediated.**

> **Redaction policy:** Zero raw personal email addresses or private literals are reproduced in this report or in `privacy-audit-coverage.json`.

---

## 1. Classification Summary (Categories A–E)

| Category | Definition | Findings in Reachable History (`release/v0.1.0-alpha.1` / `main`) | Severity | Disposition |
|---|---|---|---|---|
| **A. Authorized public attribution** | Explicitly approved owner attribution | `Chris Richards` (`LICENSE`, `THIRD_PARTY_NOTICES.md`, `AI-DEVELOPMENT.md`, `README.md`, `site/`). | None | **Approved & retained** |
| **B. Harmless technical metadata** | Expected tooling, synthetic prompts, policy safeguards | Synthetic `W3`/`CARD` prompts; `MiniMax-M4 <noreply@minimax.local>` (`2` commits + `011A` audit citation); `.claude/settings.json` & `CLAUDE.md` (policy safeguards, zero secrets); `96` scientific blobs `> 500 KB` in `experiments/`; `forthbrain.local` test strings; `127.0.0.1` loopback URLs; `huggingface.co` / `complang.tuwien.ac.at` URLs; PNG assets stripped via `magick -strip`. | None / Informational | **Safe to retain** |
| **C. Potentially identifying metadata requiring owner review** | Non-secret host/account breadcrumbs in historical records | 1) `/Users/<user>/...` paths in `experiments/` (`673`+ files, `9,239` total reachable blob occurrences across `74` pre-011A historical files outside `experiments/` + `experiments/` logs; **`0` at current `HEAD` outside `experiments/`**).<br>2) Local hostname `<host>.local` (`3` files: `002`, `003`, `003a` `environment.json`) and desktop app names in `ps` snapshots (`001a`, `002`, `003`, `003a` e.g., `Xcode.app` and redacted unrelated desktop apps).<br>3) `<redacted-handle>` Codeberg remote URL in `experiments/h001-workspace-housekeeping/workspace-inventory.json` and historical pre-011B `docs/development-workspace.md` blobs (`0` hits in active `docs/` at `HEAD`).<br>4) Local model inspection inventory in `005-gguf-loading` (`<local-model-dir>`, `~/dev/localGGUF`) and `[redacted unrelated local config]` filename mention in `009i6r2`. | Low–Medium (Owner decision) | **Present for owner review** (see `owner-decisions.md`; preserve `experiments/` unless owner authorizes sanitization) |
| **D. Private information requiring remediation** | Unapproved personal identifying data | **Owner's personal Gmail address and `<legacy-handle>` author/committer identity in `213`+ reachable Git commits** on `main` and `release/v0.1.0-alpha.1` (absent from file blobs and commit messages, present in commit headers). | **High (Publication Blocker)** | **BLOCKED** — requires separate owner-authorized history sanitization on a publication export (see `git-metadata-privacy-review.md`) |
| **E. Credentials, secrets, or sensitive user artifacts** | API keys, private keys, weights, private chats | `0` API keys/tokens/private keys; `0` tracked `.gguf` weights or compiled inference `.dylib` binaries; `0` private conversations or owner character cards; `0` phone numbers or street addresses; `2` protected recovery drafts (`tests/qwen27b-{exec,generate}-009i2b.fs`) remain **untracked**. | None | **Clean** |

---

## 2. Scan Coverage & Methodological Limitations

### Coverage Verified
- **Commits & Refs:** `100%` of reachable commits (`215`+ on `main`, `223`+ across `--all`), commit messages, author/committer names and emails, and Git tags (`0` tags).
- **Objects & Blobs:** `100%` of reachable non-binary text blobs (`3,625`+ blobs at `HEAD`) inspected for emails, `/Users/*` paths, secret/key prefixes (`sk-`, `ghp_`, `hf_`, `AIza`, `AKIA`, `BEGIN ... PRIVATE KEY`), `.local` hostnames, URLs, and handles.
- **Images & Demos:** SVG sources inspected as plain text; PNG files generated with `magick -strip` and verified free of host/path properties; live Demos A–C checked for zero `/Users/<user>` paths or private chats.
- **Active Tree Enforcement:** `tests/test_config_portability_011a.py` passes (`0` `/Users/<user>` hits outside `experiments/`).

### Limitations (Explicitly Disclosed)
- **No mathematical proof of PII absence:** Automated regex and entropy/prefix checks plus targeted manual review cannot mathematically prove the absence of every conceivable unlisted personal identifier across `3,000+` files and binary `.gz`/`.bin` numerical dumps.
- **Compressed/binary blobs:** Binary files containing `\x00` in the first `1024` bytes (such as `.bin`, `.gz`, `.png`, `.ico`) were not decoded line-by-line during the text-blob pass; spot checks confirmed they are numerical logit dumps (`009i5a*`, `009i5b`, `010a`), `.csv.gz` dot-product validation tables (`001a`, `002`), and stripped branding PNGs/ICO.
