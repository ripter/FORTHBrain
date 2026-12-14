# FORTHBrain 011C — Git Metadata & Category C Privacy Remediation

**Sanitized Publication Repository:** `~/dev/FORTHBrain-public`  
**Remediation Tool:** Deterministic `git fast-export` / `git fast-import` pipeline (`scripts/sanitize-public-repo.py`) using external gitignored rules (`build/tmp/011c/data/sanitization-rules.json`)  
**Export Pair Verified:** Canonical `C_EXPORT` (`4f38d46225aefd8f511d465db5d5ec11309a2f92`) -> Sanitized `P_EXPORT` (`77498c708fb83369a429968ad91b9ed2a0e01abc`)

> **Public redaction rule:** This manifest describes every category transformed without reproducing any original private email address, local hostname, OS username, legacy Codeberg handle, unrelated desktop app name, or unrelated local model filename.

---

## 1. Category D — Commit Author & Committer Metadata Remediation

- **Owner commits rewritten:** `218` of `220` reachable commits (`C_EXPORT` ancestry) had their personal email author/committer headers mapped to **`Chris Richards <121869+ripter@users.noreply.github.com>`**.
- **Third-party / independent reviewer commits preserved:** `2` commits authored by **`MiniMax-M4 <noreply@minimax.local>`** were preserved verbatim without alteration.
- **Preserved commit metadata:** Exact author timestamps, committer timestamps, commit subjects/bodies, and DAG parent topology (`220` commits, `0` signed commits affected — `git log --format='%G?'` confirmed `216` unsigned `N` commits at `011B` and `220` at `C_EXPORT`).
- **Consequence documented:** Rewriting author/committer headers and targeted Category C blobs changes Git commit SHA-1 hashes relative to `~/dev/FORTHBrain`. Historical `experiments/` reports referencing pre-publication commit hashes remain preserved; `history-equivalence-validation.json` provides the complete 1-to-1 original-to-public commit mapping.

---

## 2. Category C — Minimal Targeted Content Sanitization (Owner-Authorized, Public Export Only)

Applied strictly to text blobs inside `~/dev/FORTHBrain-public` (`708` of `3,139` tip files modified; `2,431` tip files 100% byte-identical; binary `.gz`/`.bin`/`.png`/`.ico` blobs untouched):

| Category | Information Removed / Anonymized | Replacement Form | Scientific Reproducibility Impact |
|---|---|---|---|
| **Developer home paths & OS username** | Historical `/Users/<dev-user>` paths (`9,250` occurrences across historical logs/tests) and `ps` leading OS username column | `/Users/<user>` and `<user>` (`Chris Richards` authorized public attribution preserved everywhere) | None — portable runtime config uses `FORTHBRAIN_MODELS_DIR` / `XDG_CACHE_HOME`; `test_config_portability_011a` still passes |
| **Local hostname** | Machine `.local` hostname in `002`/`003`/`003a` `environment.json` and `011b` audit logs | `<host>.local` | None — Apple M3 Max (`16` cores: `12 P + 4 E`), `128 GiB`, macOS `27.2.1` hardware fields preserved |
| **Historical Codeberg remote & legacy email/handle citations** | Personal Codeberg remote URL (`h001`, `011b`), masked personal Gmail citation (`011b`), and legacy author-handle references in `011b` audit files | `https://codeberg.org/<redacted>/FORTHBrain.git`, `<redacted-handle>`, `<legacy-handle> <[redacted-personal-email]>` (verified `https://github.com/ripter/FORTHBrain` and `ripter.github.io` preserved) | None |
| **Unrelated desktop process & local config breadcrumbs** | `ps` command lines, profile paths, channel/extension UUIDs, terminal env/PATH entries, local MCP helper paths, shell snapshot filenames, and local backup config filenames in `001`–`009i6` host snapshots & `011b` logs | `[redacted unrelated desktop process]`, `[redacted unrelated system extension]`, `[redacted-terminal]`, `[redacted local mcp process]`, `[redacted shell snapshot]`, `[redacted unrelated local config]` (preserved `Xcode.app`, `gforth`, `python`, `clang`, `llama-server`, CPU/memory/swap/load-average metrics, and `tools/cli/cli-theme.fs` terminal detection) | None — host contention caveats, CPU percentages, memory stats, and `009i5c`/`009i5cr` contamination conclusions preserved intact |
| **Unrelated local model inventory (`005-gguf-loading`)** | Unrelated pre-existing local GGUF model filenames and local Downloads directory reference in `005` and `011b` | `local-sample-q6_k.gguf`, `local-sample-q8_0.gguf`, `local-sample-model-{a..d}`, `<local-model-dir>` (preserved `SmolLM2-135M-Instruct-Q4_0.gguf`, `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, `Qwen3.8-27B-UD-Q8_K_XL.gguf`, `Qwen4-35B-A3B-UD-Q8_K_XL.gguf`, and all byte sizes, tensor counts, alignments, checksums, and timings) | None — `005` conclusion (zero pre-existing `q4_0` models) and tensor byte SHA-256 verification remain completely intact |

---

## 3. Private Archive Isolation

- `~/dev/FORTHBrain` remains completely untouched with all original files and original commit hashes intact.
- `~/dev/FORTHBrain-public` is an independent standalone repository (`alternates_exists: false`), has no Codeberg remote, and contains no `r001`/`r002` research branches, backup refs, reflogs, or `git-filter-repo` replacement refs.
