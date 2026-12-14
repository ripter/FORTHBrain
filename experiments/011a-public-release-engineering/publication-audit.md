# FORTHBrain 011A — Comprehensive Publication Audit (§18)

**Scope audited:** Full working tree (`2,980` tracked files + untracked files) AND full reachable Git history (`217` commits, all reachable trees/blobs via `git rev-list --objects --all` and `git log --all`).  
**Method:** Automated static audit (`build/tmp/011a/pub-audit-summary.json`) checking credentials/secrets, private configuration, personal information, developer-specific absolute paths, private conversation/character cards, model weights, generated binaries, large tracked blobs, third-party code/notices, Git author metadata, remotes, deleted historical files, and `.gitignore` coverage. Zero sensitive literal values are printed in this report.

---

## 1. Executive Summary & Blocker Assessment

| Audit Category | Working Tree Finding | Reachable History Finding | Severity | Disposition |
|---|---|---|---|---|
| **Credentials, API keys, private keys** | `0` matches | `0` matches | None | Clean |
| **Model weights (`.gguf`, `.safetensors`, etc.)** | `0` tracked (`build/` ignored) | `0` commits | None | Clean |
| **Compiled binaries (`.dylib`, `.so`, `.o`, `.a`)** | `0` tracked (`build/` ignored) | `0` commits | None | Clean |
| **Private config (`.forthbrain.local.json`, `.env`)** | `0` tracked (gitignored) | `0` commits | None | Clean |
| **Private conversations / character cards** | `0` tracked (all demo/test prompts synthetic) | `0` files deleted or private cards committed | None | Clean |
| **Active developer paths outside `experiments/`** | **`0` matches** (down from 67+ prior to 011A M2) | `74` files outside `experiments/` touched the path in historical commits prior to M2 | Low (historical commits) | Fixed at HEAD; see §4 for Git history options |
| **Developer paths inside `experiments/`** | `673` files (historical archive evidence/logs) | `708` files under `experiments/` | Informational | Historical reproduction records (preserved verbatim per policy) |
| **Protected untracked recovery drafts** | `2` files (`tests/qwen27b-{exec,generate}-009i2b.fs`) | Never tracked | Policy guard | Keep untracked; do NOT publish or stage |
| **Policy-safeguard files** | `2` tracked (`.claude/settings.json`, `CLAUDE.md`) | Tracked | Informational | Documented policy files per `AGENTS.md` |
| **Git author metadata & personal email** | N/A | Personal email present in commit author metadata across `217` commits | Low / Owner PII | Present to owner (§4); requires owner decision before pushing history |
| **Large tracked artifacts (`> 500 KB`)** | `96` blobs (CSVs `.csv/.csv.gz`, logit capture `.bin/.bin.gz/.hex.gz`, max `11.88 MB`) | `96` blobs (`experiments/001a`, `002`, `003*`, `009i5*`, `010a`) | Low (repo size) | Scientific evidence; all < `12 MB` per file |
| **Deleted historical files** | N/A | `0` deleted paths | None | Clean |
| **Remotes** | `origin` configured (`codeberg.org` private/dev remote URL observed) | Unpushed local milestone commits present | Operational | Do NOT push without owner approval |

**Material Publication Blockers Found:** **Zero** secrets, weights, binaries, or private chats in tracked state or history; **zero** developer paths remaining outside `experiments/` at HEAD. Three **owner-decision items** (Git author personal email in historical commits, developer home-directory paths in historical commits & `experiments/`, and presence of `.claude/settings.json` / `CLAUDE.md`) are documented cleanly in §4.

---

## 2. Classification of Developer-Specific Absolute Paths (`/Users/...` + developer username)

The previous `009I.6.R` preliminary audit counted `649` tracked files containing the developer-specific home path. Re-scanning the entire repository and history in `011A` gives:

1. **Active runtime, build helpers, tests, CLI, server, examples, and ordinary docs (`:!/experiments/`):**
   - **Historical commits touching `/Users/<user>/` outside `experiments/`:** `74` files prior to 011A Milestone 2 (e.g., `tests/*.fs`, `tests/*.py`, `tools/cli/cli.fs`, `tools/server/api.fs`, `examples/`, `README.md`, `bench/`).
   - **Current HEAD (working tree outside `experiments/`):** **`0` files** (`tests.test_config_portability_011a.test_01_no_developer_paths_outside_experiments` enforces this automatically).
   - *Severity:* Resolved at HEAD (previously High runtime portability blocker; now **None**).
2. **Historical Experiment Archives (`experiments/`):**
   - **Count at HEAD:** `673` files under `experiments/` (original `649` baseline entries plus immutable `009I.6.R`, `009I.6.R2`, and `011A` validation logs recording exact reproduction paths on the owner host, e.g., `FORTHBRAIN_MODELS_DIR=/Users/<user>/dev/localGGUF` or Gforth path logs).
   - *Classification:* Harmless historical reproduction / host-state evidence — **do NOT modify historical archives**.
   - *Note:* Embedded within historical logs, the path reveals only the owner's local macOS account short username and directory layout (`~/dev/localGGUF`, `~/local/gforth-1.0.2`), which is acceptable if intended for transparent research archival, or should be evaluated by the owner under Option B (§4) if strict OS-username anonymity is desired.
3. **Potentially Private Personal Information:**
   - Git commit metadata (`git log --all --format='%an <%ae>'`) contains two distinct author identities, one of which includes the owner's personal Gmail address and handle, alongside `MiniMax-M4 <noreply@minimax.local>`. No API tokens, passwords, street addresses, phone numbers, or financial data exist anywhere in the tree or history.

---

## 3. Large Blobs, Ignored Hygiene & Third-Party State

- **Largest tracked blobs in reachable history (`96` total `> 500 KB`, all inside `experiments/`):**
  - `experiments/001a-validation/benchmark-buffer-correctness.csv.gz` (`11,875,319` B)
  - `experiments/002-quantized-dot-product/benchmark-buffer-validation.csv.gz` (`5,510,374` B)
  - `experiments/001a-validation/pinned-benchmark-buffer-correctness.csv.gz` (`3,105,259` B)
  - `experiments/003a-parallel-gemv/raw-results.csv` (`1,549,958` B)
  - `experiments/003-matrix-vector/raw-results.csv` (`1,191,992` B)
  - Remaining `91` blobs are `~0.9–1.09 MB` raw/compressed FP32 logit parity dumps from `009i5a*`, `009i5b`, and `010a`.
- **Protected untracked files & `.gitignore`:**
  - `.gitignore` excludes `build/`, `.forthbrain.local.json`, caches, and temporary artifacts.
  - Both protected recovery drafts (`tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs`) remain **untracked** and unmodified. Care must continue never to run `git add -A` or `git add .`.
- **Policy-safeguard files:** `.claude/settings.json` and `CLAUDE.md` are tracked project policy safeguards per `AGENTS.md`. They contain no credentials.

---

## 4. Owner Decisions Required Before Publication (History Preserved Unmodified)

Per `AGENTS.md` and `011A`, **no Git history was rewritten, no archives were altered, and nothing was pushed**. Before creating any public GitHub/Codeberg release, the owner should choose between:

- **Option A — Publish Full Research Repository As-Is (Recommended if transparent provenance & reproducible archive audit trail are desired):**
  - Push cleaned `main` (or mirror to public remote) after final tag approval (`v0.1.0-alpha.1`).
  - Trade-offs: Publicly exposes existing `217`-commit author metadata (including owner handle/email), `.claude/settings.json` / `CLAUDE.md`, `experiments/` developer username paths in archived logs, and `96` scientific evidence blobs (`~100 MB` git history).
- **Option B — Create a Curated Public Mirror / Fresh Release Snapshot Repository (Recommended if OS username, historical pre-portability commits, or owner personal email must stay private):**
  - Export clean HEAD snapshot (either omitting or keeping `experiments/`, with updated author metadata) into a dedicated separate public repository without rewriting or destroying private canonical development history in `~/dev/FORTHBrain/`.
- **Option C — Archive-Retained Curated History (Requires explicit history-rewrite/filter-repo authorization on a separate export):**
  - Use a separate export repo if stripping the pre-M2 commits' developer paths or remapping commit author emails via `git filter-repo` while preserving `experiments/`.
