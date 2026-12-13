# 009I.6.R — Preliminary Publication Audit (source-level)

**Scope.** A bounded, source-level look for public-release concerns. This is **not** the
comprehensive publication and history audit; that is 011A work. No file was removed, no
history was rewritten, no license was selected, and no sensitive value is reproduced below.

**Repository state audited:** `b986f5661a6c65921f27caec1127ef951031f41b` plus the untracked
`experiments/009i6r-cpu-optimization-closure/` directory created by this assignment.
**Method:** `git ls-files` inventories, `grep` over tracked files only (never over `build/`,
which is gitignored), and directory listings. Working-tree size of tracked content:
2,807 files, 127.2 MiB (65.6 MiB packed).

## 1. Summary table

| Concern | Finding | Classification |
|---|---|---|
| Developer-specific absolute paths | **Present in 649 tracked files** (see §2) | Release blocker for tests/tools; documentation for archives |
| Private configuration | None found (no credential patterns, no `.env`, no non-loopback addresses) | Clear |
| Model weights | None tracked | Clear |
| Generated binaries | No executables tracked; three shell scripts carry the executable bit; binary evidence files exist under `experiments/` (see §4) | Review in 011A |
| Personal or private experimental data | No email addresses, no non-loopback IP addresses, no chat logs from real users found by pattern scan; REPL transcripts and prompts are synthetic | Preliminary clear; full-text review in 011A |
| Third-party code requiring attribution | No vendored `llama.cpp`/GGML sources are tracked; project-written C harnesses that call the pinned GGML/llama API are tracked; `THIRD_PARTY_NOTICES.md` exists | Documentation present; confirm in 011A |
| Licensing | `LICENSE` (MIT, "Copyright (c) 2026 FORTHBrain contributors") and `THIRD_PARTY_NOTICES.md` are tracked; README states packaged-distribution licensing questions are unresolved | Owner decision; not selected here |
| Historical artifacts needing review | Several (see §6) | 011A errata index |
| Git author metadata | Commit author/committer identities are visible in history | Owner decision (no rewrite performed) |

## 2. Developer-specific absolute paths

`/Users/<user>` appears in **649 tracked files**:

| Area | Files | Effect on a new developer |
|---|---:|---|
| `tests/` | 63 (32 of the 66 `tests/test_*.py` files) | Tests that hard-code model or Gforth paths fail or skip on another machine. Some honour `FORTHBRAIN_GFORTH`; several hard-code `/Users/<user>/dev/localGGUF/...` with no override (for example `tests/elem-state-009i6.fs`, `tests/test_009i5a_acceptance.py`). |
| `experiments/` | ~580 | Historical evidence; paths are part of the record. Should not be rewritten. |
| `backends/apple-arm64/build.sh` | 1 | Falls back to `/Users/<user>/local/gforth-1.0.2/bin/gforth` when `GFORTH` is unset and `gforth` is not on `PATH`. Harmless but developer-specific. |
| `tools/server/run-server.sh` | 1 | Same pattern for `gforth-fast`/`gforth` (after `FORTHBRAIN_GFORTH` and `PATH` lookup). |
| `tools/cli/cli.fs` | 1 | Default model paths for `qwen35-0.8b` and `qwen35-27b` fall back to the developer's `localGGUF` directory when `FORTHBRAIN_QWEN35_08B` / `FORTHBRAIN_QWEN38_27B` are unset (same in `tools/server/api.fs`). |
| `examples/embed-qwen-009g3.fs`, `chat/templates/README.md`, `docs/development-workspace.md` | 3 | Examples/documentation. |

**Recommendation for 011A:** parameterize the test suite (environment variables or a
`tests/config` module with documented defaults), make the launcher/build fallbacks
generic, and leave `experiments/` untouched. This is the single largest "fresh checkout"
obstacle after the build itself.

## 3. Private configuration and credentials

* No tracked file matches private-key, API-key, token, password or secret patterns.
* No `.env`, `.npmrc`, `.netrc` or similar file is tracked.
* The only IP address literal in tracked content is `127.0.0.1` (111 occurrences).
* Tracked dotfiles: `.gitignore`, two `experiments/*/.gitattributes`, `CLAUDE.md` and
  `.claude/settings.json`. The last two are the project policy-safeguard files described in
  `AGENTS.md`; `.claude/settings.json` contains only a permission deny list and no secret.
  Whether to publish them is an owner decision.

## 4. Model weights and generated binaries

* No `.gguf` or other weight file is tracked. `build/` (which holds weights, native
  libraries and the pinned `llama.cpp` build) is gitignored.
* No compiled executable is tracked. The executable bit is set on three shell scripts
  (`backends/apple-arm64/build.sh`, `tools/cli/ensure-gforth-libcc.sh`,
  `tools/server/run-server.sh`).
* Binary evidence is tracked under `experiments/`: logit and hidden-state dumps
  (`*.bin`, `*.f32`, `*.hex.gz`) and compressed CSV benchmark tables. The largest tracked
  file is 11.6 MB (`experiments/001a-validation/benchmark-buffer-correctness.csv.gz`); the
  largest logit dumps are about 1 MB each. These are research evidence, not executables,
  but 011A should confirm that the total archive size (127 MiB working tree) is acceptable
  for the hosting platform and decide whether any of it should move to release assets.

## 5. Third-party code and licensing

* No vendored `llama.cpp` or GGML source is tracked; the pinned source lives in
  `build/pinned-ggml-source` (gitignored) and is fetched by `bench/build-reference-llama.sh`.
* Project-written C files that call the public GGML/llama API are tracked
  (`reference/ggml-*.c`, `experiments/.../llama-bench-all.c`, `experiments/.../ggml_*.c`).
  `THIRD_PARTY_NOTICES.md` records Gforth (GPL-3.0-or-later, separately installed),
  `llama.cpp`/GGML (MIT, pinned commit `fe14cad5…`), SmolLM2-135M-Instruct and its Q4_0 GGUF
  (Apache-2.0), and the host toolchain, and lists four unresolved distribution questions
  (Gforth GPL interaction, transitive notices, weight redistribution, line-by-line
  authorship clearance).
* `LICENSE` is MIT. This review does not select or change a license; 011A should confirm with
  the owner that MIT and the copyright line are the intended terms, and that the README's
  "licensing questions for packaged distribution remain unresolved" statement is still
  accurate at release time.

## 6. Historical artifacts that deserve additional review before publication

These are immutable archives. The recommendation is to add a short "known corrections and
superseded results" index to the release documentation rather than to edit them.

1. **009I.4D hardware line.** `experiments/009i4d-batched-prefill/REPORT.md` states
   "Apple M3 Max (14 CPU cores: 10 Performance + 4 Efficiency)". The host is a 16-core
   M3 Max (12 P + 4 E) per `sysctl` and `system_profiler` (also recorded in
   `experiments/009i4a-performance-characterization/environment.json`). The 009I.4A report
   is correct; the 009I.4D line is wrong.
2. **009I.5C.R description of the 009I.5C probe** ("two stack cells leak per case"; "W and X
   guard results are discarded") is not supported by the committed probe text; see
   `gemm-validation-review.md` §F1.
3. **009I.5C complete-model timings** were measured under owner CPU load and were
   discredited by 009I.5C.R (16–20× inflation). The archive is preserved, as required; a
   reader could still mistake the headline `1.471×` for a valid result.
4. **README 27B performance sentence.** "native decode was measured at about 2.6 tokens/s
   … with prefill about 0.87 tokens/s" is inconsistent with the 009I.4D and 009I.6
   measurements (3.6–3.7 tok/s decode, about 14 tok/s batched prefill) and with the
   measurements in this archive.
5. **Activation-research claims.** `experiments/008-activation-research/` contains the
   original claim and the later errata (008B, 008D). The README already carries the
   corrected wording; keep it prominent.
6. **R002 research retractions.** `experiments/r002e-research-errata/` and the R002 worktree
   contain twelve retracted statements. The main-branch README does not quote them.
7. **Model names.** "Qwen3.5-0.8B", "Qwen3.8-27B" and "Qwen4-35B-A3B" appear as file names,
   sizes and digests only; the repository documents a public download location and digest
   for SmolLM2-135M only. 011A should add sources (or state that the Qwen weights are
   supplied separately) and confirm that the names and quantizations are described
   accurately.

## 7. Git history

* `main` is 75 commits ahead of `origin/main`; nothing has been pushed by this assignment.
* Author and committer identities (including an email address) are present in commit
  metadata. Whether to publish as-is or to rewrite author metadata is an owner decision;
  `AGENTS.md` forbids history rewrites without explicit authorization and none was performed.
* The two protected recovery drafts (`tests/qwen27b-exec-009i2b.fs`,
  `tests/qwen27b-generate-009i2b.fs`) are untracked and must stay untracked; they are not
  part of a publication.

## 8. Items for the 011A audit

1. Full-text review of `experiments/` for personal data, prompts copied from private
   conversations, and third-party text.
2. Decision on `CLAUDE.md` and `.claude/settings.json`.
3. Decision on author metadata and on the 127 MiB archive size.
4. Parameterization of developer paths in `tests/`, `tools/` and `backends/`.
5. A "superseded results and corrections" index covering §6.
6. Confirmation of the license and of `THIRD_PARTY_NOTICES.md` accuracy at release time.
