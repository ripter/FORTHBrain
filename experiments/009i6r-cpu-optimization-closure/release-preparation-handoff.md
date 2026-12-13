# 009I.6.R — Handoff for 011A (Public Developer Preview Preparation)

**From:** 009I.6.R independent CPU verification and pre-release assessment.
**To:** 011A public developer preview preparation.
**Status of this document:** technical handoff only. Nothing here authorizes publication,
a release, a tag, a push, a license change or a production-default change.

**Model used for 009I.6.R:** MiniMax-M4 (`openrouter/minimax/minimax-m4`); no Claude/Anthropic
model or subagent was used.

## 1. What 011A can rely on

| Foundation | Status | Evidence in this archive |
|---|---|---|
| Native elementwise and normalization integration (009I.6) | Verified: bit-identical to the portable references, actually invoked in production, correct under pooled execution | `numerical-contract-review.md`, `production-dispatch-verification.json` |
| Corrected GEMM validation harness | Verified: independent W/X/Y guards, stack balance, 7/7 negative injections | `gemm-validation-review.md` |
| Persistent-state compatibility (reuse, replay, continuation, selection invalidation, custom-op fallback, dynamic context) | Verified on Qwen3.5-0.8B, SmolLM2-135M and Qwen3.8-27B | `persistent-state-verification.json` |
| Complete-model performance | Reproduced on the 0.8B within 2 % of the archived values; measured on the real 27B for the first time | `independent-performance-results.json`, `qwen27b-qualification.md` |
| 27B improvement | Measured (no longer a projection) | `qwen27b-qualification.md` |
| Historical archives | Byte-identical to the previous independently verified commit; protected drafts unchanged and untracked; R002 worktree unchanged | `archive-integrity.json` |
| CPU optimization cycle | Ready to close, with the qualifications in `cpu-optimization-closure.md` | `cpu-optimization-closure.md` |

## 2. Recommended 011A scope

1. **Landing page and user-facing documentation.**
   - Rewrite `README.md` as a developer-preview landing page that leads with the
     "programmable neural computer / research platform" identity, then installation, quick
     start, demonstrations, evidence and limitations.
   - Fix the stale 27B performance sentence (README "about 2.6 tokens/s … prefill about
     0.87 tokens/s") and the stale roadmap row ("R002 hardware optimization next").
   - Document `/gemm`, `/elem`, `--gemm`, `--elem`, `FORTHBRAIN_GEMM`, `FORTHBRAIN_ELEM` and
     the recommended configuration (see `execution-defaults-recommendation.md`).
   - Keep implemented, experimentally validated, planned and open-question categories
     distinct. Metal, Qwen4, MoE, Brainware, training/adaptive learning, tool calling,
     vision, MTP/speculative decoding and concurrent Brains are **not implemented**.
2. **Installation.**
   - Document how to obtain and install Gforth 1.0.2 for Apple Silicon (the repository
     currently only names it as a requirement), Apple Clang/`objdump`, and Python with
     `numpy` **and `requests`** (add a requirements file).
   - Document an engine-only native build (the scripts in `bench/` plus
     `backends/apple-arm64/build.sh`) that does not require fetching and building the pinned
     `llama.cpp` reference; keep `bench/build-all.sh` for the full research build.
   - Document model acquisition: SmolLM2 has a pinned URL and digest; the Qwen GGUFs have
     file names, sizes and digests only.
3. **Fresh-checkout verification.**
   - Keep a clean-clone build-and-smoke test as a release gate (this review's version is
     `probes/fresh_clone_test.sh`; its result is in `developer-preview-readiness.md`).
   - Parameterize the test suite: 32 of 66 `tests/test_*.py` files and 63 files under
     `tests/` contain developer-specific absolute paths.
4. **Performance evidence.**
   - Publish only claims classified VERIFIED in `public-performance-claims.md`, with their
     qualifications and reproduction commands.
   - Present the matched `llama.cpp` comparison from `matched-cpu-benchmark.md` with both
     engines' configurations stated; do not generalize beyond the tested model and host.
5. **Demonstrations.** Prepare the three demonstrations in `demonstration-readiness.md`
   around small models (SmolLM2-135M, Qwen3.5-0.8B) so that users without 128 GB can
   reproduce them.
6. **Release notes for `v0.1.0-alpha.1` (subject to owner approval).** Implemented
   capabilities, validated results with configurations, known limitations (including the
   historical worker-mismatch and wider-module native loading limitations, single-flight
   server, one architecture per process, CPU-only, no security audit, 27B text trunk only),
   and explicit "not implemented" list.
7. **Comprehensive publication and history audit** (this review's
   `preliminary-publication-audit.md` is the starting point): developer paths, author
   metadata, `CLAUDE.md`/`.claude/settings.json`, archive size, third-party notices,
   license confirmation, and an index of superseded results and corrections.
8. **Independent release-readiness review** after 011A, then owner-authorized publication.

## 3. Decisions that need the owner

| Decision | Options | 009I.6.R input |
|---|---|---|
| Elementwise default for supported Qwen configurations | keep `incumbent` default / make `native` the default with opt-out | Evidence supports `native`; a default change should be followed by a full broad regression under the new default. No change was made. |
| License | confirm MIT and the copyright line, or change | `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md` already exist; this review selected nothing. |
| Public `llama.cpp` comparison figures | updated (this archive) / historical (009I.4D) / both | Updated numbers are measured with the pinned `llama.cpp` build on the same host; see `matched-cpu-benchmark.md`. |
| Re-measurement before publication | n ≥ 5 repetitions, both `llama.cpp` weight-repack modes, 27B at the owner's 16384 context | Recommended if the numbers are to be headline claims; exact commands are in `matched-cpu-benchmark.md`. |
| Author metadata, policy files, archive size | publish as-is / adjust | Owner decision; no history rewrite was performed. |
| Model weight distribution | document sources / supply separately | Qwen sources are not documented in the repository. |
| Version and tag | `v0.1.0-alpha.1` proposed | Owner approval required; nothing was tagged or pushed. |

## 4. Out of scope for 011A

R003 Apple Metal research; Qwen4 or MoE architectures; additional model expansion; Brainware;
tool calling; Q8_0 kernel work; production-default changes without owner approval; license
selection; history rewriting; publication or announcement without explicit authorization.

## 5. Reproduction commands for the evidence in this archive

```sh
# environment (repository root)
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/tmp/009i6r/gforth-cache" \
       OPENBLAS_NUM_THREADS=1 TERM=xterm-256color

# correctness (sequential)
sh probes/run_correctness.sh
python3 probes/009i6r_adv_check.py build/tmp/009i6r/data/adv

# performance and regression (sequential; records owned PIDs)
python3 probes/run_bench_sequence.py small-bench server-bench qwen27b qwen27b-reps5 \
        llama-repack0 llama-repack1 focused

# fresh checkout
sh probes/fresh_clone_test.sh
```

(These scripts are archived under `probes/` in this directory; they were executed from
`build/tmp/009i6r/scripts/` during the review. The archived copies are identical except that
the repository-root detection in `make_json.py` and `run_bench_sequence.py` was made
location-independent afterwards, and `run_phase2.sh` contains the process id of the first
sequence driver it waited for.)

## 6. Risks to the release schedule

1. Installation documentation for Gforth 1.0.2 and for model acquisition (no source in the
   repository today).
2. Test-suite parameterization (a multi-hour mechanical task touching about 60 files).
3. README rewrite and claims review (must not import superseded numbers).
4. If the owner wants `--elem native` as the default, a full broad regression under the new
   default (about 41 minutes of machine time) plus a documentation pass.
