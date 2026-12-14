# FORTHBrain — 011A: Public Developer Preview Release Engineering (`v0.1.0-alpha.1` Proposed)

**Model used:** Gemini (Antigravity); no Claude or Anthropic model or subagent was used.  
**Starting commit:** `d9cd09ced3673a169201a8690c039670cc334ba2`  
**Verified ancestors:** `4dc2180b047c4ff56a549663849e4a729974c257` (009I.6.R), `b986f5661a6c65921f27caec1127ef951031f41b` (009I.6)  
**R002 research worktree:** `/Users/<user>/dev/.worktrees/FORTHBrain/r002/` (preserved clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`)

## Overall Technical Release Readiness Verdict

**Verdict: A — Technical release engineering complete; ready for repository presentation and independent final verification.**

*(Note: This technical assessment does not authorize pushing, tagging, creating a GitHub/Codeberg release, or publishing. See `publication-audit.md`, `license-and-attribution-review.md`, and `release-presentation-handoff.md` for owner decisions required prior to publication.)*

---

## 1. Milestone Progression & Release Blocker Resolution

All eight release blockers and publication gates (`RB-1`–`RB-5`, `X1`–`X3`) are resolved (see [`release-blocker-disposition.md`](release-blocker-disposition.md)):

- **Milestone 1 (`0403514`):**
  - **RB-1:** Implemented declarative `native_libs` presence checking (`backends/apple-arm64/backend.meta`, `src/backends.fs`, `src/model-forward.fs`, `src/qwen35-model.fs`), portable fallback in CLI/server without compiled `.dylib`s or `libcc` caches, and clear diagnostics when `/native` is requested without native libs (`portable-startup-validation.json`, `6/6` passed + `20/20` native compatibility passed).
  - **RB-2:** Documented and verified isolated upstream `gforth-1.0.2.tar.xz` (`4,821,764` B, SHA-256 `4e7573845cdf3af71df6103040ec9e54eddf71adbb744a51e75bc0d644ddbd7e`) compilation with GCC 16 + GNU `libtool` + writable `XDG_CACHE_HOME`/`HOME` (`docs/installation.md`, `gforth-installation-validation.md`) without modifying the owner's `/Users/<user>/local/gforth-1.0.2`. Note `brew install gforth` installs `0.7.3` (insufficient) and Clang is rejected upstream.
  - **RB-5:** Created engine-only build script `bench/build-engine.sh` (16 `libforth*.dylib` files via system `clang`, zero GGML/llama.cpp dependency) and added clean GGML skip guards to `bench/build-opt-007a.sh` (`engine-only-build-validation.md`).
- **Milestone 2 (`e285832`):**
  - **RB-3:** Added `tests/fb_config.py` (`FORTHBRAIN_*`, `FORTHBRAIN_MODELS_DIR` with `build/models/` fallback, `.forthbrain.local.json`, explicit `unittest.SkipTest` on missing optional models) and `tests/test-paths.fs`. Parameterized 71 modified files and added `test-paths.fs`, `test_config_portability_011a.py`, `test_activation_demo_011a.py`. Verified `0` `/Users/<user>` hits outside `experiments/`.
  - **RB-4:** Repaired `examples/activation-research-demo.fs` against current public APIs (`forthbrain.fs`, `src/chat-session.fs`, `src/act-probe.fs`), fixing double-inclusion stale `m-ready` bindings and preserving the 008B/008D errata qualification. Verified `2/2 OK` in portable & native modes (`test-portability-report.md`).
- **Milestone 3 (`0673956`):**
  - **X3:** Verified exact Hugging Face sources, pinned commit SHAs, HTTP `HEAD` LFS digests, sizes, GGUF headers, and Apache-2.0 licenses for `SmolLM2-135M-Instruct-Q4_0.gguf` (`bartowski`, `91,893,088` B, SHA-256 `bcc3af28...`), `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`unsloth`, `1,186,443,520` B, SHA-256 `167183ae...`), and `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`unsloth`, `31,457,991,680` B, SHA-256 `af36ecb6...`) (`docs/models.md`, `model-acquisition-and-digests.md`).
  - **X2:** Reconciled `4.27` (`8 / 1.8724 s`, also `tools/server/api.fs` `gen_tps`) vs `3.74` (`7 / 1.8724 s`, also `tools/cli/cli.fs` `cli-decode-rate`) tok/s and separated `decode_fwd_us` from sampling (`benchmark-convention-errata.md`).
  - **Bounded CPU Benchmark (§15):** Sequential two-stage CPU-only comparison on `Qwen3.8-27B-UD-Q8_K_XL.gguf` across `{8, 10, 12, 16}` threads for `W3` (`55` tok) and `CARD` (`185` tok) with identical token sequences (`W3` & `CARD` 100% greedy token match across all runs of both engines). At matched `10` threads (`n=5`): FORTHBrain `--gemm r002 --elem native` `19.40`/`18.31` prefill, `4.044`/`4.004` `committed_fwd` decode (`27.72 GiB` RSS) vs pinned `llama.cpp repack=1` `8.19`/`8.62` prefill, `2.504`/`2.504` decode (`52.47 GiB` RSS). Comparing each engine's best measured thread counts (`12t` prefill / `10t` decode FORTHBrain vs `16t` prefill / `12t` decode `llama.cpp repack=1`): FORTHBrain `20.43`/`19.25` prefill, `4.044`/`4.004` decode vs `llama.cpp` `10.82`/`11.58` prefill, `2.734`/`2.733` decode (`1.66–1.89×` prefill, `1.47–1.48×` decode). Preserved `009I.6.R` disclosure that `llama.cpp` is `~3.4×` faster on 0.8B prefill (`cpu-benchmark-methodology.md`, `cpu-thread-sweep-results.json`, `public-benchmark-results.md`).
- **Milestone 4 (`df1b68f`):**
  - **X1:** Updated `README.md`, `src/model-load.fs`, `docs/sillytavern.md`, `docs/research.md`, `docs/vision.md`, `THIRD_PARTY_NOTICES.md`, created `docs/research-index.md` and `docs/demonstrations.md`.
  - **Demos A, B, C:** Executed and logged all three demonstrations on `SmolLM2-135M`; caught and fixed `FORTHBRAIN_PORTABLE_CORE=1` override bug in `cli.fs` & `forthbrain.fs` so Demo A portable ran genuine `gemv-q4-q8-scalar` (`demonstration-validation.md`).
  - **Claims, Publication Audit, License Review:** Wrote `authoritative-release-claims.md`, audited full `217`-commit reachable history & `2,980` working-tree files (`publication-audit.md`: `0` secrets, `0` weights, `0` binaries, `0` developer paths outside `experiments/`), and `license-and-attribution-review.md`.
- **Milestones 5 & 6 (final commit):**
  - **Clean-Checkout Verification (§20):** Executed all 8 workflows in isolated detached worktree `/Users/<user>/dev/.worktrees/FORTHBrain/011a-clean` using `gforth-iso` and cold `XDG_CACHE_HOME`; caught and removed stale `./cli.sh` references in `README.md`, `docs/models.md`, and `docs/demonstrations.md`; retired worktree cleanly (`clean-checkout-validation.md`).
  - **Regressions (§21):** Attempt 1 broad run (`logs/broad-regression-011a-attempt1-failed.log`) exposed 3 real issues: `TERM=dumb` inheritance in PTY tests (`15` failures), `test_release_blockers_008d` asserting `8` vs `9` `bench/build*.sh` scripts (`1` failure), and `bk-libdir-file-ok?` failing when `FORTHBRAIN_LIBDIR` was unset in `test_qwen27b_bf16_activation_009i2a1` (`1` error), plus `examples/activation-research-demo.fs`'s `fb-use-auto` colliding with `FORTHBRAIN_LIBDIR=""`. After fixing all three in `src/backends.fs`, `examples/activation-research-demo.fs`, `tests/test_release_blockers_008d.py`, and `run_regressions.py`:
    - **Focused regression (`focused-regression-results.json`):** `44` discovered, `44` executed, **`44` passed**, `0` failed, `0` errored, `0` skipped (`239.631 s`).
    - **Broad regression (`broad-regression-results.json`):** `375` discovered, `375` executed, **`375` passed**, `0` failed, `0` errored, `0` skipped (`2441.261 s`) — preserving the `364`-test baseline plus `11` new `011A` tests.
  - **Archive & Process Integrity (`archive-integrity.json`):** `2,555/2,555` baseline `experiments/` blob IDs byte-for-byte identical vs `d9cd09ced3673a169201a8690c039670cc334ba2`; R002 worktree clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`; both protected recovery drafts untracked with unchanged SHA-256; `0` live owned PIDs under `build/tmp/011a/pids/`.

## 2. Decisions Requiring Owner Approval

See [`publication-audit.md`](publication-audit.md) §4, [`license-and-attribution-review.md`](license-and-attribution-review.md) §4, and [`release-presentation-handoff.md`](release-presentation-handoff.md) §4:
1. Approve `v0.1.0-alpha.1` version/tag string.
2. Choose repository publication strategy (Option A: full `217+`-commit history as-is; Option B: clean snapshot repo omitting personal email / pre-portability commits; Option C: history-filtered mirror).
3. Confirm `LICENSE` copyright notice (`Copyright (c) 2026 FORTHBrain contributors`).
4. Authorize subsequent repository landing-page / presentation work and eventual remote publication.
