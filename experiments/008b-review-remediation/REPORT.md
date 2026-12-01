# Experiment 008B — Independent Review Remediation

**Starting / review baseline commit:** `9aaac83fe10c77da3a2855675a7783766f63d5db` (Experiment 008A independent review of Experiment 008 commit `eea1518b9382cb41a64ba783b2123860ed2fa74a`)  
**Archive integrity:** All 204 tracked files across Experiments 001–008 (and all 189 hashes recorded by Experiment 008) remain bit-for-bit unchanged (`manifest_sha256 = db56c8e9fcfecd6f13d5e8167ae7367721612a8bd5985cc1f93505b14fa7b63a`). All files in `experiments/008a-independent-review/` are unchanged. The three pre-existing untracked files in `experiments/008a-independent-audit/` were left untouched and excluded from commits.

---

## 1. Executive Summary

Experiment 008B addresses all 11 findings (`F01`–`F11`) documented in GPT-6.1 Terra's independent review (`experiments/008a-independent-review/`) without modifying historical experimental evidence or relaxing any numerical tolerance:

- **Scientific erratum & runner-up correction (F01, F08, F09, F11):** Issued [`scientific-erratum.md`](scientific-erratum.md) (linked prominently from `README.md`) establishing from archived `intervention-results.csv`, `held-out-results.json`, and the 760-row replay that the archived held-out runner-ups `-0.309205` and `-0.082157` belong to **`blk.22/e524 MUL 3.0 EXACT`** and **`blk.22/e801 MUL 3.0 EXACT`**, not the misreported `e696` (`+0.052466`) and `e662` (`-0.005154`) additive arms. Updated `bench/run-activation-research.py` to record full candidate spec metadata for future runs.
- **Retrospective Holm–Bonferroni statistical correction (F02, F07):** Implemented and cross-verified [`statistical-correction.py`](statistical-correction.py) -> [`statistical-correction-results.json`](statistical-correction-results.json). Because Holm–Bonferroni was omitted in Experiment 008, the original protocol underspecified the exact test and control comparison, original prompt-level data were not archived, and protocol/data/outcomes appeared in a single commit, **the preregistered `all_5_criteria_met` claim is withdrawn**. On the protocol-indicated `m = 3` held-out family (`alpha = 0.05`) using the verified replay data, retrospective two-sided exact family sign-flip tests reject zero effect (`p_holm = 0.0234375`, 3/3 rejected), paired family `t`-tests (`df = 7`) reject zero effect (`p_holm <= 5.78e-5`, 3/3 rejected), and paired per-family magnitude contrasts exceed per-family control means (`p_holm = 0.0234375`, 3/3 rejected) and control maxima (`H1`, `H2` rejected at `0.0234375`; `H3` not rejected at `0.140625`). However, an empirical rank test against only `K = 12` random controls has floor `1/13 = 0.076923` (`p_holm = 0.230769`, 0/3 rejected), and an `m = 12` exact two-sided sign-flip family has floor `0.09375 > 0.05`.
- **Q8_1 numerical overflow & NaN remediation (F03):** Defined [`q8_1-boundary-contract.md`](q8_1-boundary-contract.md) and implemented identical fail-fast representability validation in portable Forth (`src/quantize.fs`) and Forth-authored ARM64 NEON (`src/arm64/generate-quantize.fs`, `src/arm64/bind-quantize.fs`). Exact GGML stored-`s` arithmetic is preserved bit-for-bit on all representable inputs; non-finite FP32 inputs (`status = 1`), `fp16(d)` overflow (`status = 2`), and `fp16(s)` overflow (`status = 3`, including the reviewer's `2048.0` case and `±2047.5`) are rejected cleanly with identical status codes and Forth exceptions. Measured overhead on `K = 1536` is **`+7.24 ns` (`+1.11%`, `650.17 ns -> 657.41 ns`)**.
- **Fully portable execution selector & cache regression fix (F04, F09):** Added `forthbrain-use-portable`, `forthbrain-use-native`, and `forthbrain-ops-info` in `src/kv-cache-native.fs`, preserving narrower selectors (`model-use-*`, `attn-use-*`) and automatic KV cache invalidation. Updated `tests/test_kv_cache.py::test_01` to use `forthbrain-use-portable` without weakening its exact `max_abs == 0.0` assertion (now passing across all 30 layers and 49,152 logits), and fixed `tests/test_kv_cache.py::test_04` to compute `all_56_greedy_tokens_exact_match_llama_cached` dynamically (`false` on the 19/24 cached-llama mismatch, while `56/56` vs uncached FORTHBrain and uncached `llama.cpp`).
- **Benchmark qualification, clean-build reproducibility, and licensing provenance (F05, F06, F10):** Rewrote `README.md` with precise model, hardware, worker-count, workload, and timing-boundary qualifications; added `THIRD_PARTY_NOTICES.md` with full attribution (HuggingFaceTB, Bartowski pinned URL/SHA-256, Gforth GPL + image warning, `llama.cpp`/GGML MIT) and explicit unresolved legal questions; protected immutable `experiments/` archives from accidental overwrite across all `bench/build*.sh`, `bench/run-activation-research.py`, and all 13 `tests/test_*.py` suites; removed hardcoded `/Users/<user>/...` paths from active scripts; added `bench/build-reference-llama.sh` and `bench/build-all.sh`; and verified an isolated clean project-source build with zero archive diffs.

---

## 2. Finding Disposition Summary (`finding-disposition.json`)

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| **F01** | High | Experiment 008 runner-up interventions misidentified | **Corrected through documentation** (+ code metadata safeguard) |
| **F02** | High | Predeclared Holm–Bonferroni adjustment absent | **Corrected through documentation** (+ retrospective verified analysis; preregistered claim withdrawn) |
| **F03** | High | Q8_1 unbounded-input representability overflow & NaN divergence | **Fixed** |
| **F04** | Medium | Legacy portable KV correctness test fails under default native attention | **Fixed** |
| **F05** | High | 007D Forth-vs-C attention timing unmatched inputs/boundaries | **Corrected through documentation** |
| **F06** | Medium | Generation benchmark labels, counts, and worker comparisons misleading | **Corrected through documentation** |
| **F07** | High | Original 008 observation-level data and freeze proof missing | **Confirmed limitation** |
| **F08** | Medium | Specificity and baseline interpretations exceed prompt-set evidence | **Corrected through documentation** |
| **F09** | Medium | Archived 007C regression summary contradicts cached-llama mismatch | **Fixed** |
| **F10** | Medium | Build/test scripts overwrite archives; dependencies incomplete | **Fixed** |
| **F11** | Low | 007D bit-exact short-sequence wording ambiguous (Cand B vs C) | **Corrected through documentation** |

---

## 3. Regression & Clean-Build Verification Summary

- **Combined regression run (`numerical-regression-results.json`):** **`25 / 25` tests passed (`0` failures, `0` errors)** in `95.393 s` with isolated Gforth libcc cache (`build/gforth-cache-008b`) and `OPENBLAS_NUM_THREADS=1`:
  - All 17 baseline correctness tests selected by Experiment 008A: **17/17 passed** (previously failing `test_kv_cache.py::test_01` now passes with exact `0.0` error on all 30 K/V layers and logits).
  - All 3 Experiment 008A model/generation/tokenizer regression tests: **3/3 passed**.
  - Additional KV lifecycle, cached generation, and 007A complete-model tests: **3/3 passed**.
  - New Experiment 008B remediation tests (`tests/test_remediation_008b.py`): **2/2 passed** (22-case Q8_1 boundary contract + 13-op `forthbrain-use-portable` & cache-invalidation verification).
  - Interactive demos (`examples/activation-research-demo.fs` with `|restored - baseline| = 0.0`, `examples/generate-cli.fs`): **2/2 passed**.
- **Isolated clean-build verification (`reproducibility-results.json`):** Exported remediated source into `/private/var/folders/7q/gswjs6k54fx6y9pk9kj4vksm0000gn/T/opencode/forthbrain-008b-clean-build`, symlinked verified read-only model (`bcc3af28...`), ran `LLAMA_SOURCE=... sh bench/build-all.sh`, passed **8/8** isolated tests and **2/2** demos with a fresh `XDG_CACHE_HOME`, verified all 6 unmodified Forth dylibs matched Experiment 008A hashes bit-for-bit, and confirmed **0 diffs** in `experiments/`.

---

## 4. Deliverables Index

- [`finding-disposition.json`](finding-disposition.json) — Exhaustive disposition of findings F01–F11
- [`scientific-erratum.md`](scientific-erratum.md) — Explicit erratum for Experiments 007C, 007D, and 008
- [`statistical-correction.py`](statistical-correction.py) & [`statistical-correction-results.json`](statistical-correction-results.json) — Independently verified retrospective Holm–Bonferroni analysis
- [`q8_1-boundary-contract.md`](q8_1-boundary-contract.md) — Exact Q8_1 representability contract and overhead measurement
- [`numerical-regression-results.json`](numerical-regression-results.json) — Full 25-test regression evidence
- [`reproducibility-results.json`](reproducibility-results.json) — Isolated clean-build verification evidence
- [`revised-claim-matrix.md`](revised-claim-matrix.md) — Defensible research-preview claim matrix
- [`release-readiness.md`](release-readiness.md) — Preview readiness assessment and explicit non-goals
- [`next-experiment.md`](next-experiment.md) — Prospective specificity and matched-harness follow-up plan
- [`environment.json`](environment.json) — Host, toolchain, model, and archive checksum metadata
