# Experiment 008D — Targeted Release Blocker Closure

**Starting / Experiment 008C baseline commit:** `18467d114e69aa542a6b90c690cf829e74bc0cd7`  
**Scope:** Strictly limited to resolving the four remaining unresolved findings identified by Experiment 008C (`F10`, `F02`, `F03`, `F09`). No new features, broad refactoring, optimization campaigns, or behavioral studies were performed.  
**Archive integrity:** All **279** tracked archive files across Experiments 001–008C (including all 204 Experiment 001–008 files and 254 Experiment 001–008B files) remain bit-for-bit unchanged. The three pre-existing untracked scripts in `experiments/008a-independent-audit/` were left untouched and excluded.

---

## Summary of Blocker Closures

### 1. F10 — Comprehensive Archive Protection
- **Original reproduction:** Experiment 008C static inspection found 12 active `bench/run*.py` runners still defaulted `OUT = ROOT / "experiments/..."`, and `bench/run.py` lacked `OUT.mkdir(parents=True, exist_ok=True)`.
- **Root cause:** Experiment 008B protected `bench/build*.sh`, `tests/test_*.py`, and `bench/run-activation-research.py`, omitting the 12 historical benchmark runners.
- **Correction:** Added shared policy module `bench/output_paths.py` (`resolve_output_dir(slug, category="bench-runs")` defaulting under ignored `build/`, opt-in via `FORTHBRAIN_UPDATE_ARCHIVES=1`), migrated all 13 `bench/run*.py` scripts (adding `OUT.mkdir` in `bench/run.py`), inventoried all 49 active entry points (`archive-output-inventory.json`), and documented immutable historical scripts under `experiments/` in `README.md`.
- **Acceptance command:** `env -u FORTHBRAIN_UPDATE_ARCHIVES FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-008d" OPENBLAS_NUM_THREADS=1 python3 -m unittest -v tests.test_release_blockers_008d.TestReleaseBlockers008D.test_01_f10_comprehensive_archive_protection`
- **Actual result:** **PASS** — all 13 `bench/run*.py`, 16 `tests/test_*.py`, and 8 `bench/build*.sh` entry points default outside `experiments/`; opt-in verified; representative build/benchmark/test runs left all 279 historical archive files unchanged (`archive-protection-results.json`).
- **Remaining limitation:** Historical scripts stored inside immutable `experiments/` directories remain verbatim and must be executed only in a disposable export.

### 2. F02 — Prevent Unsupported Scientific Claims from Recurring
- **Original reproduction:** `bench/run-activation-research.py:704–734` still computed and emitted `predeclared_criteria.all_5_criteria_met = True` and `status = "validated_causal_effect_on_held_out"` without executing Holm–Bonferroni.
- **Root cause:** Experiment 008B withdrew the claim in documentation without updating the active runner's criterion-evaluation logic.
- **Correction:** Added pure, unit-testable `evaluate_held_out_criteria()` in `bench/run-activation-research.py`, removed `all_5_criteria_met`, explicitly reported `3b_holm_bonferroni_multiplicity_and_control_superiority = "not_evaluated"` in `unevaluated_required_criteria`, required `executed`, `passed`, and `prospectively_preregistered` for `all_preregistered_criteria_met`, and updated `intervention-config.json` status (`scientific-reporting-correction.md`).
- **Acceptance command:** `env -u FORTHBRAIN_UPDATE_ARCHIVES FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-008d" OPENBLAS_NUM_THREADS=1 python3 -m unittest -v tests.test_release_blockers_008d.TestReleaseBlockers008D.test_02_f02_no_unsupported_scientific_claim_recurrence`
- **Actual result:** **PASS** — missing, retrospective, or failed multiplicity and failed descriptive checks cannot produce `all_preregistered_criteria_met = True`; missing criteria explicitly reported; withdrawn key absent from source.
- **Remaining limitation:** Retrospective Experiment 008 analyses remain retrospective; prospective preregistration requires a future study.

### 3. F03 — Q8_1 Numerical Contract & Tiny-Input `1e-37` Regime
- **Original reproduction:** Experiment 008C showed `float32(1e-37)` (32 elements) returned status `0` with `d=0000, s=0000, qs=+127` in FORTHBrain vs `d=0000, s=8000, qs=-1` in pinned ARM64 GGML, falsifying universal accepted-domain GGML byte equivalence.
- **Root cause:** For `0 < amax <= 0x02fe0003` (`3.732195236e-37`), `d = amax / 127` is subnormal FP32 (`<= 2^-128 = 0x00200000`) and `inv_d = 1.0f / d` overflows FP32 to `+Inf`. Pinned GGML ARM64 (`quants.c:116–124`) truncates unclamped `vcvtnq_s32_f32(+Inf) = INT32_MAX` to `int8_t(-1)` and wraps `accv = 32 * INT32_MAX = -32` (`s = fp16(-0.0) = 0x8000`). Pre-008D FORTHBrain clamped to `±127` while evaluating transient `0 * (+Inf) = NaN` on mixed blocks. Both `fp16(d)` and `fp16(s)` underflow to `0` (`0.0` decoded values and `0.0` downstream Q4_1 dot products).
- **Correction:** Zeroed `inv_d` in `src/quantize.fs` (checking `f32-round-tmp l@ $7f800000 =`) and `src/arm64/generate-quantize.fs` (comparing normal FP32 `amax` against `s30 = 0x02fe0003` via `fcmp s16, s30; fdiv; fcsel gt`, zero extra inner-loop instructions, `621.17 ns` at `K=1536`) so `0 < amax <= 3.732195236e-37` emits canonical zero (`d=0000, s=0000, qs=0`) without `Inf`/`NaN` intermediates. Explicitly narrowed the GGML byte-equivalence claim in `q8_1-contract-addendum.md` and `README.md` to finite FP32 blocks with (`amax == 0` or `amax >= 0x02fe0004`) and finite `fp16(d)` and `fp16(s)`. Preserved all 2048/NaN/`d`-overflow rejections.
- **Acceptance command:** `env -u FORTHBRAIN_UPDATE_ARCHIVES FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-008d" OPENBLAS_NUM_THREADS=1 python3 -m unittest -v tests.test_release_blockers_008d.TestReleaseBlockers008D.test_03_f03_q8_1_contract_tiny_and_boundary_cases`
- **Actual result:** **PASS** across all 22 cases — portable and native agree identically on every case; `008A` overflow/NaN rejected; `008C` `±1e-37`/`mixed_zero`/`0x02fe0003` emit canonical zero with `0.0` downstream dots matching GGML; `0x02fe0004`, FP16 underflow edges, mixed-scale, `±2047`, and `K=1536` ordinary distributions match pinned GGML bit-for-bit; zero change to SmolLM2 model predictions (`numerical-correctness-results.json`).
- **Remaining limitation:** Raw bytes in `0 < amax <= 3.732195236e-37` intentionally differ from GGML ARM64's unclamped `INT32_MAX` truncation while decoded values and dot products are identically `0.0`.

### 4. F09 — Cached-Generation Agreement Metrics & Paired t-Test Erratum
- **Original reproduction:** Experiment 008B prose called `51/56` (sum of matching-prefix lengths) a count of matching tokens (fresh 008C replay had `55/56` positionwise matches, `23/24` on `chat_france_capital`), and misstated `H1`/`H2` Holm-adjusted `df=7` paired t-test p-values as `1.07e-7` and `8.29e-7` instead of `5.42466e-8` and `7.58493e-7`.
- **Root cause:** `tests/test_kv_cache.py` recorded only `matching_prefix_vs_llama_cached` without separate positionwise/exact/teacher-forced keys; 008B prose hand-transcribed rounded figures instead of checking programmatically against JSON.
- **Correction:** Added `compare_token_sequences()` in `tests/test_kv_cache.py` reporting separate keys (`sum_matching_prefix_lengths_vs_llama_cached: 51`, `sum_positionwise_matches_vs_llama_cached: 55`, `exact_sequence_matches_vs_llama_cached: 2`, `all_56_greedy_tokens_exact_match_llama_cached: false`, `teacher_forced_next_token_agreement: "not_evaluated"`). Issued [`reporting-erratum.md`](reporting-erratum.md) (linked from `README.md`) documenting separate historical vs fresh replay provenance and exact verified t-test values (`5.42466e-8`, `7.58493e-7`, `5.77629e-5`), enforced by an automated doc-vs-recalculation test.
- **Acceptance command:** `env -u FORTHBRAIN_UPDATE_ARCHIVES FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-008d" OPENBLAS_NUM_THREADS=1 python3 -m unittest -v tests.test_release_blockers_008d.TestReleaseBlockers008D.test_04_f09_reporting_and_statistical_consistency`
- **Actual result:** **PASS** — synthetic and 008C arrays cleanly distinguish prefix vs positionwise agreement; independent `df=7` t-test recalculation matches 008B JSON (`< 1e-12`) and `reporting-erratum.md`.
- **Remaining limitation:** Historical 007C JSON omitted full token ID arrays, so historical positionwise count cannot be recovered; `55/56` is explicitly labeled fresh replay only.

---

## Verification Results (`acceptance-test-results.json`)

- **Combined focused acceptance + affected regression suite:** **`12 / 12` passed (`0` failures, `0` errors)** without relaxing any tolerance:
  - `tests/test_release_blockers_008d.py` (F10, F02, F03, F09): **4/4 passed**
  - `tests/test_remediation_008b.py` (Q8_1 boundaries, `forthbrain-use-portable` & cache invalidation): **2/2 passed**
  - `tests/test_kv_cache.py` (`test_01` exact portable `max_abs == 0.0` across all 30 layers & 49,152 logits; `test_04` separated prefix/positionwise metrics): **2/2 passed**
  - `tests/test_opt_007a.py` (`test_02` Q4_1 dot/GEMV; `test_03` native quantizers): **2/2 passed**
  - `tests/test_transformer_block.py` (`test_01` portable primitives/quantizers): **1/1 passed**
  - `tests/test_act_probe.py` (`test_01` activation intervention & exact restoration): **1/1 passed**

## Deliverables (`experiments/008d-release-blocker-closure/`)

- `REPORT.md`, `environment.json`, `finding-disposition.json`, `archive-output-inventory.json`, `archive-protection-results.json`, `scientific-reporting-correction.md`, `q8_1-contract-addendum.md`, `numerical-correctness-results.json`, `reporting-erratum.md`, `acceptance-test-results.json`, `release-readiness.md`, `next-experiment.md`.
