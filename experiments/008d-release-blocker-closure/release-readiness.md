# Release-Readiness Assessment (Experiment 008D)

## Recommendation

All four release blockers identified by Experiment 008C (**F10**, **F02**, **F03**, **F09**) are closed and verified by deterministic acceptance tests and unaffected regression checks. FORTHBrain is **ready for a narrowly scoped, explicitly labeled experimental scientific/numerical research preview** on Apple ARM64 macOS with `SmolLM2-135M-Instruct-Q4_0.gguf`, subject to independent re-verification if desired and accompanied by:
- `README.md` and `THIRD_PARTY_NOTICES.md`
- `experiments/008a-independent-review/REPORT.md`
- `experiments/008b-review-remediation/scientific-erratum.md` and `revised-claim-matrix.md`
- `experiments/008c-remediation-verification/REPORT.md`
- `experiments/008d-release-blocker-closure/reporting-erratum.md` and `q8_1-contract-addendum.md`

## Closure Status of the Four Experiment 008C Blockers

| Blocker | Experiment 008C Prerequisite | Experiment 008D Status |
|---|---|---|
| **F10** | Redirect all active historical benchmark runners to non-archive defaults; warn about immutable archive scripts; verify zero archive hash changes | **Closed** (`bench/output_paths.py`, all 13 `bench/run*.py`, all 16 `tests/test_*.py`, all 8 `bench/build*.sh`, 279/279 historical archive files unchanged). |
| **F02** | Prevent active `bench/run-activation-research.py` from emitting unqualified `all_5_criteria_met` without required statistical procedures; correct erratum t-test values in a new linked erratum | **Closed** (`evaluate_held_out_criteria()`, `all_5_criteria_met` removed, missing criteria explicit, `reporting-erratum.md` linked from `README.md`). |
| **F03** | Resolve the `float32(1e-37)` Q8_1 discrepancy and narrow universal GGML byte-equivalence claim; preserve 2048/NaN rejections and existing regressions | **Closed** (reciprocal-overflow underflow regime emits canonical zero without `Inf`/`NaN` in portable and native; GGML byte-equivalence explicitly narrowed to `amax == 0` or `amax >= 0x02fe0004` with finite `fp16(d)`/`fp16(s)`; 22-case test suite + 007A/006/007C/008B regressions pass). |
| **F09** | Separate matching-prefix length (`51/56` historical/fresh prefix sum) from positionwise agreement (`55/56` fresh replay), exact whole-sequence agreement (`2/3`), and teacher-forced agreement (`not_evaluated`); correct `df=7` Holm t-test prose values | **Closed** (`compare_token_sequences()` in `tests/test_kv_cache.py`, `reporting-erratum.md`, automated self-consistency check in `test_04`). |

## Explicit Non-Claims (Unchanged)

This assessment is **not**:
- Legal or licensing clearance for packaged/bundled distributions (see `THIRD_PARTY_NOTICES.md` for unresolved Gforth GPL/image, transitive notice, and model-redistribution questions).
- A security review or hostile-input audit.
- Production readiness or multi-platform / multi-architecture compatibility certification.
- Validation of semantic control, a dedicated sentiment neuron, preregistered five-criterion compliance, or general `llama.cpp` performance parity.
