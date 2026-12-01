# Research-Preview Release Readiness Assessment (Experiment 008B)

## Recommendation

**Ready for a narrowly scoped experimental research preview** on Apple ARM64 macOS with `SmolLM2-135M-Instruct-Q4_0.gguf`, **provided that**:
1. Public presentation strictly follows the qualified claims in [`revised-claim-matrix.md`](revised-claim-matrix.md) and `README.md`.
2. [`scientific-erratum.md`](scientific-erratum.md), [`experiments/008a-independent-review/REPORT.md`](../008a-independent-review/REPORT.md), and [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) accompany the preview.
3. No claims are made of validated semantic control, a dedicated sentiment neuron, preregistered five-criterion compliance, general `llama.cpp` performance parity, production readiness, security audit completion, legal clearance, or cross-platform/multi-architecture support.

## Checklist Against Experiment 008A Conditions

| Condition from Experiment 008A Review | Remediation Status | Verification Evidence |
|---|---|---|
| Correct Experiment 008 runner-up misattribution (F01) | **Complete** | `scientific-erratum.md`, `statistical-correction-results.json`, linked from `README.md`; `bench/run-activation-research.py` records full spec metadata for future runs. |
| Address absent Holm–Bonferroni correction & withdraw preregistered `all_5_criteria_met` claim (F02) | **Complete** | Claim withdrawn in `README.md` and `scientific-erratum.md`; independently verified retrospective Holm–Bonferroni analysis archived in `statistical-correction-results.json`. |
| Address Q8_1 finite-input overflow and portable/native NaN divergence (F03) | **Complete** | Exact contract (`q8_1-boundary-contract.md`) enforced identically in portable and native Q8_1; 22-case test suite passes; isolated overhead `+7.24 ns` (`+1.11%`) at `K=1536`. |
| Fix legacy portable KV cache test without relaxing assertions (F04) | **Complete** | Added `forthbrain-use-portable` / `forthbrain-use-native` in `src/kv-cache-native.fs`; `test_kv_cache.py::test_01` passes bit-for-bit (`max_abs = 0.0`) across all 30 layers and logits; cache invalidation verified. |
| Qualify benchmark claims and remove unmatched-harness overgeneralizations (F05, F06, F11) | **Complete** | `README.md`, `scientific-erratum.md`, and `revised-claim-matrix.md` explicitly state hardware, model, worker counts, workload fixture, timing boundaries, and Candidate B vs C short-sequence behavior. |
| Correct 007C cached-`llama.cpp` aggregate summary contradiction (F09) | **Complete** | Fixed `tests/test_kv_cache.py` aggregate computation; documented historical 007C discrepancy in `scientific-erratum.md`. |
| Protect archives from overwrite, remove hardcoded user paths, document clean build & provenance (F10) | **Complete** | All build/test scripts write to `build/` by default; hardcoded `/Users/<user>/...` paths removed from active scripts; `bench/build-reference-llama.sh` and `bench/build-all.sh` added; isolated clean-build verified with zero archive diffs. |
| Document licensing, attribution, and unresolved legal questions | **Complete** | `THIRD_PARTY_NOTICES.md` and `README.md` attribute FORTHBrain (MIT), Gforth 1.0.2 (GPL-3.0-or-later + image warning), `llama.cpp`/GGML (MIT), HuggingFaceTB & Bartowski (Apache-2.0, pinned URL/SHA-256), and state unresolved distribution questions explicitly. |

## Explicit Non-Goals / Remaining Limitations

- **Not production-ready** and **no security or hostile-input audit** has been conducted.
- **Single model & platform:** Only `SmolLM2-135M-Instruct-Q4_0.gguf` on Apple ARM64 macOS (Gforth 1.0.2) is verified.
- **Confirmed historical limitations (F07):** Experiment 008's original prompt-level observations, discovery activation tensor, and separate pre-outcome freeze commit cannot be retroactively recovered; retrospective analyses rely on deterministic replay (`experiments/008a-independent-review/replay-prompt-scores.csv`).
- **Legal review required before packaged distribution:** Source-level MIT labeling does not settle Gforth GPL/image or weight-redistribution obligations.
