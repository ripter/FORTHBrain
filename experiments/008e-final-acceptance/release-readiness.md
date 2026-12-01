# Independent Release-Readiness Assessment (Experiment 008E)

## Recommendation

The four release blockers identified by Experiment 008C (**F10**, **F02**, **F03**, **F09**) are **satisfactorily resolved** for a narrowly scoped, explicitly labeled experimental scientific and numerical research preview on Apple ARM64 macOS with `SmolLM2-135M-Instruct-Q4_0.gguf`.

This assessment is limited to those four findings and the changed code over `18467d1..5b4ed38`. It is **not** a security review, hostile-input audit, production-readiness certification, legal or licensing clearance, semantic-control validation, or evidence of prospective preregistered five-criterion compliance.

## Status of the four findings

| Finding | Status | Independent basis |
|---|---|---|
| **F10** Archive protection | **Verified closed** | 13/13 runners default under `build/`; 8/8 build scripts and 15/15 test suites guarded; 48/48 active entry points inventoried; 280/280 historical archive files byte-identical to baseline; representative commands changed no archive. |
| **F02** Scientific reporting | **Verified closed** | `all_5_criteria_met` removed; active runner supplies no multiplicity result; 14-case truth table shows missing/retrospective/failed multiplicity and all descriptive failures keep the aggregate claim `False`; only fully prospective success would return `True`. |
| **F03** Q8_1 contract | **Verified closed** | Overflow/NaN/Inf/`d`-overflow rejected; zero and ultra-tiny blocks canonical zero with `0.0` dots; `0x02fe0004` and ordinary inputs byte-identical to GGML; portable/native agree; narrowed contract and positive-tiny byte difference explicitly documented. |
| **F09** Reporting accuracy | **Verified closed** | Prefix (3), positionwise (7), exact (`False`), and teacher-forced (`not_evaluated`) metrics separated on a mismatch-then-match case; 008C arrays give 19/23; independent Holm p-values reproduce erratum/JSON to `<1e-6` relative error; historical vs replay provenance documented. |

## Remaining limitations (not release blockers for these findings)

- Historical 007C token-ID arrays were not archived; historical positionwise agreement cannot be recovered. The `55/56` figure is fresh-replay-only.
- Teacher-forced next-token agreement was not evaluated and is explicitly marked `"not_evaluated"`.
- Experiment 008 statistics remain retrospective and not prospectively preregistered.
- Historical scripts inside immutable `experiments/` directories write to their own archive directories and must be run only in a disposable export.
- 008D prose has two non-functional count slips: "49" vs the actual 48 active entry points, and "279" vs the actual 280 baseline archive files (279 excluding the 008C `.gitattributes`). The machine-readable inventory/environment/archive-protection results use the correct counts. Correcting the prose is a documentation cleanup, not a release blocker.
- The historical `experiments/008-activation-research/intervention-config.json` still records the withdrawn historical status; it is preserved as immutable evidence and is superseded by the current README and errata.

## Explicit non-claims

This review does **not** establish:

- security or hostile-input safety;
- production readiness, packaging readiness, or multi-platform compatibility;
- legal or licensing clearance (including Gforth GPL/image, transitive notices, or model redistribution);
- validated semantic control, a dedicated sentiment neuron, or preserved general capability;
- prospective preregistered five-criterion compliance;
- general `llama.cpp` performance parity.

## Verification integrity

Focused suite: **4/4 passed**. Affected regression suite: **12/12 passed** with no relaxed tolerances. Independent probes for all four findings: **PASS**. No historical benchmark campaign was rerun, no archive-update mode was enabled for a writer, and no push or publication was performed.
