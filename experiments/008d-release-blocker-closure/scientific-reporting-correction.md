# Scientific Reporting Correction — Preventing Recurrence of Withdrawn Claims (Finding F02)

## 1. Original Defect (Identified by Experiment 008C)

Although Experiment 008B properly withdrew Experiment 008's `all_5_criteria_met: true` claim in `README.md` and `experiments/008b-review-remediation/scientific-erratum.md`, the active research runner `bench/run-activation-research.py` (lines 704–734, 753) still computed and emitted:
- `"predeclared_criteria": { ..., "all_5_criteria_met": true }` based solely on an unadjusted family 95% bootstrap CI and a point comparison against 12 random controls (with no Holm–Bonferroni procedure executed), and
- `"status": "validated_causal_effect_on_held_out"` in `intervention-config.json`.

Running the active script could therefore regenerate the exact withdrawn claim.

## 2. Implemented Correction (`bench/run-activation-research.py`)

1. Extracted a pure, independently testable function `evaluate_held_out_criteria(prim_ho, opp_ho, pred_sign, ctrl_abs_means, multiplicity_result=None)`.
2. Removed the unqualified `predeclared_criteria.all_5_criteria_met` output key completely.
3. Replaced it with `criteria_evaluation`, which explicitly separates:
   - Evaluated descriptive checks (`1_direction_matches_dev`, `2_magnitude_ge_0.15_and_opposite_reverses`, `3a_unadjusted_family_ci95_and_point_vs_controls`, `4_order_invariant_both_label_orders`, `5_valid_prob_mass_preserved`, summarized in `descriptive_unadjusted_checks_passed`).
   - Required multiplicity & control-superiority check (`3b_holm_bonferroni_multiplicity_and_control_superiority`), explicitly set to `"not_evaluated"` and listed in `unevaluated_required_criteria` whenever missing or not executed.
   - `all_required_criteria_evaluated` (`bool`), `multiplicity_correction_prospectively_preregistered` (`bool`), and `all_preregistered_criteria_met` (`bool`).
4. `all_preregistered_criteria_met` can be `True` **only** if every descriptive criterion passes, `unevaluated_required_criteria` is empty, `multiplicity_result["executed"]` is `True`, `multiplicity_result["passed"]` is `True`, AND `multiplicity_result["prospectively_preregistered"]` is `True`.
5. `intervention-config.json` emits `"status": "unverified_pending_prospective_multiplicity_correction"` (rather than `"validated_causal_effect_on_held_out"`) when descriptive checks pass without a prospectively preregistered multiplicity procedure, or `"demonstrative_numerical_intervention_only"` when any descriptive check fails.

## 3. Acceptance Verification (`tests/test_release_blockers_008d.py::test_02_f02_no_unsupported_scientific_claim_recurrence`)

Verified deterministically without rerunning the full activation discovery campaign:
- Static check confirms `"all_5_criteria_met"` does not appear in `bench/run-activation-research.py`.
- Synthetic passing descriptive data with `multiplicity_result=None` -> `all_preregistered_criteria_met is False`, `all_required_criteria_evaluated is False`, `3b` is `"not_evaluated"` and present in `unevaluated_required_criteria`.
- Synthetic passing descriptive data with retrospective passing multiplicity (`prospectively_preregistered=False`) -> `all_preregistered_criteria_met is False`.
- Synthetic passing descriptive data with failed multiplicity (`passed=False`) -> `all_preregistered_criteria_met is False`.
- Synthetic data failing any descriptive criterion (`|mean_d_logit| < 0.15` or reversed label-order sign) even with passing prospective multiplicity -> `all_preregistered_criteria_met is False`.
- Synthetic data where all criteria execute, pass, and are prospectively preregistered -> `all_preregistered_criteria_met is True`.
