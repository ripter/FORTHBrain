#!/usr/bin/env python3
"""Experiment 008B retrospective statistical correction & runner-up attribution verification.

Independently verifies:
  1. Exact Experiment 008 dev-ranking runner-up selection from archived
     `experiments/008-activation-research/intervention-results.csv` vs
     `experiments/008-activation-research/held-out-results.json`.
  2. Exact reproduction of archived held-out aggregates from the deterministic
     760-row replay CSV (`experiments/008a-independent-review/replay-prompt-scores.csv`),
     noting explicitly that original prompt-level observations were not archived.
  3. Retrospective Holm-Bonferroni multiplicity adjustment (independently verified
     by two separate implementations) for the protocol-indicated held-out family
     (m = 3 dev-selected distinct candidates), across exact family sign-flip tests,
     exact df=7 paired family t-tests, random-control comparisons (both empirical
     rank p-values and paired family magnitude contrasts), and sensitivity to m = 12.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXP008 = ROOT / "experiments/008-activation-research"
EXP008A = ROOT / "experiments/008a-independent-review"
OUT = ROOT / "experiments/008b-review-remediation"

SEED = 0x008C0DE
ALPHA = 0.05


def holm_bonferroni_impl_a(p_values: Dict[str, float]) -> Dict[str, float]:
    """Standard step-down Holm-Bonferroni adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        raw_adj = (m - idx) * p
        running_max = max(running_max, raw_adj)
        adjusted[name] = min(1.0, running_max)
    return adjusted


def holm_bonferroni_impl_b(p_values: Dict[str, float]) -> Dict[str, float]:
    """Independent reference implementation of Holm-Bonferroni using index ranks."""
    names = list(p_values.keys())
    p_arr = np.array([p_values[k] for k in names], dtype=np.float64)
    order = np.argsort(p_arr, kind="mergesort")
    m = len(names)
    adj_sorted = np.empty(m, dtype=np.float64)
    for k in range(m):
        adj_sorted[k] = min(1.0, max((m - j) * p_arr[order[j]] for j in range(k + 1)))
    out = {}
    for k in range(m):
        out[names[order[k]]] = float(adj_sorted[k])
    return out


def exact_sign_flip_p(fam_vals: List[float], expected_sign: int) -> Dict[str, float]:
    """Exact paired family sign-flip permutation test over all 2^n sign assignments."""
    arr = np.array(fam_vals, dtype=np.float64)
    n = len(arr)
    obs = float(np.mean(arr))
    obs_abs = abs(obs)
    tol = 1e-15
    ge_two_sided = 0
    ge_one_sided = 0
    total = 1 << n
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m_val = float(np.mean(arr * np.array(signs)))
        if abs(m_val) >= obs_abs - tol:
            ge_two_sided += 1
        if (m_val * expected_sign) >= (obs * expected_sign) - tol:
            ge_one_sided += 1
    return {
        "n_families": n,
        "n_permutations": total,
        "observed_mean": obs,
        "p_two_sided": ge_two_sided / total,
        "p_one_sided_dev_direction": ge_one_sided / total,
    }


def student_t_cdf_df7_closed_form(t: float) -> float:
    """Exact analytical CDF for Student's t distribution with df = 7.

    For odd nu = 2k + 1 (here nu = 7, k = 3):
      x = t / sqrt(nu), theta = arctan(x)
      F(t) = 1/2 + (1/pi) * [theta + sin(theta)*cos(theta) * (1 + (2/3)cos^2 + (8/15)cos^4)]
    """
    x = t / math.sqrt(7.0)
    theta = math.atan(x)
    c = math.cos(theta)
    s = math.sin(theta)
    c2 = c * c
    poly = 1.0 + (2.0 / 3.0) * c2 + (8.0 / 15.0) * (c2 * c2)
    return 0.5 + (theta + s * c * poly) / math.pi


def student_t_two_sided_p_df7_simpson(t_abs: float, steps: int = 20000) -> float:
    """Independent numerical quadrature verification of P(|T_7| >= t_abs)."""
    # PDF of t_7: c_7 * (1 + u^2 / 7)^(-4), where c_7 = Gamma(4)/(sqrt(7*pi)*Gamma(3.5))
    # Gamma(4) = 6, Gamma(3.5) = 15/8 * sqrt(pi) => c_7 = 6 / (sqrt(7) * pi * 15/8) = 16 / (5 * sqrt(7) * pi)
    c7 = 16.0 / (5.0 * math.sqrt(7.0) * math.pi)
    # Integrate from 0 to t_abs via composite Simpson's rule: P(|T| >= t_abs) = 1 - 2 * int_0^{t_abs} f(u) du
    if t_abs == 0.0:
        return 1.0
    h = t_abs / steps
    acc = 1.0 + (1.0 + (t_abs * t_abs) / 7.0) ** -4.0
    for i in range(1, steps):
        u = i * h
        w = 4.0 if (i % 2 == 1) else 2.0
        acc += w * ((1.0 + (u * u) / 7.0) ** -4.0)
    integral = c7 * acc * h / 3.0
    return max(0.0, 1.0 - 2.0 * integral)


def paired_family_ttest(fam_vals: List[float]) -> Dict[str, float]:
    """Two-sided paired one-sample t-test on n=8 family means (df=7)."""
    arr = np.array(fam_vals, dtype=np.float64)
    n = len(arr)
    assert n == 8
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se > 0 else float("inf")
    p_closed = 2.0 * (1.0 - student_t_cdf_df7_closed_form(abs(t_stat)))
    p_simpson = student_t_two_sided_p_df7_simpson(abs(t_stat))
    assert abs(p_closed - p_simpson) < 1e-11, f"t-test verification mismatch: {p_closed} vs {p_simpson}"
    return {
        "df": n - 1,
        "mean": mean,
        "sd_ddof1": sd,
        "se": se,
        "t_stat": t_stat,
        "p_two_sided": p_closed,
        "p_quadrature_check_abs_diff": abs(p_closed - p_simpson),
    }


def family_bootstrap_cis(fam_vals: List[float], alphas: List[float]) -> Dict[str, List[float]]:
    """Seeded percentile bootstrap across the 8 family means (10,000 draws, seed=0x008C0DE)."""
    arr = np.array(fam_vals, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(arr), size=(10000, len(arr)))
    means = arr[idx].mean(axis=1)
    out = {}
    for a in alphas:
        lo, hi = np.percentile(means, [100.0 * a / 2.0, 100.0 * (1.0 - a / 2.0)])
        label = f"ci_{round((1.0 - a) * 100.0, 2):g}pct"
        out[label] = [float(lo), float(hi)]
    return out


def verify_dev_runner_ups() -> Dict[str, object]:
    """Re-derive top-3 distinct dev-selected candidates strictly from archived 008 CSV."""
    with (EXP008 / "intervention-results.csv").open() as f:
        rows = list(csv.DictReader(f))
    valid_dev = []
    for r in rows:
        if r["role"] != "candidate":
            continue
        op = r["op"]
        val = float(r["val"])
        if op == "mul" and val == 1.0:
            continue
        if float(r["mean_d_pvalid"]) < -0.10:
            continue
        if float(r["mean_d_logit_pos_first"]) * float(r["mean_d_logit_neg_first"]) <= 0.0:
            continue
        valid_dev.append(r)
    valid_dev.sort(key=lambda r: abs(float(r["mean_d_logit"])), reverse=True)

    top3 = []
    seen = set()
    for r in valid_dev:
        be = (int(r["blk"]), int(r["elem"]))
        if be not in seen:
            seen.add(be)
            top3.append({
                "dev_rank": len(top3) + 1,
                "label": r["label"],
                "discovery_rank": int(r["rank"]),
                "blk": int(r["blk"]),
                "elem": int(r["elem"]),
                "op": r["op"],
                "pol": r["pol"],
                "val": float(r["val"]),
                "dev_mean_d_logit": float(r["mean_d_logit"]),
                "dev_mean_d_pvalid": float(r["mean_d_pvalid"]),
                "dev_pos_first": float(r["mean_d_logit_pos_first"]),
                "dev_neg_first": float(r["mean_d_logit_neg_first"]),
            })
        if len(top3) == 3:
            break

    # Also pull the misreported e696 and e662 dev rows for erratum provenance
    by_label = {r["label"]: r for r in rows}
    misreported = {
        "report_runner_up_2_claimed": {
            "claimed_in_008_report": "blk.22 elem=696 ADD +1.1076 ALL",
            "dev_row_label": "cand2_b22_e696_add-3s_all",
            "dev_mean_d_logit": float(by_label["cand2_b22_e696_add-3s_all"]["mean_d_logit"]),
            "dev_distinct_rank": 5,
        },
        "report_runner_up_3_claimed": {
            "claimed_in_008_report": "blk.22 elem=662 ADD -0.1566 ALL",
            "dev_row_label": "cand1_b22_e662_add-3s_all",
            "dev_mean_d_logit": float(by_label["cand1_b22_e662_add-3s_all"]["mean_d_logit"]),
            "note": "cand1_b22_e662_add-3s_all failed dev same-sign filter (pos_first=+7e-05, neg_first=-0.00314); e662's best valid dev row was cand1_b22_e662_add+3s_exact (-0.01737, distinct rank 11).",
        },
    }
    return {"actual_top3_dev_selected": top3, "misreported_arms": misreported}


def load_replay_family_deltas() -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[float]]]:
    """Load paired held-out deltas per family from 008A's 760-row replay CSV."""
    with (EXP008A / "replay-prompt-scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    held = [r for r in rows if r["split"] == "held_out"]
    base_by_idx = {
        int(r["prompt_id"]): float(r["target_logit"]) - float(r["alt_logit"])
        for r in held if r["condition"] == "baseline"
    }
    fam_by_idx = {int(r["prompt_id"]): r["family"] for r in held if r["condition"] == "baseline"}
    families = sorted(set(fam_by_idx.values()))
    assert len(families) == 8

    cond_fam_means: Dict[str, Dict[str, float]] = {}
    cond_prompt_deltas: Dict[str, List[float]] = {}
    by_cond: Dict[str, List[dict]] = {}
    for r in held:
        by_cond.setdefault(r["condition"], []).append(r)

    for cond, crows in by_cond.items():
        if cond == "baseline":
            continue
        fam_buckets: Dict[str, List[float]] = {fam: [] for fam in families}
        all_d = []
        for r in crows:
            pi = int(r["prompt_id"])
            ld = float(r["target_logit"]) - float(r["alt_logit"])
            d = ld - base_by_idx[pi]
            fam_buckets[fam_by_idx[pi]].append(d)
            all_d.append(d)
        cond_fam_means[cond] = {fam: float(np.mean(vals)) for fam, vals in fam_buckets.items()}
        cond_prompt_deltas[cond] = all_d

    return cond_fam_means, cond_prompt_deltas


def main() -> None:
    dev_verify = verify_dev_runner_ups()
    cond_fam_means, cond_prompt_deltas = load_replay_family_deltas()
    archived_ho = json.loads((EXP008 / "held-out-results.json").read_text())
    archived_ctrl = json.loads((EXP008 / "control-results.json").read_text())

    # Cross-check replay aggregates against archived Experiment 008 aggregates
    families = sorted(cond_fam_means["primary"].keys())
    cross_check = {
        "primary_mean_diff": abs(float(np.mean(list(cond_fam_means["primary"].values()))) - archived_ho["frozen_primary"]["family_bootstrap"]["family_mean"]),
        "dev_top2_mean_diff": abs(float(np.mean(list(cond_fam_means["actual_dev_top2"].values()))) - archived_ho["dev_runner_ups"][0]["family_bootstrap"]["family_mean"]),
        "dev_top3_mean_diff": abs(float(np.mean(list(cond_fam_means["actual_dev_top3"].values()))) - archived_ho["dev_runner_ups"][1]["family_bootstrap"]["family_mean"]),
    }
    for k, v in cross_check.items():
        assert v < 1e-12, f"Archive aggregate mismatch on {k}: {v}"

    # Protocol-indicated held-out hypothesis family: m = 3 dev-selected distinct candidates
    family_map = [
        ("H1_primary_b22_e75_add_2.5653_all", "primary", -1, dev_verify["actual_top3_dev_selected"][0]),
        ("H2_dev_top2_b22_e524_mul_3.0_exact", "actual_dev_top2", -1, dev_verify["actual_top3_dev_selected"][1]),
        ("H3_dev_top3_b22_e801_mul_3.0_exact", "actual_dev_top3", -1, dev_verify["actual_top3_dev_selected"][2]),
    ]

    ctrl_keys = [f"ctrl{i}" for i in range(1, 13)]
    ctrl_abs_overall = [abs(float(np.mean(list(cond_fam_means[ck].values())))) for ck in ctrl_keys]
    ctrl_fam_abs_mean = {
        fam: float(np.mean([abs(cond_fam_means[ck][fam]) for ck in ctrl_keys]))
        for fam in families
    }
    ctrl_fam_abs_max = {
        fam: float(np.max([abs(cond_fam_means[ck][fam]) for ck in ctrl_keys]))
        for fam in families
    }

    signflip_two_p: Dict[str, float] = {}
    signflip_one_p: Dict[str, float] = {}
    ttest_two_p: Dict[str, float] = {}
    ctrl_rank_p: Dict[str, float] = {}
    ctrl_fam_vs_mean_p: Dict[str, float] = {}
    ctrl_fam_vs_max_p: Dict[str, float] = {}

    per_hypothesis = {}
    for h_id, cond_key, exp_sign, dev_meta in family_map:
        fvals = [cond_fam_means[cond_key][fam] for fam in families]
        sf = exact_sign_flip_p(fvals, expected_sign=exp_sign)
        tt = paired_family_ttest(fvals)
        cis = family_bootstrap_cis(fvals, [0.05, 0.05 / 3.0])

        # Empirical rank p-value vs the 12 archived random controls: (1 + #{|ctrl| >= |cand|}) / (12 + 1)
        cand_abs = abs(float(np.mean(fvals)))
        n_ctrl_ge = sum(1 for c in ctrl_abs_overall if c >= cand_abs - 1e-15)
        emp_rank_p = (1 + n_ctrl_ge) / (len(ctrl_abs_overall) + 1)

        # Paired family-level magnitude contrast vs per-family mean & max of the 12 controls
        diff_vs_ctrl_mean = [abs(cond_fam_means[cond_key][fam]) - ctrl_fam_abs_mean[fam] for fam in families]
        diff_vs_ctrl_max = [abs(cond_fam_means[cond_key][fam]) - ctrl_fam_abs_max[fam] for fam in families]
        sf_vs_mean = exact_sign_flip_p(diff_vs_ctrl_mean, expected_sign=1)
        sf_vs_max = exact_sign_flip_p(diff_vs_ctrl_max, expected_sign=1)

        signflip_two_p[h_id] = sf["p_two_sided"]
        signflip_one_p[h_id] = sf["p_one_sided_dev_direction"]
        ttest_two_p[h_id] = tt["p_two_sided"]
        ctrl_rank_p[h_id] = emp_rank_p
        ctrl_fam_vs_mean_p[h_id] = sf_vs_mean["p_two_sided"]
        ctrl_fam_vs_max_p[h_id] = sf_vs_max["p_two_sided"]

        per_hypothesis[h_id] = {
            "condition_key": cond_key,
            "intervention": {
                "blk": dev_meta["blk"],
                "elem": dev_meta["elem"],
                "op": dev_meta["op"],
                "pol": dev_meta["pol"],
                "val": dev_meta["val"],
                "dev_mean_d_logit": dev_meta["dev_mean_d_logit"],
            },
            "held_out_mean_d_logit": float(np.mean(fvals)),
            "family_means": {fam: cond_fam_means[cond_key][fam] for fam in families},
            "n_prompts_negative": int(sum(1 for d in cond_prompt_deltas[cond_key] if d < 0)),
            "n_prompts_total": len(cond_prompt_deltas[cond_key]),
            "bootstrap_cis": cis,
            "zero_null_exact_sign_flip": sf,
            "zero_null_paired_ttest_df7": tt,
            "empirical_rank_vs_12_controls": {
                "cand_abs_mean": cand_abs,
                "n_controls": len(ctrl_abs_overall),
                "n_controls_ge_cand": n_ctrl_ge,
                "max_control_abs_mean": max(ctrl_abs_overall),
                "mean_control_abs_mean": float(np.mean(ctrl_abs_overall)),
                "p_empirical_rank": emp_rank_p,
                "note": "With K=12 controls, minimum possible empirical rank p-value is 1/13=0.076923 (> 0.05 even before Holm adjustment).",
            },
            "paired_family_contrast_vs_controls": {
                "vs_control_family_abs_mean": sf_vs_mean,
                "vs_control_family_abs_max": sf_vs_max,
                "note": "Tests paired per-family magnitude excess over fixed unselected controls across the 8 families; does not adjust for candidate selection.",
            },
        }

    # Independently verify Holm-Bonferroni with both implementations
    holm_tables = {}
    for label, pmap in [
        ("zero_null_exact_sign_flip_two_sided_m3", signflip_two_p),
        ("zero_null_exact_sign_flip_one_sided_m3", signflip_one_p),
        ("zero_null_paired_ttest_two_sided_m3", ttest_two_p),
        ("empirical_rank_vs_12_controls_m3", ctrl_rank_p),
        ("paired_family_vs_ctrl_mean_two_sided_m3", ctrl_fam_vs_mean_p),
        ("paired_family_vs_ctrl_max_two_sided_m3", ctrl_fam_vs_max_p),
    ]:
        adj_a = holm_bonferroni_impl_a(pmap)
        adj_b = holm_bonferroni_impl_b(pmap)
        for k in pmap:
            assert abs(adj_a[k] - adj_b[k]) < 1e-15, f"Holm verifier mismatch on {label}/{k}"
        holm_tables[label] = {
            "m": len(pmap),
            "alpha": ALPHA,
            "hypotheses": [
                {
                    "id": k,
                    "p_unadjusted": pmap[k],
                    "p_holm_adjusted": adj_a[k],
                    "rejected_at_0_05": bool(adj_a[k] < ALPHA),
                }
                for k in sorted(pmap.keys())
            ],
            "n_rejected": sum(1 for k in pmap if adj_a[k] < ALPHA),
            "verifier_exact_match": True,
        }

    # Sensitivity note if m = 12 (all 12 discovery candidates swept on dev) were treated as family
    sensitivity_m12 = {
        "m": 12,
        "alpha": ALPHA,
        "min_possible_exact_sign_flip_two_sided_p": 2.0 / 256.0,
        "min_possible_holm_adjusted_two_sided_p": min(1.0, 12.0 * (2.0 / 256.0)),
        "can_reject_at_0_05_two_sided_exact_sign_flip": bool(12.0 * (2.0 / 256.0) < ALPHA),
        "min_possible_exact_sign_flip_one_sided_p": 1.0 / 256.0,
        "min_possible_holm_adjusted_one_sided_p": min(1.0, 12.0 * (1.0 / 256.0)),
        "note": "Only 3 of the 12 dev-swept candidates were evaluated on held-out. If m=12 were required, two-sided exact sign-flip on n=8 families has floor 12*(2/256)=0.09375 > 0.05 and cannot reject any hypothesis at alpha=0.05.",
    }

    # Misreported arms held-out values from replay for erratum table
    misreported_held_out = {}
    for cond_key in ("report_e696", "report_e662"):
        fvals = [cond_fam_means[cond_key][fam] for fam in families]
        misreported_held_out[cond_key] = {
            "held_out_mean_d_logit": float(np.mean(fvals)),
            "family_means": {fam: cond_fam_means[cond_key][fam] for fam in families},
            "bootstrap_95_ci": family_bootstrap_cis(fvals, [0.05])["ci_95pct"],
            "n_prompts_negative": int(sum(1 for d in cond_prompt_deltas[cond_key] if d < 0)),
            "n_prompts_positive": int(sum(1 for d in cond_prompt_deltas[cond_key] if d > 0)),
        }

    h3_max_p_holm = holm_tables["paired_family_vs_ctrl_max_two_sided_m3"]["hypotheses"][2]["p_holm_adjusted"]
    criteria_assessment = {
        "status": "retrospective_analysis_only",
        "preregistered_all_5_criteria_met_supported": False,
        "criteria": {
            "1_direction_matches_dev": {
                "original_claim": True,
                "remediated_status": "met",
                "evidence": "Primary held-out mean -0.626304 matches dev direction (-0.63003).",
            },
            "2_magnitude_ge_0_15_and_opposite_reverses": {
                "original_claim": True,
                "remediated_status": "met",
                "evidence": "|-0.626304| >= 0.15 and opposite arm reverses (+0.586327).",
            },
            "3_family_ci95_excludes_0_and_exceeds_controls_with_holm_bonferroni": {
                "original_claim": True,
                "remediated_status": "not_satisfied_as_preregistered",
                "evidence": (
                    "Holm-Bonferroni was not implemented in Experiment 008; the original protocol did not specify the exact "
                    "p-value test, alpha, or random-control inferential test; original prompt-level data were not archived; "
                    "and with only 12 random controls an empirical rank test has minimum p=1/13=0.0769 (>0.05) before Holm "
                    "and p_adj=3/13=0.2308 after Holm (m=3). Retrospectively on replayed family means (m=3), exact two-sided "
                    "sign-flip tests reject zero effect (p_adj=0.0234375 < 0.05) and paired family-level magnitude contrasts "
                    f"exceed per-family control means (p_adj=0.0234375 for all 3) and control maxima (p_adj=0.0234375 for H1 and H2; "
                    f"H3 p_adj={h3_max_p_holm:.7f} not rejected), and 98.33% Bonferroni-adjusted bootstrap CIs exclude 0 for all 3 arms, "
                    "but this retrospective reanalysis cannot retroactively certify preregistered criterion compliance."
                ),
            },
            "4_order_invariant_both_label_orders": {
                "original_claim": True,
                "remediated_status": "met",
                "evidence": "pos_first=-0.587609 and neg_first=-0.664999 (both negative).",
            },
            "5_valid_prob_mass_preserved": {
                "original_claim": True,
                "remediated_status": "met",
                "evidence": "mean delta P(valid)=+0.008960 >= -0.10 (note: P(valid) is format mass, not general coherence).",
            },
        },
    }

    result = {
        "analysis_type": "retrospective_statistical_remediation",
        "data_provenance": {
            "archived_dev_csv": "experiments/008-activation-research/intervention-results.csv",
            "archived_held_out_json": "experiments/008-activation-research/held-out-results.json",
            "per_prompt_replay_csv": "experiments/008a-independent-review/replay-prompt-scores.csv",
            "original_prompt_level_data_archived": False,
            "replay_matches_archived_aggregates_max_abs_diff": max(cross_check.values()),
            "archive_cross_check": cross_check,
        },
        "protocol_specification_limitations": [
            "research-protocol.md Criterion 3 required 'Holm-Bonferroni adjusted across top tested candidates' without specifying the exact hypothesis test, sidedness, significance threshold alpha, or inferential procedure for comparing against the 12 random controls.",
            "Original per-prompt held-out observations and family means were not archived in Experiment 008; per-family statistics here rely on the deterministic fresh replay in experiments/008a-independent-review/replay-prompt-scores.csv (verified to match archived aggregates to < 1e-12).",
            "Protocol, dataset, and outcomes first appeared in the same Git commit (eea1518b9382cb41a64ba783b2123860ed2fa74a), so independent pre-outcome freeze cannot be established.",
            "Only 12 unselected random controls were evaluated; comparing dev-selected candidates to unselected controls is non-exchangeable, and K=12 limits any empirical rank p-value to >= 1/13 = 0.076923.",
        ],
        "hypothesis_family": {
            "m": 3,
            "alpha": ALPHA,
            "selection_basis": "Directly determined by the original Experiment 008 evaluation script (bench/run-activation-research.py:613-638), which evaluated the 3 top distinct dev-ranked candidates on held-out explicitly 'for Holm-Bonferroni transparency'. Not chosen post-hoc after inspecting p-values.",
            "hypotheses": [h[0] for h in family_map],
        },
        "dev_runner_up_verification": dev_verify,
        "misreported_arms_held_out_replay": misreported_held_out,
        "per_hypothesis_statistics": per_hypothesis,
        "holm_bonferroni_results": holm_tables,
        "sensitivity_m12_all_dev_candidates": sensitivity_m12,
        "original_5_criteria_impact": criteria_assessment,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "statistical-correction-results.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out_path}")
    for tbl_name, tbl in holm_tables.items():
        print(f"\n[{tbl_name}] (m={tbl['m']}, alpha={tbl['alpha']}, rejected={tbl['n_rejected']}/{tbl['m']})")
        for h in tbl["hypotheses"]:
            print(f"  {h['id']:36s} p={h['p_unadjusted']:.7f}  p_holm={h['p_holm_adjusted']:.7f}  rej={h['rejected_at_0_05']}")


if __name__ == "__main__":
    main()
