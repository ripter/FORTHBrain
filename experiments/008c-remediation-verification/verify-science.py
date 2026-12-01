#!/usr/bin/env python3
"""Independent read-only recalculation from 008/008A evidence; no 008B code imported."""
import collections
import csv
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "experiments"
mean = statistics.fmean


def holm(ps):
    """Step-down adjusted p-values, returned in original order."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out = [None] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        out[i] = min(1.0, running)
    return out


def signflip(xs):
    obs = abs(sum(xs))
    count = sum(
        abs(sum(s * x for s, x in zip(signs, xs))) >= obs - 1e-13
        for signs in itertools.product((-1, 1), repeat=len(xs))
    )
    return count / (2 ** len(xs))


def t7_tail(x):
    """Two-sided Student-t(7) tail via integration of cos(theta)^6, no 008B code."""
    a = math.atan(abs(x) / math.sqrt(7))
    b = math.pi / 2
    n = 4000
    h = (b - a) / n
    integral = sum(
        (1 if i in (0, n) else 4 if i % 2 else 2)
        * math.cos(a + h * i) ** 6 for i in range(n + 1)
    ) * h / 3
    return 2 * 16 / (5 * math.pi) * integral


def main():
    with (E / "008-activation-research/intervention-results.csv").open() as f:
        dev = list(csv.DictReader(f))
    good = [
        r for r in dev if r["role"] == "candidate"
        and not (r["op"] == "mul" and float(r["val"]) == 1)
        and float(r["mean_d_pvalid"]) >= -0.1
        and float(r["mean_d_logit_pos_first"]) * float(r["mean_d_logit_neg_first"]) > 0
    ]
    good.sort(key=lambda r: -abs(float(r["mean_d_logit"])))
    distinct = list({(r["blk"], r["elem"]): r for r in reversed(good)}.values())
    distinct.sort(key=lambda r: -abs(float(r["mean_d_logit"])))
    selected = [
        {k: r[k] for k in ("label", "blk", "elem", "op", "pol", "val", "mean_d_logit")}
        for r in distinct[:3]
    ]
    assert [(r["elem"], r["op"], r["pol"]) for r in selected] == [
        ("75", "add", "all"), ("524", "mul", "exact"), ("801", "mul", "exact")]
    with (E / "008a-independent-review/replay-prompt-scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    base = {(r["split"], r["prompt_id"]): r for r in rows if r["condition"] == "baseline"}
    buckets = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["condition"] == "baseline" or r["split"] not in ("held_out", "neutral"):
            continue
        b = base[(r["split"], r["prompt_id"])]
        score = float(r["target_logit"]) - float(r["alt_logit"])
        baseline = float(b["target_logit"]) - float(b["alt_logit"])
        buckets[(r["split"], r["condition"])][r["family"]].append(score - baseline)
    fam = {
        key: {name: mean(vals) for name, vals in by_family.items()}
        for key, by_family in buckets.items()
    }
    held = ["primary", "actual_dev_top2", "actual_dev_top3"]
    names = sorted(fam[("held_out", "primary")])
    assert len(rows) == 760 and len(names) == 8
    assert all(len(buckets[("held_out", c)][name]) == 4 for c in held for name in names)
    fs = [[fam[("held_out", c)][name] for name in names] for c in held]
    controls = [[fam[("held_out", f"ctrl{i}")][name] for name in names] for i in range(1, 13)]
    ctrl_abs_means = [abs(mean(c)) for c in controls]
    diffs_mean = [
        [abs(x[j]) - mean(abs(c[j]) for c in controls) for j in range(8)] for x in fs]
    diffs_max = [
        [abs(x[j]) - max(abs(c[j]) for c in controls) for j in range(8)] for x in fs]
    tests = {
        "zero_two_sided": [signflip(x) for x in fs],
        "paired_vs_control_mean": [signflip(x) for x in diffs_mean],
        "paired_vs_control_max": [signflip(x) for x in diffs_max],
        "empirical_control_rank": [
            (1 + sum(c >= abs(mean(x)) - 1e-15 for c in ctrl_abs_means)) / 13
            for x in fs],
        "paired_t7_two_sided": [
            t7_tail(mean(x) / (statistics.stdev(x) / math.sqrt(8))) for x in fs],
    }
    archived = json.loads((E / "008b-review-remediation/statistical-correction-results.json").read_text())
    mappings = {
        "zero_two_sided": "zero_null_exact_sign_flip_two_sided_m3",
        "paired_vs_control_mean": "paired_family_vs_ctrl_mean_two_sided_m3",
        "paired_vs_control_max": "paired_family_vs_ctrl_max_two_sided_m3",
        "empirical_control_rank": "empirical_rank_vs_12_controls_m3",
        "paired_t7_two_sided": "zero_null_paired_ttest_two_sided_m3",
    }
    results = {}
    for k, ps in tests.items():
        adj = holm(ps)
        exp = archived["holm_bonferroni_results"][mappings[k]]["hypotheses"]
        dif = max(abs(v - h["p_holm_adjusted"]) for v, h in zip(adj, exp))
        assert dif < 1e-12, (k, dif)
        results[k] = {"raw": ps, "holm": adj, "max_abs_difference_from_008b_json": dif}
    archived_held = json.loads((E / "008-activation-research/held-out-results.json").read_text())
    expected = [archived_held["frozen_primary"]["family_bootstrap"]["family_mean"]] + [
        r["family_bootstrap"]["family_mean"] for r in archived_held["dev_runner_ups"]]
    for x, y in zip(fs, expected):
        assert abs(mean(x) - y) < 1e-12
    neutral = {c: mean(fam[("neutral", c)].values())
               for c in ("primary", "opposite", "identity")}
    other = {c: mean(list(fam[("held_out", c)].values()))
             for c in ("opposite", "identity", "report_e696", "report_e662")}
    output = {
        "replay_rows": len(rows), "replay_is_not_original_observation_data": True,
        "selected_dev_candidates": selected,
        "heldout_means": dict(zip(held, map(mean, fs))),
        "heldout_negative_prompt_counts": {
            c: sum(x < 0 for values in buckets[("held_out", c)].values() for x in values)
            for c in held},
        "other_heldout_means": other,
        "neutral_means_six_families_two_orders": neutral,
        "control_absolute_mean_max": max(ctrl_abs_means),
        "tests": results,
        "hypothetical_m12_two_sided_first_step_floor": 12 * 2 / 256,
        "erratum_t_values": {
            "reported_holm": [1.07e-7, 8.29e-7, 5.78e-5],
            "independently_recalculated_holm": results["paired_t7_two_sided"]["holm"],
            "note": "First two erratum values disagree with independent calculation and 008B JSON; decisions unchanged."
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
