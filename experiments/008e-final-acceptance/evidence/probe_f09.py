#!/usr/bin/env python3
"""Independent F09 probe: sequence metric separation + t-test recalculation vs erratum/JSON."""
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path("/Users/<user>/dev/FORTHBrain")
import sys
sys.path.insert(0, str(ROOT))
from tests.test_kv_cache import compare_token_sequences

fails = []
def check(label, got, want):
    ok = got == want
    print(f"{label:52s} got={got!r:40s} want={want!r} {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append(label)

print("=== sequence comparison metrics ===")
# mismatch followed by matches
a = [10, 20, 30, 40, 50, 60, 70, 80]
b = [10, 20, 30, 999, 50, 60, 70, 80]
r = compare_token_sequences(a, b)
check("prefix (mismatch at idx 3)", r["matching_prefix_length"], 3)
check("positionwise (7 of 8)", r["positionwise_matching_tokens"], 7)
check("post-divergence matches", r["post_divergence_positionwise_matches"], 4)
check("exact whole-sequence", r["exact_sequence_match"], False)
check("mismatch positions", r["mismatch_positions_zero_based"], [3])
check("teacher forced marker", r["teacher_forced_next_token_agreement"], "not_evaluated")

# exact and full-prefix cases
r2 = compare_token_sequences(a, list(a))
check("identical exact", r2["exact_sequence_match"], True)
check("identical prefix", r2["matching_prefix_length"], 8)
check("identical positionwise", r2["positionwise_matching_tokens"], 8)
check("identical post-divergence", r2["post_divergence_positionwise_matches"], 0)

# first token differs, all later match: prefix=0 but positionwise=7
r3 = compare_token_sequences(a, [999] + a[1:])
check("front mismatch prefix", r3["matching_prefix_length"], 0)
check("front mismatch positionwise", r3["positionwise_matching_tokens"], 7)
check("front mismatch exact", r3["exact_sequence_match"], False)

# different lengths
r4 = compare_token_sequences([1, 2, 3], [1, 2])
check("unequal length exact", r4["exact_sequence_match"], False)
check("unequal length prefix", r4["matching_prefix_length"], 2)
check("unequal length mismatch list", r4["mismatch_positions_zero_based"], [2])

print("\n=== 008C archived fresh replay arrays ===")
gen = json.loads((ROOT / "experiments/008c-remediation-verification/generation-recalculated.json").read_text())
rc = compare_token_sequences(gen["reference_uncached_ids"], gen["reference_cached_ids"])
check("008C chat prefix", rc["matching_prefix_length"], 19)
check("008C chat positionwise", rc["positionwise_matching_tokens"], 23)
check("008C chat exact", rc["exact_sequence_match"], False)
check("008C chat mismatch", rc["mismatch_positions_zero_based"], [19])

print("\n=== independent df=7 paired t-test + Holm recalculation ===")
rows = [r for r in csv.DictReader((ROOT / "experiments/008a-independent-review/replay-prompt-scores.csv").open())
        if r["split"] == "held_out"]
base = {int(r["prompt_id"]): float(r["target_logit"]) - float(r["alt_logit"])
        for r in rows if r["condition"] == "baseline"}
fams = {int(r["prompt_id"]): r["family"] for r in rows if r["condition"] == "baseline"}
fam_names = sorted(set(fams.values()))
hyp = [("H1_primary_b22_e75_add_2.5653_all", "primary"),
       ("H2_dev_top2_b22_e524_mul_3.0_exact", "actual_dev_top2"),
       ("H3_dev_top3_b22_e801_mul_3.0_exact", "actual_dev_top3")]
raw = {}
for hid, cond in hyp:
    buckets = {f: [] for f in fam_names}
    for r in rows:
        if r["condition"] == cond:
            pi = int(r["prompt_id"])
            buckets[fams[pi]].append((float(r["target_logit"]) - float(r["alt_logit"])) - base[pi])
    vals = np.array([np.mean(buckets[f]) for f in fam_names], float)
    n = len(vals)
    t = vals.mean() / (vals.std(ddof=1) / math.sqrt(n))
    # exact two-sided Student-t tail via regularized incomplete beta
    from math import lgamma
    def betacf(aq, bq, x):
        MAXIT, EPS, FPMIN = 200, 3e-16, 1e-300
        qab, qap, qam = aq+bq, aq+1.0, aq-1.0
        c = 1.0; d = 1.0 - qab*x/qap
        if abs(d) < FPMIN: d = FPMIN
        d = 1.0/d; h = d
        for m in range(1, MAXIT+1):
            m2 = 2*m
            aa = m*(bq-m)*x/((qam+m2)*(aq+m2))
            d = 1.0+aa*d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0+aa/c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0/d; h *= d*c
            aa = -(aq+m)*(qab+m)*x/((aq+m2)*(qap+m2))
            d = 1.0+aa*d
            if abs(d) < FPMIN: d = FPMIN
            c = 1.0+aa/c
            if abs(c) < FPMIN: c = FPMIN
            d = 1.0/d; de = d*c; h *= de
            if abs(de-1.0) < EPS: break
        return h
    def betai(aq, bq, x):
        if x <= 0: return 0.0
        if x >= 1: return 1.0
        bt = math.exp(lgamma(aq+bq)-lgamma(aq)-lgamma(bq)+aq*math.log(x)+bq*math.log(1-x))
        if x < (aq+1)/(aq+bq+2): return bt*betacf(aq,bq,x)/aq
        return 1.0-bt*betacf(bq,aq,1-x)/bq
    df = n - 1
    p = betai(df/2.0, 0.5, df/(df + t*t))
    raw[hid] = p
print("raw p-values:", {k: f"{v:.10e}" for k, v in raw.items()})

ordered = sorted(raw.items(), key=lambda kv: kv[1])
m = len(ordered)
holm = {}
running = 0.0
for i, (k, p) in enumerate(ordered):
    running = max(running, (m - i) * p)
    holm[k] = min(1.0, running)
print("holm p-values:", {k: f"{v:.10e}" for k, v in holm.items()})
expected = {"H1_primary_b22_e75_add_2.5653_all": 5.42466e-8,
            "H2_dev_top2_b22_e524_mul_3.0_exact": 7.58493e-7,
            "H3_dev_top3_b22_e801_mul_3.0_exact": 5.77629e-5}
for k, v in expected.items():
    rel = abs(holm[k] - v) / v
    print(f"{k}: recalc={holm[k]:.10e} doc={v:.6e} rel_err={rel:.3e} {'OK' if rel < 1e-4 else 'FAIL'}")
    if rel >= 1e-4:
        fails.append("t-test " + k)

js = json.loads((ROOT / "experiments/008b-review-remediation/statistical-correction-results.json").read_text())
tbl = {r["id"]: r["p_holm_adjusted"] for r in
       js["holm_bonferroni_results"]["zero_null_paired_ttest_two_sided_m3"]["hypotheses"]}
for k, v in expected.items():
    rel = abs(tbl[k] - v) / v
    print(f"008B JSON {k}: {tbl[k]:.10e} vs doc rel_err={rel:.3e} {'OK' if rel < 1e-4 else 'FAIL'}")
    if rel >= 1e-4:
        fails.append("json " + k)

print("\n=== documentation provenance check ===")
erratum = (ROOT / "experiments/008d-release-blocker-closure/reporting-erratum.md").read_text()
checks = {
    "erratum has historical column": "Historical 007C Archive" in erratum,
    "erratum has fresh replay column": "Fresh 008C & 008D Replay" in erratum,
    "erratum says historical positionwise not archived": "Not archived" in erratum,
    "erratum says teacher forced not evaluated": "Not evaluated" in erratum,
    "erratum has 5.42466e-8": "5.42466e-8" in erratum,
    "erratum has 7.58493e-7": "7.58493e-7" in erratum,
    "erratum has 51/56": "51/56" in erratum,
    "erratum has 55/56": "55/56" in erratum,
    "README links 008D erratum": "008d-release-blocker-closure/reporting-erratum.md" in (ROOT / "README.md").read_text(),
}
for k, v in checks.items():
    print(f"{k:52s} {v}")
    if not v:
        fails.append(k)

print("FAILURES:", fails)
sys.exit(1 if fails else 0)
