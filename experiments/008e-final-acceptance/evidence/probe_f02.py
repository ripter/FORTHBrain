#!/usr/bin/env python3
"""Independent F02 probe: evaluate_held_out_criteria truth table and runner integration."""
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path("/Users/<user>/dev/FORTHBrain")
runner = ROOT / "bench/run-activation-research.py"
src = runner.read_text()

spec = importlib.util.spec_from_file_location("runner_mod", str(runner))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = mod.evaluate_held_out_criteria

prim = {
    "mean_d_logit": -0.6263,
    "mean_d_logit_pos_first": -0.5876,
    "mean_d_logit_neg_first": -0.6650,
    "mean_d_pvalid": 0.00896,
    "family_bootstrap": {"ci95_low": -0.6686, "ci95_high": -0.5878},
}
opp = {"mean_d_logit": 0.5863}
ctrls = [0.015, 0.042]

def run(label, **kw):
    base = dict(prim_ho=prim, opp_ho=opp, pred_sign=-1, ctrl_abs_means=ctrls,
                multiplicity_result=None)
    base.update(kw)
    r = fn(**base)
    print(f"{label:42s} all_met={r['all_preregistered_criteria_met']!s:5s} "
          f"evaluated={r['all_required_criteria_evaluated']!s:5s} "
          f"3b={r['3b_holm_bonferroni_multiplicity_and_control_superiority']!s:13s} "
          f"descriptive={r['descriptive_unadjusted_checks_passed']!s:5s} "
          f"unevaluated={r['unevaluated_required_criteria']}")
    return r

fails = []
def expect(label, r, key, val):
    if r[key] != val:
        fails.append((label, key, r[key], val))

expect("missing multiplicity", run("missing multiplicity"), "all_preregistered_criteria_met", False)
expect("missing lists explicitly", run("missing lists explicitly"), "unevaluated_required_criteria",
       ["3b_holm_bonferroni_multiplicity_and_control_superiority"])
expect("executed=False", run("executed=False", multiplicity_result={"executed": False, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("passed=None", run("passed=None", multiplicity_result={"executed": True, "passed": None, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("empty result", run("empty result", multiplicity_result={}), "all_preregistered_criteria_met", False)
expect("retrospective pass", run("retrospective pass", multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": False}),
       "all_preregistered_criteria_met", False)
expect("failed multiplicity", run("failed multiplicity", multiplicity_result={"executed": True, "passed": False, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("all valid", run("all valid", multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", True)
expect("wrong direction", run("wrong direction", prim_ho=dict(prim, mean_d_logit=+0.5),
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("small magnitude", run("small magnitude", prim_ho=dict(prim, mean_d_logit=-0.10),
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("opposite does not reverse", run("opposite does not reverse", opp_ho={"mean_d_logit": -0.5},
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("CI includes zero", run("CI includes zero", prim_ho=dict(prim, family_bootstrap={"ci95_low": -0.1, "ci95_high": 0.1}),
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("no controls", run("no controls", ctrl_abs_means=[],
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("order fails", run("order fails", prim_ho=dict(prim, mean_d_logit_neg_first=+0.05),
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)
expect("prob mass fails", run("prob mass fails", prim_ho=dict(prim, mean_d_pvalid=-0.2),
       multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True}),
       "all_preregistered_criteria_met", False)

# Integration checks on the active runner source
checks = {
    "withdrawn_key_absent": '"all_5_criteria_met"' not in src,
    "runner_passes_multiplicity_none": re.search(
        r"criteria_eval\s*=\s*evaluate_held_out_criteria\([^)]*multiplicity_result\s*=\s*None", src, re.S) is not None,
    "status_not_unconditional": 'validated_causal_effect_on_held_out' not in src,
    "aggregate_key_present": '"all_preregistered_criteria_met"' in src,
}
for k, v in checks.items():
    print(f"integration {k}: {v}")
    if not v:
        fails.append(("integration", k, v, True))

print("FAILURES:", fails)
sys.exit(1 if fails else 0)
