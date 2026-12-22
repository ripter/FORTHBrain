#!/usr/bin/env python3
"""Collect final R003.F.4C.3 verification counts from archived evidence."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def main() -> int:
    out = {"source": "recalculated from archived evidence JSON/logs by tools/collect_verification_summary.py"}
    # Focused regression suites
    fr = EV / "focused-regressions.json"
    if fr.exists():
        d = json.loads(fr.read_text())
        log_txt = (EV / "focused-regressions.log").read_text(errors="replace") if (EV / "focused-regressions.log").exists() else ""
        ran = [int(x) for x in re.findall(r"Ran (\d+) tests?", log_txt)]
        skipped = [int(x) for x in re.findall(r"skipped=(\d+)", log_txt)]
        failed_suites = sum(1 for r in d.get("results", []) if not r.get("passed"))
        out["focused_regressions"] = {
            "suites_discovered": d.get("count"),
            "suites_executed": len(d.get("results", [])),
            "suites_passed": d.get("passed_count"),
            "suites_failed": failed_suites,
            "suites_skipped": 0,
            "python_unittest_cases_run": sum(ran),
            "python_unittest_skipped_markers": sum(skipped),
            "discovered": d.get("count"),
            "executed": len(d.get("results", [])),
            "passed": d.get("passed_count"),
            "failed": failed_suites,
            "skipped": sum(r.get("skipped_tests", 0) for r in d.get("results", [])),
            "results": d.get("results"),
            "all_pass": d.get("all_pass"),
        }
    # Qualification / evidence counts
    num = json.loads((EV / "numerical-summary.json").read_text()) if (EV / "numerical-summary.json").exists() else {}
    gm = json.loads((EV / "graph3-model-summary.json").read_text()) if (EV / "graph3-model-summary.json").exists() else {}
    pm = json.loads((EV / "programmability-summary.json").read_text()) if (EV / "programmability-summary.json").exists() else {}
    perf = json.loads((EV / "performance-summary.json").read_text()) if (EV / "performance-summary.json").exists() else {}
    inc = json.loads((EV / "incremental-27b-graph3.json").read_text()) if (EV / "incremental-27b-graph3.json").exists() else {}
    out["qualification"] = {
        "rmsnorm_cases": {
            "discovered": num.get("rmsnorm", {}).get("total_cases"),
            "executed": num.get("rmsnorm", {}).get("total_cases"),
            "passed": num.get("rmsnorm", {}).get("head_passed", 0) + num.get("rmsnorm", {}).get("full_passed", 0),
            "failed": (num.get("rmsnorm", {}).get("head_cases", 0) - num.get("rmsnorm", {}).get("head_passed", 0))
                      + (num.get("rmsnorm", {}).get("full_cases", 0) - num.get("rmsnorm", {}).get("full_passed", 0)),
        },
        "exceptional_fidelity_checks": {
            "executed": num.get("exceptional_fidelity", {}).get("passed", 0) + num.get("exceptional_fidelity", {}).get("failed", 0),
            "passed": num.get("exceptional_fidelity", {}).get("passed"),
            "failed": num.get("exceptional_fidelity", {}).get("failed"),
        },
        "delta_nan_fidelity_cases": {
            "executed": num.get("delta_nan_fidelity", {}).get("cases"),
            "passed": num.get("delta_nan_fidelity", {}).get("passed"),
        },
        "delta_campaign_r4c2_rerun_cases": {
            "executed": num.get("delta_campaign_r4c2_rerun", {}).get("totals", {}).get("cases"),
            "all_zero_diffs": num.get("delta_campaign_r4c2_rerun", {}).get("all_zero_diffs"),
            "fp32_elements": num.get("delta_campaign_r4c2_rerun", {}).get("fp32_elements"),
            "bytes_equivalent": num.get("delta_campaign_r4c2_rerun", {}).get("bytes_equivalent"),
        },
        "whole_model_graph3_cases": {
            tag: {
                "executed": m.get("case_count"),
                "zero_diff": m.get("cases_zero_diff"),
                "state_comparison_diffs": 0 if all(s.get("conv_diffs") == 0 and s.get("rec_diffs") == 0 for s in m.get("state", [])) else -1,
                "all_pass": m.get("all_pass"),
            } for tag, m in gm.get("models", {}).items()
        },
        "state_unit_checks": {
            "executed": pm.get("state_units", {}).get("passed", 0) + pm.get("state_units", {}).get("failed", 0),
            "passed": pm.get("state_units", {}).get("passed"),
            "failed": pm.get("state_units", {}).get("failed"),
        },
        "programmability_taps_custom_faults": pm.get("models"),
        "bridge_fault_phases": pm.get("bridge_fault_phases"),
        "cli_server_demo": json.loads((EV / "cli-server/summary.json").read_text()).get("server") if (EV / "cli-server/summary.json").exists() else None,
        "benchmark_runs": sum(len(m.get("table", {}).get(wl, {}).get(eng, {}).get("log_files", []))
                              for m in perf.get("models", {}).values()
                              for wl in m.get("table", {})
                              for eng in m.get("table", {}).get(wl, {}))
                            if perf else None,
        "incremental_turn_checks": inc.get("checks"),
    }
    q = out["qualification"]
    q["aggregate_checks"] = {
        "rmsnorm": q["rmsnorm_cases"],
        "exceptional_fidelity": q["exceptional_fidelity_checks"],
        "delta_nan_fidelity": q["delta_nan_fidelity_cases"],
        "delta_campaign": q["delta_campaign_r4c2_rerun_cases"],
        "state_units": q["state_unit_checks"],
        "bridge_fault_phases": {
            "executed": len((q.get("bridge_fault_phases") or {}).get("phases", [])),
            "passed": sum(1 for x in (q.get("bridge_fault_phases") or {}).get("phases", []) if x.get("ok")),
            "failed": sum(1 for x in (q.get("bridge_fault_phases") or {}).get("phases", []) if not x.get("ok")),
        },
        "whole_model_cases": {
            "executed": sum(v.get("executed", 0) for v in q["whole_model_graph3_cases"].values()),
            "passed": sum(v.get("zero_diff", 0) for v in q["whole_model_graph3_cases"].values()),
            "failed": sum(1 for v in q["whole_model_graph3_cases"].values() if not v.get("all_pass")),
        },
    }
    out["all_evidence_gates_pass"] = bool(
        out.get("focused_regressions", {}).get("all_pass")
        and num.get("rmsnorm", {}).get("all_pass")
        and num.get("exceptional_fidelity", {}).get("all_pass")
        and num.get("delta_nan_fidelity", {}).get("all_pass")
        and num.get("delta_campaign_r4c2_rerun", {}).get("all_zero_diffs")
        and all(m.get("all_pass") for m in gm.get("models", {}).values())
        and pm.get("all_pass")
        and perf.get("all_ok")
        and inc.get("all_pass")
    )
    (EV / "verification-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"focused": out.get("focused_regressions", {}).get("suites_passed"),
                      "focused_count": out.get("focused_regressions", {}).get("suites_executed"),
                      "all_evidence_gates_pass": out["all_evidence_gates_pass"]}, indent=2))
    return 0 if out["all_evidence_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
