#!/usr/bin/env python3
"""Collect R003.F.4D verification counts and pass/fail summary from archived evidence."""
from __future__ import annotations

import json
import re
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def main() -> int:
    out = {"source": "recalculated by tools/summarize_evidence.py from raw evidence files"}
    kq = json.loads((EV / "kernel-qualification.json").read_text())
    strict = {k: v for k, v in kq["results"].items() if "negative-control" not in k and k != "f32-fma-normal-domain"}
    neg = {k: v["diffs"] for k, v in kq["results"].items() if "negative-control" in k}
    out["kernel_qualification"] = {
        "strict_cases": len(strict),
        "strict_zero_diffs": all(v["diffs"] == 0 for v in strict.values()),
        "strict_elements": sum(v.get("elements", 0) for v in strict.values()),
        "negative_controls": neg,
        "normal_domain_cases": kq["results"].get("f32-fma-normal-domain", {}).get("cases"),
        "normal_domain_hw_vs_exact_diffs": kq["results"].get("f32-fma-normal-domain", {}).get("hw_vs_exact_diffs"),
    }
    models = {}
    for tag in ("08b", "27b"):
        p = EV / "whole-model" / f"qualify-{tag}.log"
        txt = p.read_text(errors="replace")
        cases = [ln for ln in txt.splitlines() if ln.startswith("CASE ")]
        states = [ln for ln in txt.splitlines() if ln.startswith("STATE ")]
        acc = [ln for ln in txt.splitlines() if ln.startswith("ACCOUNTING ")]
        models[tag] = {
            "raw_log": str(p.relative_to(EXP)),
            "cases": len(cases),
            "cases_all_zero": all("diffs=0" in ln and "tok_diffs=0" in ln and "ngen_eq=1" in ln for ln in cases),
            "states": len(states),
            "states_all_zero": all("conv_diffs=0" in ln and "rec_diffs=0" in ln and "kv_diffs=0" in ln for ln in states),
            "accounting_lines": len(acc),
            "closed_clean": "NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0" in txt,
        }
    out["whole_model"] = models
    state_log = (EV / "state" / "qualify-state-units.log").read_text(errors="replace")
    m = re.search(r"SUMMARY passed=(\d+) failed=(\d+)", state_log)
    out["state_units"] = {
        "raw_log": "evidence/state/qualify-state-units.log",
        "passed": int(m.group(1)) if m else None,
        "failed": int(m.group(2)) if m else None,
        "all_pass": bool(m and int(m.group(2)) == 0),
    }
    inter = {}
    for tag in ("08b", "27b"):
        tp = (EV / "graph4-interactions" / f"taps-custom-{tag}.log").read_text(errors="replace")
        fp = (EV / "graph4-interactions" / f"faults-{tag}.log").read_text(errors="replace")
        inter[tag] = {
            "taps_custom_log": f"evidence/graph4-interactions/taps-custom-{tag}.log",
            "taps_custom_done": "GC_DONE" in tp and "GC_LIVE_BUFS_CLOSED=0" in tp,
            "taps_logit_diffs_zero": all(
                ("logit_diffs=0" in ln) for ln in tp.splitlines() if ln.startswith(("TAP_OBS", "CUSTOM_"))
            ) and all(("restore_diffs=0" in ln) for ln in tp.splitlines() if ln.startswith("TAP_INT")),
            "faults_log": f"evidence/graph4-interactions/faults-{tag}.log",
            "faults_done": "GF4_DONE" in fp and "UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0" in fp,
            "recovery_diffs_zero": all(
                "DIFFS=0" in ln for ln in fp.splitlines() if ln.endswith("DIFFS=0") or "DIFFS=" in ln
            ) and "MID_FAULT_RESET_DIFFS=0" in fp,
        }
    out["graph4_interactions"] = inter
    mem = json.loads((EV / "memory-characterization.json").read_text())
    out["memory_characterization"] = {
        "all_ok": mem["all_ok"],
        "runs": len(mem["runs"]),
        "raw_logs": [r["log_file"] for r in mem["runs"]],
    }
    if (EV / "focused-regressions.json").exists():
        fr = json.loads((EV / "focused-regressions.json").read_text())
        out["focused_regressions"] = {
            "all_pass": fr["all_pass"],
            "suites_passed": fr["passed_count"],
            "suites_total": fr["count"],
            "unittest_cases_ran": fr.get("unittest_cases_ran", 0),
            "skipped": fr.get("skipped_count", 0),
        }
    if (EV / "performance-summary.json").exists():
        ps = json.loads((EV / "performance-summary.json").read_text())
        out["performance_summary"] = {
            "all_ok": ps["all_ok"],
            "models": list(ps["models"].keys()),
            "historical_verified": ps.get("historical_context", {}).get("verified_against_archived_copy"),
        }
    if (EV / "archive-integrity.json").exists():
        ai = json.loads((EV / "archive-integrity.json").read_text())
        out["archive_integrity"] = {
            "ok": ai["ok"],
            "baseline_commit": ai["baseline_commit"],
            "files_checked": ai["historical_tracked_files_checked"],
        }
    (EV / "verification-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    ok = (
        out["kernel_qualification"]["strict_zero_diffs"]
        and all(v["cases_all_zero"] and v["states_all_zero"] and v["closed_clean"] for v in models.values())
        and out["state_units"]["all_pass"]
        and all(v["taps_custom_done"] and v["taps_logit_diffs_zero"] and v["faults_done"] and v["recovery_diffs_zero"]
                for v in inter.values())
        and mem["all_ok"]
    )
    print(json.dumps({"all_pass": ok, "summary": out}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
