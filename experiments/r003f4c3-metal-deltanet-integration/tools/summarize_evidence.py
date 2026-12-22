#!/usr/bin/env python3
"""Recalculate R003.F.4C.3 structured summaries from archived raw evidence.

Derived summaries are reconciliation aids only; every field here comes from
raw logs / per-case JSON already committed under evidence/.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = Path(__file__).resolve().parents[1] / "evidence"


def parse_kvs(line: str) -> dict:
    out = {}
    for tok in line.split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in ("name", "reason"):
            out[k] = v
        elif v.endswith(".") or v.endswith("e") or "." in v and k in ("max_abs", "max_scaled_rel"):
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def numerical() -> dict:
    rms = json.loads((EV / "rmsnorm-qualification.json").read_text())
    head = [c for c in rms["cases"] if c["pipeline"] == "rmsnorm_head_f32_exact"]
    full = [c for c in rms["cases"] if c["pipeline"] == "rmsnorm_f32_exact"]
    exc_lines = (EV / "exceptional-fidelity.log").read_text(errors="replace").splitlines()
    exc_pass = sum(1 for ln in exc_lines if ln.startswith("PASS "))
    exc_fail = sum(1 for ln in exc_lines if ln.startswith("FAIL "))
    exc_info = [ln for ln in exc_lines if ln.startswith("INFO ")]
    delta_nan = json.loads((EV / "delta-nan/summary.json").read_text())
    campaign = json.loads((EV / "delta-campaign-new-kernel.json").read_text())
    rms_logs = sorted((EV / "rmsnorm-logs").glob("*.run.log"))
    tot = campaign["totals"]
    out = {
        "source": "recalculated by tools/summarize_evidence.py from archived raw JSON/logs",
        "rmsnorm": {
            "all_pass": bool(rms["all_pass"]),
            "total_cases": len(rms["cases"]),
            "head_cases": len(head),
            "head_passed": sum(1 for c in head if c["ok"]),
            "head_gpu_neon_diffs_total": sum(c.get("diffs_gpu_neon", 0) for c in head),
            "head_other_diffs_total": sum(c.get("diffs_gpu_cpu_nan_eq", 0) for c in head),
            "full_cases": len(full),
            "full_passed": sum(1 for c in full if c["ok"]),
            "full_gpu_neon_diffs_total": sum(c.get("diffs_gpu_neon", 0) for c in full),
            "raw_run_logs_archived": len(rms_logs),
            "repeatability": rms["repeatability"],
            "counterexample_records": rms["counterexamples"],
            "per_case_json_dir": "evidence/rmsnorm-cases",
            "raw_log_dir": "evidence/rmsnorm-logs",
        },
        "exceptional_fidelity": {
            "passed": exc_pass,
            "failed": exc_fail,
            "all_pass": exc_pass == 8 and exc_fail == 0,
            "info": exc_info,
        },
        "delta_nan_fidelity": {
            "all_pass": bool(delta_nan["all_pass"]),
            "cases": len(delta_nan["cases"]),
            "passed": sum(1 for c in delta_nan["cases"] if c["ok"]),
            "out_diffs_total": sum(c["out_diffs"] for c in delta_nan["cases"]),
            "state_diffs_total": sum(c["state_diffs"] for c in delta_nan["cases"]),
            "repeat_out_diffs_total": sum(c["repeat_out_diffs"] for c in delta_nan["cases"]),
            "repeat_state_diffs_total": sum(c["repeat_state_diffs"] for c in delta_nan["cases"]),
        },
        "delta_campaign_r4c2_rerun": {
            "shader": campaign["shader"],
            "totals": tot,
            "fp32_elements": tot["out_elems"] + tot["state_elems"],
            "bytes_equivalent": (tot["out_elems"] + tot["state_elems"]) * 4,
            "historical_field_name_note": "totals.bits_compared stores bytes (11,613,264), not bits",
            "raw_rows_archived": len(campaign["rows"]),
            "all_zero_diffs": all(
                r["out_diffs"] == 0 and r["state_diffs"] == 0
                and r["repeat_out_diffs"] == 0 and r["repeat_state_diffs"] == 0
                and r["rc"] == 0 and r["depth"] == 0 and r["fdepth"] == 0
                and r["live_bufs"] == 0 and r["live_grps"] == 0
                for r in campaign["rows"]
            ),
        },
    }
    (EV / "numerical-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def graph3_model() -> dict:
    out = {"source": "recalculated by tools/summarize_evidence.py from raw numerical-graph3-*.log", "models": {}}
    for tag in ("08b", "27b"):
        path = EV / f"numerical-graph3-{tag}.log"
        txt = path.read_text(errors="replace")
        lines = txt.splitlines()
        cases = []
        states = []
        reused_inc = reused_edited = None
        full_replay_edited = None
        replay_trans = {}
        caught_overflow = None
        vocab = None
        model_path = None
        for ln in lines:
            if ln.startswith("NQ_START "):
                kv = parse_kvs(ln)
                vocab = kv.get("vocab")
                for tok in ln.split():
                    if tok.startswith("model="):
                        model_path = tok.split("=", 1)[1]
            elif ln.startswith("CASE "):
                kv = parse_kvs(ln)
                cases.append(kv)
            elif ln.startswith("STATE "):
                states.append(parse_kvs(ln))
            elif "reused=" in ln:
                m = re.search(r"reused=(\d+)", ln)
                if m:
                    reused_inc = int(m.group(1))
                m = re.search(r"full_replay=(-?\d+)", ln)
                if m:
                    full_replay_edited = int(m.group(1))
            elif ln.startswith("reused="):
                m = re.search(r"reused=(\d+)", ln)
                if m:
                    reused_edited = int(m.group(1))
            if ln.startswith("replay_g3g2="):
                replay_trans["g3_to_g2"] = int(ln.split("=", 1)[1].split()[0])
            if ln.startswith("replay_g2g3="):
                replay_trans["g2_to_g3"] = int(ln.split("=", 1)[1].split()[0])
            if "caught=" in ln:
                m = re.search(r"caught=(\d+)", ln)
                if m:
                    caught_overflow = int(m.group(1))
        # reused lines in these logs occur on the line before CASE for inc; parse explicitly
        inc_reused = None
        edit_reused = None
        for i, ln in enumerate(lines):
            if ln.startswith("CASE name=inc_g3_vs_fresh_g0"):
                if i > 0:
                    m = re.search(r"reused=(\d+)", lines[i - 1])
                    if m:
                        inc_reused = int(m.group(1))
            if ln.startswith("CASE name=edited_history_g3"):
                if i > 0:
                    m = re.search(r"reused=(\d+)", lines[i - 1])
                    if m:
                        edit_reused = int(m.group(1))
                    m = re.search(r"full_replay=(-?\d+)", lines[i - 1])
                    if m:
                        full_replay_edited = int(m.group(1))
        closed = parse_kvs(next(ln for ln in lines if ln.startswith("NQ_LIVE_BUFS_CLOSED")))
        final = parse_kvs(next(ln for ln in lines if ln.startswith("NQ_LIVE_BUFS_FINAL")))
        ok = (
            "NQ_DONE" in lines
            and all(
                c.get("diffs") == 0 and c.get("nonfin") == 0 and c.get("tok_diffs") == 0
                and c.get("ngen_eq") == 1 and c.get("max_abs") == 0 and c.get("max_scaled_rel") == 0
                for c in cases
            )
            and all(s.get("conv_diffs") == 0 and s.get("rec_diffs") == 0 for s in states)
            and len(states) == 1
            and closed.get("NQ_LIVE_BUFS_CLOSED") == 0 and closed.get("NQ_LIVE_GRPS_CLOSED") == 0
            and closed.get("NQ_DEPTH") == 0 and closed.get("NQ_FDEPTH") == 0
        )
        out["models"][tag] = {
            "raw_log": f"evidence/numerical-graph3-{tag}.log",
            "model_path": model_path,
            "vocab": vocab,
            "case_count": len(cases),
            "cases_zero_diff": sum(1 for c in cases if c.get("diffs") == 0 and c.get("tok_diffs") == 0 and c.get("ngen_eq") == 1),
            "logits_compared_per_case": vocab,
            "logits_compared_total": (vocab or 0) * len(cases),
            "cases": cases,
            "state": states,
            "reused": {"incremental_g3": inc_reused, "edited_history_g3": edit_reused,
                       "edited_full_replay": full_replay_edited,
                       "transitions_full_replay": replay_trans},
            "overflow_caught": caught_overflow,
            "open_before_close": parse_kvs(next(ln for ln in lines if ln.startswith("NQ_LIVE_BUFS_OPEN"))),
            "before_close": final,
            "after_close": closed,
            "all_pass": bool(ok),
        }
    (EV / "graph3-model-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def programmability() -> dict:
    out = {"source": "recalculated by tools/summarize_evidence.py from raw graph3-interactions logs", "state_units": {}, "models": {}}
    su = (EV / "state-units.log").read_text(errors="replace").splitlines()
    passes = [ln.split()[1] for ln in su if ln.startswith("PASS ")]
    fails = [ln.split()[1] for ln in su if ln.startswith("FAIL ")]
    summary_line = next((ln for ln in su if ln.startswith("SUMMARY ")), "")
    out["state_units"] = {
        "raw_log": "evidence/state-units.log",
        "passed": len(passes),
        "failed": len(fails),
        "checks": passes,
        "summary": summary_line,
        "all_pass": len(passes) == 20 and not fails and "live_bufs=0 live_grps=0 depth=0 fdepth=0" in summary_line,
    }
    for tag in ("08b", "27b"):
        tp = EV / "graph3-interactions" / f"taps-custom-{tag}.log"
        fl = EV / "graph3-interactions" / f"faults-{tag}.log"
        tl = tp.read_text(errors="replace").splitlines()
        obs = [parse_kvs(ln.replace("TAP_OBS ", "")) for ln in tl if "TAP_OBS " in ln]
        ints = [parse_kvs(ln.replace("TAP_INT ", "")) for ln in tl if "TAP_INT " in ln]
        custom = {}
        for ln in tl:
            s = ln.strip()
            if s.startswith("CUSTOM_DELTA") or s.startswith("CUSTOM_RMSNORM") or s.startswith("SIG_INT"):
                parts = s.split()
                custom[parts[0]] = parse_kvs(s)
            if s.startswith("GI_LIVE_BUFS_CLOSED"):
                custom["cleanup"] = parse_kvs(s)
        fault_lines = fl.read_text(errors="replace").splitlines()
        faults = {}
        for ln in fault_lines:
            s = ln.strip()
            for key in ("MID_FAULT_RESET_DIFFS", "ALLOC_FAULT_RESET_DIFFS", "CANCEL_RESET_DIFFS"):
                if key + "=" in s:
                    faults[key] = {key: int(s.split(key + "=", 1)[1].split()[0])}
                    break
            for key in ("FAULT_DL", "FAULT_UP", "FAULT_MID", "FAULT_ALLOC", "CANCEL", "UNLOAD_OPEN_GROUP"):
                if s.endswith(key) or key + " " in s:
                    faults[key] = parse_kvs(s)
                    break
        ok_taps = (
            len(obs) == 8 and all(o.get("logit_diffs") == 0 and o.get("expected") == o.get("nelem") for o in obs)
            and len(ints) == 4 and all(i.get("effect_diffs", 0) > 0 and i.get("restore_diffs") == 0 for i in ints)
            and custom.get("CUSTOM_DELTA", {}).get("logit_diffs") == 0
            and custom.get("CUSTOM_DELTA", {}).get("chains_delta") == 0
            and custom.get("CUSTOM_RMSNORM", {}).get("logit_diffs") == 0
            and custom.get("SIG_INT", {}).get("before") == -1
            and custom.get("SIG_INT", {}).get("after_set") == 0
            and custom.get("SIG_INT", {}).get("after_reset") == -1
            and custom.get("cleanup", {}).get("GI_LIVE_BUFS_CLOSED") == 0
            and custom.get("cleanup", {}).get("GI_LIVE_GRPS_CLOSED") == 0
            and custom.get("cleanup", {}).get("GI_DEPTH") == 0
            and custom.get("cleanup", {}).get("GI_FDEPTH") == 0
            and "GI_DONE" in tl
        )
        ok_faults = (
            all(faults.get(k, {}).get("caught") == -1 for k in ("FAULT_DL", "FAULT_UP", "FAULT_MID", "FAULT_ALLOC"))
            and faults.get("MID_FAULT_RESET_DIFFS", {}).get("MID_FAULT_RESET_DIFFS") == 0
            and faults.get("ALLOC_FAULT_RESET_DIFFS", {}).get("ALLOC_FAULT_RESET_DIFFS") == 0
            and faults.get("CANCEL_RESET_DIFFS", {}).get("CANCEL_RESET_DIFFS") == 0
            and faults.get("UNLOAD_OPEN_GROUP", {}).get("live_bufs") == 0
            and faults.get("UNLOAD_OPEN_GROUP", {}).get("live_grps") == 0
            and faults.get("UNLOAD_OPEN_GROUP", {}).get("depth") == 0
            and faults.get("UNLOAD_OPEN_GROUP", {}).get("fdepth") == 0
            and "GF_DONE" in fault_lines
        )
        out["models"][tag] = {
            "raw_logs": [f"evidence/graph3-interactions/taps-custom-{tag}.log", f"evidence/graph3-interactions/faults-{tag}.log"],
            "tap_observations": obs,
            "tap_interventions": ints,
            "custom_and_signature": custom,
            "faults": faults,
            "taps_custom_all_pass": bool(ok_taps),
            "faults_all_pass": bool(ok_faults),
        }
    fi = EV / "fault-injection" / "summary.json"
    out["bridge_fault_phases"] = json.loads(fi.read_text()) if fi.exists() else None
    out["all_pass"] = bool(
        out["state_units"]["all_pass"]
        and all(m["taps_custom_all_pass"] and m["faults_all_pass"] for m in out["models"].values())
        and out["bridge_fault_phases"] and out["bridge_fault_phases"].get("all_pass")
    )
    (EV / "programmability-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def cli_server() -> dict:
    sd = json.loads((EV / "cli-server" / "server-27b-graph3.json").read_text())
    log = (EV / "cli-server" / "cli-27b-graph3.log").read_text(errors="replace")
    m = re.search(r"metal:.*?projections=(\d+).*?cmd_buffers=(\d+).*?sync_waits=(\d+).*?cpu_q8_fallbacks=(\d+)", log)
    cli = {
        "command": "printf '/max-tokens 8\\n/graph 3\\nWhat is the capital of France? Answer in one short sentence.\\n/quit\\n' | make metal-chat METAL_MODEL=qwen38-27b METAL_GRAPH=3 METAL_WORKERS=10 METAL_BATCH=32 METAL_CONTEXT=4096 METAL_GEMM=r002 METAL_ELEM=native",
        "raw_log": "evidence/cli-server/cli-27b-graph3.log",
        "banner_graph": "rec-deltanet" in log,
        "stats": {
            "projections": int(m.group(1)),
            "cmd_buffers": int(m.group(2)),
            "sync_waits": int(m.group(3)),
            "cpu_q8_fallbacks": int(m.group(4)),
        } if m else None,
    }
    steps = sd["steps"]
    out = {
        "source": "recalculated by tools/summarize_evidence.py from raw cli-server logs/json",
        "cli": cli,
        "server": {
            "raw_log": "evidence/cli-server/server-27b-graph3.log",
            "raw_json": "evidence/cli-server/server-27b-graph3.json",
            "ok": sd["ok"],
            "exit_code": sd["exit_code"],
            "health_status": steps["health"]["status"],
            "health_ready": steps["health"]["ready"],
            "models_ids": steps["models"]["ids"],
            "nonstream": steps["nonstream"],
            "stream": steps["stream"],
            "turn1": steps["turn1"],
            "turn2_reuse": steps["turn2_reuse"],
            "edited_assistant": steps["edited_assistant"],
            "cancel": steps["cancel"],
            "recovery": steps["recovery"],
            "no_owned_remain": sd.get("no_owned_remain"),
            "all_stats_count": len(sd.get("all_stats", [])),
        },
        "all_pass": bool(sd["ok"] and sd["exit_code"] == 0 and sd.get("no_owned_remain") and cli["banner_graph"] and cli["stats"] and cli["stats"]["cpu_q8_fallbacks"] == 0),
    }
    (EV / "cli-server" / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> int:
    n = numerical()
    g = graph3_model()
    p = programmability()
    c = cli_server()
    print(json.dumps({
        "numerical_rmsnorm_cases": n["rmsnorm"]["total_cases"],
        "numerical_exceptional": n["exceptional_fidelity"]["passed"],
        "delta_nan_cases": n["delta_nan_fidelity"]["passed"],
        "delta_campaign_all_zero": n["delta_campaign_r4c2_rerun"]["all_zero_diffs"],
        "graph3_model": {k: {"cases": v["case_count"], "all_pass": v["all_pass"]} for k, v in g["models"].items()},
        "programmability_all_pass": p["all_pass"],
        "cli_server_all_pass": c["all_pass"],
    }, indent=2))
    return 0 if (n["rmsnorm"]["all_pass"] and n["exceptional_fidelity"]["all_pass"]
                 and n["delta_nan_fidelity"]["all_pass"] and n["delta_campaign_r4c2_rerun"]["all_zero_diffs"]
                 and all(v["all_pass"] for v in g["models"].values())
                 and p["all_pass"] and c["all_pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
