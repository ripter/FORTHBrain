#!/usr/bin/env python3
"""R003.G.2A Milestone 4 — whole-model numerical qualification orchestrator.

Runs the archived R003.F.4D qualification drivers read-only against the new
production integration (which now loads the R003.G.2A graph=4 module) with
the optimized vsum selector, plus the new direct selector-vs-selector driver,
on both Qwen3.5-0.8B and Qwen3.8-27B. Raw logs and structured results are
stored under evidence/whole-model/ and evidence/whole-model-qualification.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "whole-model"
TMP = ROOT / "build/tmp/r003g2a"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODELS = {
    "08b": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
    "27b": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
}
WORKERS = {"08b": 8, "27b": 10}
IS27B = {"08b": "0", "27b": "1"}

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)


def parse_kv_line(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in ("name", "reason", "graph", "graph_mode", "model"):
            out[k] = v
            continue
        if k in ("max_abs", "max_scaled_rel"):
            out[k] = float(v)
            continue
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def parse_graph4_model_log(text: str) -> dict:
    cases = []
    states = []
    accounting = []
    for ln in text.splitlines():
        if ln.startswith("CASE "):
            cases.append(parse_kv_line(ln[len("CASE "):]))
        elif ln.startswith("STATE "):
            states.append(parse_kv_line(ln[len("STATE "):]))
        elif ln.startswith("ACCOUNTING "):
            accounting.append(parse_kv_line(ln[len("ACCOUNTING "):]))
    final = next((ln for ln in text.splitlines() if ln.startswith("NQ_LIVE_BUFS_CLOSED=")), "")
    ok = ("NQ_DONE" in text and len(cases) == 17 and len(states) >= 1 and
          all(c.get("diffs") == 0 and c.get("max_abs") == 0 and
              c.get("nonfin") == 0 and c.get("tok_diffs") == 0 and
              c.get("ngen_eq") == 1 for c in cases) and
          all(s.get("conv_diffs") == 0 and s.get("rec_diffs") == 0 and
              s.get("kv_diffs") == 0 for s in states) and
          "NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0" in text and
          "caught=1" in text)
    return {"cases": cases, "states": states, "accounting": accounting,
            "final_line": final, "ok": bool(ok)}


def parse_selector_log(text: str) -> dict:
    cases = []
    uses = []
    states = []
    switch = {}
    switch_diff = {}
    for ln in text.splitlines():
        if ln.startswith("CASE "):
            cases.append(parse_kv_line(ln[len("CASE "):]))
        elif ln.startswith("VSUM_USE "):
            uses.append(parse_kv_line(ln[len("VSUM_USE "):]))
        elif ln.startswith("STATE_SELECTORS "):
            states.append(parse_kv_line(ln[len("STATE_SELECTORS "):]))
        elif ln.startswith("SWITCH_INC "):
            switch = parse_kv_line(ln[len("SWITCH_INC "):])
        elif ln.startswith("SWITCH_INC_DIFF "):
            switch_diff = parse_kv_line(ln[len("SWITCH_INC_DIFF "):])
    use_by_name = {u.get("name"): u for u in uses}
    uses_ok = True
    for c in cases:
        name = c.get("name")
        u = use_by_name.get(name)
        if not u:
            uses_ok = False
            continue
        # Reference (incumbent) must actually dispatch incumbent, test optimized.
        if not (u.get("ref_inc_calls", 0) > 0 and u.get("ref_opt_calls", 0) == 0 and
                u.get("ref_fallbacks", 0) == 0 and
                u.get("tst_opt_calls", 0) > 0 and u.get("tst_inc_calls", 0) == 0 and
                u.get("tst_fallbacks", 0) == 0):
            uses_ok = False
    state = states[0] if states else {}
    switch_ok = (bool(switch) and bool(switch_diff) and
                 switch.get("valid_before", 0) != 0 and
                 switch.get("valid_after", 1) == 0 and
                 switch.get("reused") == 0 and
                 switch.get("full_replay", 0) != 0 and
                 switch.get("reason") == "state-invalidated" and
                 switch_diff.get("diffs") == 0 and
                 switch_diff.get("nonfin") == 0 and
                 switch_diff.get("tok_diffs") == 0)
    state_ok = bool(state) and all(state.get(k) == 0 for k in
                                   ("conv_diffs", "rec_diffs", "kv_diffs",
                                    "logit_diffs", "tok_diffs"))
    ok = (bool(cases) and all(c.get("diffs") == 0 and c.get("max_abs") == 0 and
                              c.get("nonfin") == 0 and c.get("tok_diffs") == 0 and
                              c.get("ngen_eq") == 1 for c in cases)
          and uses_ok and state_ok and switch_ok
          and "VSUM_SEL_DONE" in text
          and "VSUM_SEL_CLOSED_BUFS=0  LIVE_GRPS=0" in text
          and "DEPTH=0  FDEPTH=0" in text)
    return {"cases": cases, "vsum_use": uses, "uses_ok": uses_ok,
            "state_selectors": state, "state_ok": state_ok,
            "switch_incremental": switch, "switch_diff": switch_diff,
            "switch_ok": switch_ok, "ok": bool(ok)}


def parse_taps_log(text: str) -> dict:
    fields = []
    for ln in text.splitlines():
        if ln.startswith(("TAP_OBS", "TAP_INT", "CUSTOM_")):
            fields.append(ln.strip())
    obs = next((ln for ln in fields if ln.startswith("TAP_OBS")), "")
    intl = next((ln for ln in fields if ln.startswith("TAP_INT")), "")
    custom = [ln for ln in fields if ln.startswith("CUSTOM_")]
    ok = ("GC_DONE" in text and
          "GC_LIVE_BUFS_CLOSED=0 GC_LIVE_GRPS_CLOSED=0 GC_DEPTH=0 GC_FDEPTH=0" in text and
          "TAP_OBS" in obs and "logit_diffs=0" in obs and
          "TAP_INT" in intl and "restore_diffs=0" in intl and
          len(custom) == 4 and all("logit_diffs=0" in ln for ln in custom) and
          all(int(re.search(r"hits=(\d+)", ln).group(1)) > 0 for ln in custom if "hits=" in ln))
    return {"fields": fields, "ok": bool(ok)}


def parse_faults_log(text: str) -> dict:
    keys = ("FAULT_", "UPLOAD_OK", "MID_FAULT", "CANCEL_", "ALLOC_FAULT",
            "UNLOAD_OPEN_GROUP", "GF4_")
    fields = []
    for ln in text.splitlines():
        if any(k in ln for k in keys):
            fields.append(ln.strip())
    joined = text
    ok = ("GF4_DONE" in text and
          all(k in joined for k in (
              "FAULT_DL caught=", "FAULT_DL_RECOVER_DIFFS=0",
              "FAULT_UP_RECOVER_DIFFS=0", "UPLOAD_OK caught=0 upload_attempts=1",
              "FAULT_MID caught=", "MID_FAULT_RESET_DIFFS=0",
              "CANCEL_DECODE ngen=2", "CANCEL_DECODE_RESET_DIFFS=0",
              "CANCEL_PREFILL caught=", "CANCEL_PREFILL_RESET_DIFFS=0",
              "FAULT_ALLOC caught=", "ALLOC_FAULT_RESET_DIFFS=0",
              "UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0")))
    # At least one fault path must have been caught (-1) in each model.
    ok = ok and ("caught=-1" in joined)
    return {"fields": fields, "ok": bool(ok)}


PARSERS = {
    "graph4_model": parse_graph4_model_log,
    "selectors": parse_selector_log,
    "taps": parse_taps_log,
    "faults": parse_faults_log,
}


def parse_interventions_log(text: str) -> dict:
    fields = []
    for ln in text.splitlines():
        if "INT_OBS" in ln or "INT_OP" in ln or "INT_DONE" in ln or "INT_LIVE" in ln:
            fields.append(ln.strip())
    ops = []
    for ln in fields:
        if "INT_OP" in ln:
            kv = parse_kv_line(ln[ln.find("INT_OP") + len("INT_OP"):])
            ops.append(kv)
    obs = next((parse_kv_line(ln[ln.find("INT_OBS") + len("INT_OBS"):])
                for ln in fields if "INT_OBS" in ln), {})
    ok = ("INT_DONE" in text and
          len(ops) == 3 and
          all(o.get("name") in ("mul", "add", "set") and
              o.get("effect_diffs", 0) > 0 and o.get("restore_diffs") == 0
              for o in ops) and
          obs.get("logit_diffs") == 0 and
          obs.get("nelem") == obs.get("expected") and
          "INT_LIVE_BUFS_CLOSED=0 INT_LIVE_GRPS_CLOSED=0 INT_DEPTH=0 INT_FDEPTH=0" in text)
    return {"fields": fields, "ops": ops, "obs": obs, "ok": bool(ok)}


PARSERS["interventions"] = parse_interventions_log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="optional subset: graph4_model, selectors, taps, faults")
    ap.add_argument("--reparse", action="store_true",
                    help="reparse existing evidence logs without rerunning")
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    if args.reparse:
        outpath = EXP / "evidence" / "whole-model-qualification.json"
        doc = json.loads(outpath.read_text())
        for name, res in doc["results"].items():
            kind = res.get("kind")
            logp = ROOT / res["log"] if not Path(res["log"]).is_absolute() else Path(res["log"])
            if not logp.exists():
                logp = EXP / res["log"]
            parsed = PARSERS[kind](logp.read_text())
            res["parsed"] = parsed
            res["ok"] = bool(res.get("exit_code") == 0 and parsed["ok"])
        doc["all_ok"] = all(v["ok"] for v in doc["results"].values())
        outpath.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"REPARSE all_ok={doc['all_ok']} cases={len(doc['results'])}")
        return 0 if doc["all_ok"] else 1
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2a-whole-model")
    tracker.record_own()
    host_before = host_conditions.snapshot()
    results = {}
    outpath = EXP / "evidence" / "whole-model-qualification.json"
    prev = json.loads(outpath.read_text()) if outpath.exists() else {}
    results.update(prev.get("results", {}))
    base_env = os.environ.copy()
    base_env.update({
        "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_GFORTH": GFORTH,
    })
    drivers = {
        "graph4_model": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-model.fs", "graph4_model"),
        "selectors": (EXP / "forth/qualify-graph4-vsum-selectors.fs", "selectors"),
        "taps": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-taps-custom.fs", "taps"),
        "faults": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-faults.fs", "faults"),
        "interventions": (EXP / "forth/qualify-vsum-interventions.fs", "interventions"),
    }
    try:
        for tag in args.models:
            model = MODELS[tag]
            for kind, (script, parser_key) in drivers.items():
                if args.only and kind not in args.only:
                    continue
                name = f"{kind}-{tag}-optimized"
                env = base_env.copy()
                env.update({
                    "G4_MODEL": model,
                    "G4_WORKERS": str(WORKERS[tag]),
                    "G4_IS27B": IS27B[tag],
                    "FORTHBRAIN_METAL_VSUM": "optimized",
                })
                if tag == "08b":
                    env["MTL_DEBUG_LAYER"] = "1"
                # The selector driver toggles locally, but enabled env is harmless.
                pre = host_conditions.snapshot()
                t0 = time.monotonic()
                code, out = bench_pids.run_recorded(
                    [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
                    timeout=1800, task=f"r003g2a-{name}")
                wall = time.monotonic() - t0
                logp = EV / f"{name}.log"
                logp.write_text(out)
                parsed = PARSERS[parser_key](out)
                ok = code == 0 and parsed["ok"]
                results[name] = {
                    "ok": bool(ok), "exit_code": code, "wall_s": round(wall, 3),
                    "log": str(logp.relative_to(EXP)),
                    "model": model, "model_tag": tag, "kind": kind,
                    "selector": "optimized" if kind != "selectors" else "incumbent_vs_optimized",
                    "parsed": parsed,
                    "host_before": {
                        "swap_used_mib": pre["swap"].get("used_mib"),
                        "load1": pre["loadavg"].get("load1"),
                        "memory_free_pct": pre["memory_pressure"].get("free_percentage"),
                    },
                }
                print(f"{name}: ok={ok} code={code} wall={wall:.1f}s", flush=True)
                if not ok:
                    print(out[-1500:], flush=True)
                (outpath).write_text(json.dumps({
                    "description": "Whole-model graph4 optimized-vsum qualification (both models)",
                    "results": results,
                    "all_ok": all(v["ok"] for v in results.values()),
                    "host_before": host_before,
                    "host_after": host_conditions.snapshot(),
                }, indent=2) + "\n")
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    # Refresh host_after and all_ok after merging results.
    doc = {
        "description": "Whole-model graph4 optimized-vsum qualification (both models)",
        "results": results,
        "all_ok": all(v["ok"] for v in results.values()) and bool(no_owned),
        "no_owned_remain": bool(no_owned),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    outpath.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"WHOLE_MODEL_QUALIFICATION all_ok={doc['all_ok']} no_owned={no_owned}")
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
