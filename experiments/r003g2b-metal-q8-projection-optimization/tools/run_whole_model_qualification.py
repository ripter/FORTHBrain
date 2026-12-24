#!/usr/bin/env python3
"""R003.G.2B Milestone 6 — whole-model qualification on both models.

Runs the direct kernel-selector comparison, graph=2-vs-native-CPU comparison,
and the archived graph=4 model/taps/faults/intervention qualification drivers
against the new production q8opt integration with optimized exact vsum.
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
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
WMDIR = EV / "whole-model"
TMP = ROOT / "build/tmp/r003g2b"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODELS = {
    "08b": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
    "27b": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
}
WORKERS = {"08b": 8, "27b": 10}
IS27B = {"08b": 0, "27b": 1}

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)
spec_arch = importlib.util.spec_from_file_location(
    "arch_wm", ROOT / "experiments/r003g2a-metal-parallel-vsum/tools/run_whole_model_qualification.py")
arch_wm = importlib.util.module_from_spec(spec_arch)
assert spec_arch.loader
spec_arch.loader.exec_module(arch_wm)


def parse_kv(line: str) -> dict:
    out = {}
    for tok in line.strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in ("name", "reason", "graph_mode"):
            out[k] = v
        elif k in ("max_abs", "max_scaled_rel"):
            out[k] = float(v)
        else:
            try:
                out[k] = int(v)
            except ValueError:
                out[k] = v
    return out


def parse_selectors(text: str) -> dict:
    cases, uses, states = [], [], []
    switch, switch_diff, inc, edit = {}, {}, {}, {}
    for ln in text.splitlines():
        if ln.startswith("CASE "):
            cases.append(parse_kv(ln[5:]))
        elif ln.startswith("Q8_USE "):
            uses.append(parse_kv(ln[7:]))
        elif ln.startswith("STATE_KERNELS "):
            states.append(parse_kv(ln[14:]))
        elif ln.startswith("SWITCH_KERNEL "):
            switch = parse_kv(ln[14:])
        elif ln.startswith("SWITCH_KERNEL_DIFF "):
            switch_diff = parse_kv(ln[19:])
        elif ln.startswith("INC_Q8OPT "):
            inc = parse_kv(ln[10:])
        elif ln.startswith("EDIT_Q8OPT "):
            edit = parse_kv(ln[11:])
    uses_ok = True
    for u in uses:
        if any(u.get(k, 0) != 0 for k in
               ("ref_dec", "ref_r2", "ref_r4b4", "ref_r4b8", "ref_fb")):
            uses_ok = False
        if u.get("tst_fb", 0) != 0:
            uses_ok = False
        if sum(u.get(k, 0) for k in ("tst_dec", "tst_r2", "tst_r4b4", "tst_r4b8")) <= 0:
            uses_ok = False
    cases_ok = bool(cases) and all(
        c.get("diffs") == 0 and c.get("max_abs") == 0 and c.get("nonfin") == 0 and
        c.get("tok_diffs") == 0 and c.get("ngen_eq") == 1 for c in cases)
    state = states[0] if states else {}
    state_ok = bool(state) and all(state.get(k) == 0 for k in
                                   ("conv_diffs", "rec_diffs", "kv_diffs",
                                    "logit_diffs", "tok_diffs"))
    switch_ok = (bool(switch) and switch.get("valid_before", 0) != 0 and
                 switch.get("valid_after", 1) == 0 and switch.get("reused") == 0 and
                 switch.get("full_replay", 0) != 0 and
                 switch.get("reason") == "state-invalidated" and
                 switch_diff.get("diffs") == 0 and switch_diff.get("nonfin") == 0 and
                 switch_diff.get("tok_diffs") == 0)
    inc_ok = inc.get("reused", 0) > 0 and inc.get("reason") == "none" and \
        any(c.get("name") == "inc_q8opt_incremental" and c.get("diffs") == 0 for c in cases)
    edit_ok = edit.get("reused") == 0 and edit.get("reason") == "prefix-mismatch" and \
        any(c.get("name") == "edited_q8opt" and c.get("diffs") == 0 for c in cases)
    cleanup_ok = ("Q8_SEL_CLOSED_BUFS=0  LIVE_GRPS=0  DEPTH=0  FDEPTH=0" in text and
                  "Q8_SEL_DONE" in text)
    ok = cases_ok and uses_ok and state_ok and switch_ok and inc_ok and edit_ok and cleanup_ok
    return {"cases": cases, "q8_use": uses, "uses_ok": uses_ok, "cases_ok": cases_ok,
            "state": state, "state_ok": state_ok, "switch": switch,
            "switch_diff": switch_diff, "switch_ok": switch_ok,
            "incremental": inc, "inc_ok": inc_ok, "edited": edit, "edit_ok": edit_ok,
            "cleanup_ok": cleanup_ok, "ok": bool(ok)}


def parse_graph2_cpu(text: str) -> dict:
    cases, inc = [], []
    for ln in text.splitlines():
        if ln.startswith("G2CASE "):
            cases.append(parse_kv(ln[7:]))
        elif ln.startswith("G2INCINC "):
            inc.append(parse_kv(ln[9:]))
    cases_ok = bool(cases) and all(
        c.get("diffs") == 0 and c.get("max_abs") == 0 and c.get("nonfin") == 0 and
        c.get("tok_diffs") == 0 for c in cases)
    inc_ok = (len(inc) == 2 and inc[0].get("reused", 0) > 0 and
              inc[0].get("reason") == "none" and inc[1].get("reused") == 0 and
              inc[1].get("reason") == "prefix-mismatch")
    cleanup_ok = ("G2CPU_CLOSED_BUFS=0  LIVE_GRPS=0  DEPTH=0  FDEPTH=0" in text and
                  "G2CPU_DONE" in text)
    return {"cases": cases, "incremental": inc, "cases_ok": cases_ok,
            "inc_ok": inc_ok, "cleanup_ok": cleanup_ok,
            "ok": bool(cases_ok and inc_ok and cleanup_ok)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--reuse-existing", action="store_true")
    args = ap.parse_args()
    WMDIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2b-whole-model")
    tracker.record_own()
    host_before = host_conditions.snapshot()
    base_env = os.environ.copy()
    base_env.update({
        "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_GFORTH": GFORTH,
        "FORTHBRAIN_METAL_KERNEL": "q8opt",
        "FORTHBRAIN_METAL_VSUM": "optimized",
    })
    drivers = {
        "selectors": (EXP / "forth/qualify-q8-kernel-selectors.fs", parse_selectors),
        "graph2_cpu": (EXP / "forth/qualify-q8-graph2-cpu.fs", parse_graph2_cpu),
        "graph4_model": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-model.fs",
                         arch_wm.PARSERS["graph4_model"]),
        "taps": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-taps-custom.fs",
                 arch_wm.PARSERS["taps"]),
        "faults": (ROOT / "experiments/r003f4d-metal-full-attention/forth/qualify-graph4-faults.fs",
                   arch_wm.PARSERS["faults"]),
        "interventions": (ROOT / "experiments/r003g2a-metal-parallel-vsum/forth/qualify-vsum-interventions.fs",
                          arch_wm.PARSERS["interventions"]),
    }
    results = {}
    outpath = WMDIR / "whole-model-qualification.json"
    try:
        for tag in args.models:
            for name, (script, parser) in drivers.items():
                if args.only and name not in args.only:
                    continue
                key = f"{name}-{tag}"
                logp = WMDIR / f"{key}.log"
                if args.reuse_existing and logp.exists():
                    out = logp.read_text()
                    parsed = parser(out)
                    code = 0
                    wall = 0.0
                else:
                    env = base_env.copy()
                    env.update({
                        "G4_MODEL": MODELS[tag],
                        "G4_WORKERS": str(WORKERS[tag]),
                        "G4_IS27B": str(IS27B[tag]),
                    })
                    if tag == "08b":
                        env["MTL_DEBUG_LAYER"] = "1"
                    pre = host_conditions.snapshot()
                    t0 = time.monotonic()
                    code, out = bench_pids.run_recorded(
                        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
                        timeout=1800, task=f"r003g2b-{key}")
                    wall = time.monotonic() - t0
                    logp.write_text(out)
                    parsed = parser(out)
                    host_after_run = host_conditions.snapshot()
                ok = code == 0 and parsed["ok"]
                results[key] = {
                    "ok": bool(ok), "exit_code": code, "wall_s": round(wall, 3),
                    "log": str(logp), "script": str(script), "model_tag": tag,
                    "driver": name, "parsed": parsed,
                }
                print(f"{key}: ok={ok} code={code} wall={wall:.1f}s", flush=True)
                if not ok:
                    print(out[-1500:], flush=True)
                outpath.write_text(json.dumps({
                    "description": "R003.G.2B whole-model qualification (both models, q8opt)",
                    "results": results,
                    "all_ok": all(v["ok"] for v in results.values()),
                }, indent=2) + "\n")
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    doc = {
        "description": "R003.G.2B whole-model qualification (both models, q8opt)",
        "results": results,
        "all_ok": all(v["ok"] for v in results.values()) and bool(no_owned),
        "no_owned_remain": bool(no_owned),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    outpath.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"WHOLE_MODEL_QUALIFICATION all_ok={doc['all_ok']} results={len(results)}")
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
