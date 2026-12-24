#!/usr/bin/env python3
"""R003.G.2D Milestone 6 — whole-model numerical and persistent-state
qualification on both supported models.

Runs the rec-selector driver (complete 248,320-logit equality opt vs inc,
seeded sampling, persistent conv/recurrent/KV state, selector-switch
invalidation, incremental/edited-history) and the archived graph=2 CPU, graph=4
model, taps/custom, faults and intervention drivers against the new production
integration (default rec opt, BF16 a7, Q8 q8opt, vsum optimized)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
WMDIR = EV / "whole-model"
TMP = ROOT / "build/tmp/r003g2d"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODELS = {
    "08b": str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
    "27b": str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"),
}
WORKERS = {"08b": 8, "27b": 10}
IS27B = {"08b": 0, "27b": 1}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(mod)
    return mod


bench_pids = _load("bench_pids", ROOT / "tools/bench-pids.py")
host_conditions = _load("host_conditions", ROOT / "experiments/r003g2b-metal-q8-projection-optimization/tools/host_conditions.py")
g2b = _load("g2b_wm", ROOT / "experiments/r003g2b-metal-q8-projection-optimization/tools/run_whole_model_qualification.py")
arch_wm = _load("arch_wm", ROOT / "experiments/r003g2a-metal-parallel-vsum/tools/run_whole_model_qualification.py")
parse_kv = g2b.parse_kv


def parse_rec_selectors(text: str, is27b: bool) -> dict:
    cases, uses, states = [], [], []
    switch = switch_diff = inc = edit = {}
    for ln in text.splitlines():
        if ln.startswith("CASE "):
            cases.append(parse_kv(ln[5:]))
        elif ln.startswith("REC_USE "):
            uses.append(parse_kv(ln[8:]))
        elif ln.startswith("STATE_KERNELS "):
            states.append(parse_kv(ln[14:]))
        elif ln.startswith("SWITCH_KERNEL "):
            switch = parse_kv(ln[14:])
        elif ln.startswith("SWITCH_KERNEL_DIFF "):
            switch_diff = parse_kv(ln[19:])
        elif ln.startswith("INC_REC "):
            inc = parse_kv(ln[8:])
        elif ln.startswith("EDIT_REC "):
            edit = parse_kv(ln[9:])
    uses_ok = bool(uses)
    g4_uses = 0
    for u in uses:
        name = str(u.get("name", ""))
        q8_keys = ("dec", "r2", "r4b4", "r4b8")
        q8_same = all(u.get("ref_" + k, -1) == u.get("tst_" + k, -2) for k in q8_keys)
        fb_zero = u.get("tst_fb", 0) == 0 and u.get("ref_fb", 0) == 0
        ref_clean = u.get("ref_a7", -1) == 0 and u.get("ref_a7fb", -1) == 0
        is_g4 = ("g4" in name) or (name == "seeded_kernels")
        if not (q8_same and fb_zero and ref_clean):
            uses_ok = False
        if is_g4:
            g4_uses += 1
            # Every graph=4 case must have dispatched the opt gate kernel and
            # counted a nonzero request element total, with zero device fallback.
            if name == "seeded_kernels":
                if u.get("tst_a7", 0) <= 0 or u.get("req_total", 0) <= 0:
                    uses_ok = False
            else:
                if u.get("tst_a7", 0) <= 0 or u.get("req_total", 0) <= 0:
                    uses_ok = False
        else:
            if u.get("tst_a7", 0) != 0 or u.get("req_total", 0) != 0:
                uses_ok = False
        if u.get("req_fallback", 0) < 0 or u.get("req_fallback", 0) > u.get("req_total", 0):
            uses_ok = False
        if u.get("tst_a7fb", 0) != u.get("req_fallback", 0):
            uses_ok = False
    if is27b and g4_uses < 6:
        uses_ok = False
    cases_ok = bool(cases) and all(
        c.get("diffs") == 0 and c.get("max_abs") == 0 and c.get("nonfin") == 0 and
        c.get("tok_diffs") == 0 and c.get("ngen_eq") == 1 for c in cases)
    state = states[0] if states else {}
    state_ok = bool(state) and all(state.get(k) == 0 for k in
                                   ("conv_diffs", "rec_diffs", "kv_diffs", "logit_diffs", "tok_diffs"))
    switch_ok = (bool(switch) and switch.get("valid_before", 0) != 0 and
                 switch.get("valid_after", 1) == 0 and switch.get("reused", 0) == 0 and
                 switch.get("full_replay", 0) != 0 and
                 switch.get("reason") == "state-invalidated" and
                 switch_diff.get("diffs") == 0 and switch_diff.get("nonfin") == 0 and
                 switch_diff.get("tok_diffs") == 0)
    inc_ok = inc.get("reused", 0) > 0 and inc.get("reason") == "none" and \
        any(c.get("name") == "inc_rec_incremental" and c.get("diffs") == 0 for c in cases)
    edit_ok = edit.get("reused") == 0 and edit.get("reason") == "prefix-mismatch" and \
        any(c.get("name") == "edited_rec" and c.get("diffs") == 0 for c in cases)
    cleanup_ok = ("REC_SEL_CLOSED_BUFS=0  LIVE_GRPS=0  DEPTH=0  FDEPTH=0" in text and
                  "REC_SEL_DONE" in text)
    ok = cases_ok and uses_ok and state_ok and switch_ok and inc_ok and edit_ok and cleanup_ok
    return {"cases": cases, "rec_use": uses, "uses_ok": uses_ok, "cases_ok": cases_ok,
            "state": state, "state_ok": state_ok, "switch": switch, "switch_diff": switch_diff,
            "switch_ok": switch_ok, "incremental": inc, "inc_ok": inc_ok, "edited": edit,
            "edit_ok": edit_ok, "cleanup_ok": cleanup_ok, "ok": bool(ok)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["08b", "27b"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--reuse-existing", action="store_true")
    ap.add_argument("--rec-kernel", default="opt")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    global WMDIR
    if args.outdir:
        WMDIR = Path(args.outdir)
    WMDIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2d-whole-model")
    tracker.record_own()
    host_before = host_conditions.snapshot()
    base_env = os.environ.copy()
    base_env.update({
        "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_GFORTH": GFORTH,
        "FORTHBRAIN_METAL_KERNEL": "q8opt",
        "FORTHBRAIN_METAL_VSUM": "optimized",
        "FORTHBRAIN_METAL_BF16_KERNEL": "a7",
        "FORTHBRAIN_METAL_REC_KERNEL": args.rec_kernel,
    })
    drivers = {
        "selectors": (EXP / "forth/qualify-rec-kernel-selectors.fs", None),
        "graph2_cpu": (ROOT / "experiments/r003g2b-metal-q8-projection-optimization/forth/qualify-q8-graph2-cpu.fs",
                       g2b.parse_graph2_cpu),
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
            is27b = bool(IS27B[tag])
            for name, (script, parser) in drivers.items():
                if args.only and name not in args.only:
                    continue
                key = f"{name}-{tag}"
                logp = WMDIR / f"{key}.log"
                if args.reuse_existing and logp.exists():
                    out = logp.read_text()
                    parsed = (parser(out) if parser else parse_rec_selectors(out, is27b))
                    code, wall = 0, 0.0
                else:
                    env = base_env.copy()
                    env.update({"G4_MODEL": MODELS[tag], "G4_WORKERS": str(WORKERS[tag]),
                                "G4_IS27B": str(IS27B[tag])})
                    if tag == "08b":
                        env["MTL_DEBUG_LAYER"] = "1"
                    t0 = time.monotonic()
                    code, out = bench_pids.run_recorded(
                        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
                        timeout=5400, task=f"r003g2d-{key}")
                    wall = time.monotonic() - t0
                    logp.write_text(out)
                    parsed = (parser(out) if parser else parse_rec_selectors(out, is27b))
                ok = code == 0 and parsed["ok"]
                results[key] = {"ok": bool(ok), "exit_code": code, "wall_s": round(wall, 3),
                                "log": str(logp), "script": str(script), "model_tag": tag,
                                "driver": name, "parsed": parsed}
                print(f"{key}: ok={ok} code={code} wall={wall:.1f}s", flush=True)
                if not ok:
                    print(out[-1500:], flush=True)
                outpath.write_text(json.dumps({
                    "description": "R003.G.2D whole-model qualification (both models; rec opt vs inc)",
                    "rec_kernel_env": args.rec_kernel,
                    "results": results,
                    "all_ok": all(v["ok"] for v in results.values()),
                }, indent=2) + "\n")
    finally:
        tracker.remove_own()
    doc = {
        "description": "R003.G.2D whole-model qualification (both models; rec opt vs inc)",
        "rec_kernel_env": args.rec_kernel,
        "results": results,
        "all_ok": all(v["ok"] for v in results.values()),
        "no_owned_remain": bool(bench_pids.verify_no_owned(PID_DIR)),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    outpath.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"WHOLE_MODEL_QUALIFICATION all_ok={doc['all_ok']} results={len(results)}")
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
