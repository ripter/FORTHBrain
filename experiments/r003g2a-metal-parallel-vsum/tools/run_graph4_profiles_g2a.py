#!/usr/bin/env python3
"""R003.G.2A Milestone 5.4 — profile graph=4 incumbent/optimized using the
existing R003.G.1 instrumentation (diagnostic profile bridge, timeline
profiler, host stage timers, host-only per-kernel dispatch counters)."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence" / "profile"
TMP = ROOT / "build/tmp/r003g2a"
PID_DIR = TMP / "pids"
LIBDIR = TMP / "lib"
PROFILE_CACHE = TMP / "profile-cache"
PROMPT_DIR = TMP / "bench-prompts"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
PROFILE_DRIVER = EXP / "forth/profile-driver-g2a.fs"
WORKLOADS_27B = ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json"
LONG_27B = ROOT / "experiments/r003f2-metal-tiled-prefill/evidence/bench-27b-long-raw.json"

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)


def prepare_prompts():
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    ids = {k: list(v["token_ids"]) for k, v in json.loads(WORKLOADS_27B.read_text())["workloads"].items()}
    ld = json.loads(LONG_27B.read_text())
    ids["long1200"] = list(ld["workload"]["token_ids"])
    for k in ("w3_short", "card185", "long512", "long1200"):
        (PROMPT_DIR / f"27b-{k}.ids").write_text(" ".join(str(x) for x in ids[k]) + "\n")


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    prepare_prompts()
    build = subprocess.run([sys.executable, str(EXP / "tools/build_profile_bridge_g2a.py")],
                           capture_output=True, text=True, cwd=ROOT)
    (EV / "profile-bridge-build.log").write_text(build.stdout + build.stderr)
    if build.returncode != 0:
        print(build.stdout + build.stderr)
        return 1
    PROFILE_CACHE.mkdir(parents=True, exist_ok=True)
    env_cc = os.environ.copy()
    env_cc.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(PROFILE_CACHE),
                   "FORTHBRAIN_GFORTH": GFORTH})
    subprocess.run(["sh", str(ROOT / "tools/cli/ensure-gforth-libcc.sh")],
                   env=env_cc, cwd=ROOT, check=True)
    cases = [
        # name, workload, selector, max_new, timeline, cpu, kprof, label, csv
        ("27b-g4-opt-card185-prefill", "card185", "optimized", 1, 1, 1, 1,
         "card185-prefill-opt", "27b-g4-opt-card185-prefill.csv"),
        ("27b-g4-inc-card185-prefill", "card185", "incumbent", 1, 1, 1, 1,
         "card185-prefill-inc", "27b-g4-inc-card185-prefill.csv"),
        ("27b-g4-opt-long512-prefill", "long512", "optimized", 1, 1, 1, 1,
         "long512-prefill-opt", "27b-g4-opt-long512-prefill.csv"),
        ("27b-g4-inc-long512-prefill", "long512", "incumbent", 1, 1, 1, 1,
         "long512-prefill-inc", "27b-g4-inc-long512-prefill.csv"),
        ("27b-g4-opt-card185-full", "card185", "optimized", 48, 1, 1, 1,
         "card185-full-opt", "27b-g4-opt-card185-full.csv"),
        ("27b-g4-inc-card185-full", "card185", "incumbent", 48, 1, 1, 1,
         "card185-full-inc", "27b-g4-inc-card185-full.csv"),
        ("27b-g4-opt-long512-full", "long512", "optimized", 8, 1, 1, 1,
         "long512-full-opt", "27b-g4-opt-long512-full.csv"),
        ("27b-g4-inc-long512-full", "long512", "incumbent", 8, 1, 1, 1,
         "long512-full-inc", "27b-g4-inc-long512-full.csv"),
    ]
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g2a-profiles")
    tracker.record_own()
    host_before = host_conditions.snapshot()
    results = {}
    try:
        for (name, wl, selector, maxnew, timeline, cpu, kprof, label, csvname) in cases:
            if only is not None and only not in name:
                continue
            env = os.environ.copy()
            env.update({
                "TMPDIR": str(TMP), "XDG_CACHE_HOME": str(PROFILE_CACHE),
                "FORTHBRAIN_LIBDIR": str(LIBDIR),
                "FORTHBRAIN_METAL_VSUM": selector,
                "R1_MODEL": MODEL_27B,
                "R1_PROMPT_FILE": str(PROMPT_DIR / f"27b-{wl}.ids"),
                "R1_BACKEND": "metal", "R1_GRAPH": "4", "R1_WORKERS": "10",
                "R1_BATCH": "32", "R1_CONTEXT": "4096",
                "R1_MAX_NEW": str(maxnew), "R1_WARMUP": "1", "R1_REUSE": "0",
                "R1_PROF_TIMELINE": str(timeline), "R1_PROF_CPU": str(cpu),
                "R1_PROF_KERNELS": str(kprof), "R1_LABEL": label,
                "R1_CSV": str(EV / csvname),
            })
            t0 = time.monotonic()
            code, out = bench_pids.run_recorded(
                [GFORTH, str(PROFILE_DRIVER)], env=env, cwd=ROOT,
                pid_dir=PID_DIR, timeout=900, task=f"r003g2a-prof-{name}")
            wall = time.monotonic() - t0
            logp = EV / f"{name}.log"
            logp.write_text(out)
            prof = next((ln for ln in out.splitlines() if ln.startswith("PROF ")), "")
            kprof_lines = [ln for ln in out.splitlines() if ln.startswith("KPROF ")]
            ok = code == 0 and bool(prof) and "DONE live_bufs=0 live_grps=0" in out
            results[name] = {
                "ok": bool(ok), "exit_code": code, "wall_s": round(wall, 3),
                "log": str(logp.relative_to(EXP)), "csv": csvname,
                "selector": selector, "workload": wl, "max_new": maxnew,
                "label": label, "prof_line": prof,
                "kprof": {ln.split()[1].split("=", 1)[1]: {
                    "dispatches": int(ln.split()[2].split("=", 1)[1]),
                    "threads": int(ln.split()[3].split("=", 1)[1]),
                } for ln in kprof_lines},
            }
            print(f"{name}: ok={ok} code={code} wall={wall:.1f}s kprof={len(kprof_lines)}",
                  flush=True)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    outpath = EV / "profiles.json"
    if only is not None and outpath.exists():
        prev = json.loads(outpath.read_text())
        merged = dict(prev.get("cases", {}))
        merged.update(results)
        results = merged
    doc = {
        "description": "R003.G.2A graph=4 profiles with the existing R003.G.1 instrumentation (diagnostic bridge; non-wrapping timeline/CPU timers/host-only kernel dispatch counters)",
        "cases": results,
        "all_ok": all(v["ok"] for v in results.values()) and bool(no_owned),
        "no_owned_remain": bool(no_owned),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    (EV / "profiles.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"PROFILES all_ok={doc['all_ok']} no_owned={no_owned}")
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
