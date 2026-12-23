#!/usr/bin/env python3
"""R003.G.1 — Run whole-engine profile sessions with the diagnostic bridge.

Runs profile-driver.fs (non-wrapping instrumentation) on representative 27B
decode/prefill workloads for Metal graph=4, graph=3, and native CPU R002, plus
a short 0.8B graph=4 profiling pair. Raw logs include PROF, KPROF and timeline
CSV paths under evidence/profile/.
"""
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
EV = EXP / "evidence"
PDIR = EV / "profile"
TMP = ROOT / "build/tmp/r003g1"
PID_DIR = TMP / "pids"
LIBDIR = TMP / "lib"
PROFILE_CACHE = TMP / "profile-cache"
PROMPT_DIR = TMP / "bench-prompts"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
spec_hc = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec_hc)
assert spec_hc.loader
spec_hc.loader.exec_module(host_conditions)


def load_ids() -> dict:
    ids27 = {k: list(v["token_ids"]) for k, v in json.loads(
        (ROOT / "experiments/r003e-metal-qwen27b/evidence/workloads.json").read_text())["workloads"].items()}
    ids08 = {k: list(v) for k, v in json.loads(
        (ROOT / "experiments/r003f3b-metal-bf16-projections/evidence/bench-08b-raw.json").read_text())["token_ids"].items()}
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    for tag, m in (("27b", ids27), ("08b", ids08)):
        for wl, ids in m.items():
            (PROMPT_DIR / f"{tag}-{wl}.ids").write_text(" ".join(str(x) for x in ids) + "\n")
    return {"27b": ids27, "08b": ids08}


def main() -> int:
    PDIR.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    build = subprocess.run([sys.executable, str(EXP / "tools/build_profile_bridge.py")],
                           capture_output=True, text=True, cwd=ROOT)
    if build.returncode != 0:
        print(build.stdout + build.stderr)
        return 1
    PROFILE_CACHE.mkdir(parents=True, exist_ok=True)
    env_cc = os.environ.copy()
    env_cc.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(PROFILE_CACHE),
                   "FORTHBRAIN_GFORTH": GFORTH})
    subprocess.run(["sh", str(ROOT / "tools/cli/ensure-gforth-libcc.sh")], env=env_cc, cwd=ROOT, check=True)
    load_ids()
    only = None
    if len(sys.argv) > 2 and sys.argv[1] == "--only":
        only = set(sys.argv[2:])
    cases = [
        # name, model, ids key, backend, graph, workers, ctx, max_new, warmup, timeline, cpu, kprof, label, csv
        ("27b-g4-card185-full", MODEL_27B, "27b-card185", "metal", 4, 10, 4096, 48, 1, 1, 1, 1, "card185-full", "27b-g4-card185-full.csv"),
        ("27b-g4-card185-prefill", MODEL_27B, "27b-card185", "metal", 4, 10, 4096, 1, 1, 1, 1, 1, "card185-prefill", "27b-g4-card185-prefill.csv"),
        ("27b-g3-card185-full", MODEL_27B, "27b-card185", "metal", 3, 10, 4096, 48, 1, 1, 1, 1, "card185-full", "27b-g3-card185-full.csv"),
        ("27b-g3-card185-prefill", MODEL_27B, "27b-card185", "metal", 3, 10, 4096, 1, 1, 1, 1, 1, "card185-prefill", "27b-g3-card185-prefill.csv"),
        ("27b-g4-w3-full", MODEL_27B, "27b-w3_short", "metal", 4, 10, 4096, 8, 1, 1, 0, 1, "w3_short-full", "27b-g4-w3-full.csv"),
        ("27b-g4-w3-prefill", MODEL_27B, "27b-w3_short", "metal", 4, 10, 4096, 1, 1, 1, 0, 1, "w3_short-prefill", "27b-g4-w3-prefill.csv"),
        ("27b-g4-long512-full", MODEL_27B, "27b-long512", "metal", 4, 10, 4096, 8, 1, 1, 0, 1, "long512-full", "27b-g4-long512-full.csv"),
        ("27b-g4-long512-prefill", MODEL_27B, "27b-long512", "metal", 4, 10, 4096, 1, 1, 1, 0, 1, "long512-prefill", "27b-g4-long512-prefill.csv"),
        ("27b-cpu-card185-full", MODEL_27B, "27b-card185", "native", 0, 10, 4096, 48, 1, 0, 1, 0, "card185-full", None),
        ("27b-cpu-card185-prefill", MODEL_27B, "27b-card185", "native", 0, 10, 4096, 1, 1, 0, 1, 0, "card185-prefill", None),
        ("08b-g4-card185-full", MODEL_08B, "08b-card185", "metal", 4, 8, 4096, 16, 1, 1, 1, 1, "card185-full", "08b-g4-card185-full.csv"),
        ("08b-g4-card185-prefill", MODEL_08B, "08b-card185", "metal", 4, 8, 4096, 1, 1, 1, 1, 1, "card185-prefill", "08b-g4-card185-prefill.csv"),
    ]
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g1-profiles")
    tracker.record_own()
    results = {}
    host_before = host_conditions.snapshot()
    try:
        for (name, model, ids, backend, graph, workers, ctx, maxnew, warmup,
             timeline, cpu, kprof, label, csvname) in cases:
            if only is not None and name not in only:
                continue
            env = os.environ.copy()
            env.update({
                "TMPDIR": str(TMP),
                "XDG_CACHE_HOME": str(PROFILE_CACHE),
                "FORTHBRAIN_LIBDIR": str(LIBDIR),
                "R1_MODEL": model,
                "R1_PROMPT_FILE": str(PROMPT_DIR / f"{ids}.ids"),
                "R1_BACKEND": backend,
                "R1_GRAPH": str(graph),
                "R1_WORKERS": str(workers),
                "R1_BATCH": "32",
                "R1_CONTEXT": str(ctx),
                "R1_MAX_NEW": str(maxnew),
                "R1_WARMUP": str(warmup),
                "R1_REUSE": "0",
                "R1_PROF_TIMELINE": str(timeline),
                "R1_PROF_CPU": str(cpu),
                "R1_PROF_KERNELS": str(kprof),
                "R1_LABEL": label,
            })
            if csvname:
                env["R1_CSV"] = str(PDIR / csvname)
            t0 = time.monotonic()
            code, out = bench_pids.run_recorded(
                [GFORTH, str(EXP / "forth/profile-driver.fs")],
                env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=900,
                task=f"r003g1-prof-{name}")
            wall = time.monotonic() - t0
            logp = PDIR / f"{name}.log"
            logp.write_text(out)
            ok = code == 0 and ("DONE live_bufs=0 live_grps=0" in out or "DONE live_bufs=0  live_grps=0" in out)
            results[name] = {"ok": ok, "exit_code": code, "wall_s": round(wall, 3),
                             "log": str(logp.relative_to(EXP)), "csv": csvname,
                             "label": label, "backend": backend, "graph": graph,
                             "model": ids}
            print(f"{name}: ok={ok} code={code} wall={wall:.1f}s", flush=True)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    if only is not None:
        prevp = EV / "whole-engine-profile-runs.json"
        if prevp.exists():
            prev = json.loads(prevp.read_text())
            merged = dict(prev.get("cases", {}))
            merged.update(results)
            results = merged
    doc = {
        "description": "Whole-engine profile sessions (diagnostic profile bridge; non-wrapping timeline + CPU stage timers + host-only kernel dispatch counters)",
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
        "cases": results,
        "all_ok": all(v["ok"] for v in results.values()),
        "no_owned_remain": bool(no_owned),
    }
    (EV / "whole-engine-profile-runs.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"PROFILE_RUNS all_ok={doc['all_ok']} no_owned={no_owned}")
    return 0 if doc["all_ok"] and no_owned else 1


if __name__ == "__main__":
    raise SystemExit(main())
