#!/usr/bin/env python3
"""R003.G.1 — Build diagnostic profile bridge and run profiling invariance checks."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g1"
PID_DIR = TMP / "pids"
PROFILE_LIBDIR = TMP / "lib"
PROFILE_CACHE = TMP / "profile-cache"
PROFILE_CACHE = TMP / "profile-cache"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_kv(line: str, prefix: str) -> dict:
    out = {}
    idx = line.find(prefix)
    if idx < 0:
        return out
    for tok in line[idx + len(prefix):].strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    build = subprocess.run([sys.executable, str(EXP / "tools/build_profile_bridge.py")],
                           capture_output=True, text=True, cwd=ROOT)
    (EV / "profile-bridge-build.log").write_text(build.stdout + build.stderr)
    if build.returncode != 0:
        print(build.stdout + build.stderr)
        return 1
    PROFILE_CACHE.mkdir(parents=True, exist_ok=True)
    env_cc = os.environ.copy()
    env_cc.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(PROFILE_CACHE),
                   "FORTHBRAIN_GFORTH": GFORTH})
    subprocess.run(["sh", str(ROOT / "tools/cli/ensure-gforth-libcc.sh")], env=env_cc, cwd=ROOT, check=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g1-prof-invariance")
    tracker.record_own()
    cases = [
        ("27b_g4", MODEL_27B, 10, 4, 40, 4),
        ("27b_g2", MODEL_27B, 10, 2, 40, 4),
        ("08b_g4", MODEL_08B, 8, 4, 40, 4),
        ("08b_g2", MODEL_08B, 8, 2, 40, 4),
    ]
    results = {}
    try:
        for tag, model, workers, graph, pn, mn in cases:
            env = os.environ.copy()
            env.update({
                "TMPDIR": str(TMP),
                "XDG_CACHE_HOME": str(PROFILE_CACHE),
                "FORTHBRAIN_LIBDIR": str(PROFILE_LIBDIR),
                "PV_MODEL": model,
                "PV_WORKERS": str(workers),
                "PV_GRAPH": str(graph),
                "PV_PROMPT_N": str(pn),
                "PV_MAX_NEW": str(mn),
                "PV_PROMPT_FILE": str(TMP / "bench-prompts" / f"{'27b' if tag.startswith('27b') else '08b'}-w3_short.ids"),
            })
            code, out = bench_pids.run_recorded(
                [GFORTH, str(EXP / "forth/verify-profiling-invariance.fs")],
                env=env, cwd=ROOT, pid_dir=PID_DIR,
                timeout=600, task=f"r003g1-prof-inv-{tag}")
            logp = EV / f"profile-invariance-{tag}.log"
            logp.write_text(out)
            line = next((ln for ln in out.splitlines() if ln.startswith("PROF_VERIFY_PASS")), "")
            kv = parse_kv(line, "PROF_VERIFY_PASS")
            ok = code == 0 and bool(kv) and out.count("FAIL:") == 0
            results[tag] = {"ok": ok, "exit_code": code, "log_file": logp.name,
                            "fields": kv, "pass_line": line}
            print(f"{tag}: ok={ok} code={code} "
                  f"logit_diffs={kv.get('logit_diffs')} cmd_bufs={kv.get('cmd_bufs')} "
                  f"dispatches={kv.get('dispatches')} wall_off={kv.get('wall_off_us')} "
                  f"wall_on={kv.get('wall_on_us')}", flush=True)
    finally:
        tracker.remove_own()
    no_owned = bench_pids.verify_no_owned(PID_DIR)
    doc = {
        "description": "Profiling OFF vs ON (timeline + CPU stage timers + per-kernel host counters) invariance on complete models",
        "profile_bridge_build_log": "profile-bridge-build.log",
        "cases": results,
        "all_ok": all(v["ok"] for v in results.values()),
        "no_owned_remain": bool(no_owned),
    }
    (EV / "profiling-invariance.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"PROFILING_INVARIANCE all_ok={doc['all_ok']} no_owned={no_owned}")
    return 0 if doc["all_ok"] and no_owned else 1


if __name__ == "__main__":
    raise SystemExit(main())
