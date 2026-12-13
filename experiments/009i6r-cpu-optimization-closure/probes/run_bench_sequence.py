#!/usr/bin/env python3
"""009I.6.R — sequential bounded benchmark / regression driver.

Runs the independent verification steps strictly one after another (never two
CPU-heavy processes at once), records host state before and after each step,
records ownership of every child process through tools/bench-pids.py, and
verifies that no owned process survives a step.

Usage: python3 build/tmp/009i6r/scripts/run_bench_sequence.py [step ...]
Steps: small-bench server-bench qwen27b llama-repack0 focused
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = next((c for c in Path(__file__).resolve().parents if (c / "forthbrain.fs").exists()), Path.cwd())
TMP = ROOT / "build/tmp/009i6r"
LOGS = TMP / "logs"
PIDS = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
M08B = "/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
M27B = "/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
OWNER_SERVER_PID = 2062

_bp = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(_bp)
_bp.loader.exec_module(bench_pids)

BASE_ENV = {
    "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    "XDG_CACHE_HOME": str(TMP / "gforth-cache"),
    "OPENBLAS_NUM_THREADS": "1",
    "TERM": "xterm-256color",
}


def host_state(label: str) -> None:
    subprocess.run(["sh", str(TMP / "scripts/host_state.sh"), label],
                   stdout=open(LOGS / f"host-state-{label}.txt", "w"), stderr=subprocess.STDOUT, cwd=ROOT)


def memory_gate() -> dict:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
    free_pct = int(m.group(1)) if m else -1
    ps = subprocess.run(["ps", "-o", "pcpu=,rss=", "-p", str(OWNER_SERVER_PID)], capture_output=True, text=True).stdout.split()
    owner_cpu = float(ps[0]) if ps else -1.0
    owner_rss_gb = int(ps[1]) / 1e9 if len(ps) > 1 else -1.0
    ok = free_pct >= 35 and owner_cpu < 5.0
    return {"free_pct": free_pct, "owner_cpu": owner_cpu, "owner_rss_gb": round(owner_rss_gb, 2), "ok": ok}


def run_step(name: str, cmd: list[str], timeout_s: int, env_extra: dict | None = None, gate: bool = False) -> dict:
    rec: dict = {"step": name, "cmd": cmd, "timeout_s": timeout_s}
    if gate:
        g = memory_gate()
        rec["memory_gate"] = g
        if not g["ok"]:
            rec["status"] = "DEFERRED_HOST_GATE"
            print(f"[{name}] DEFERRED by host gate: {g}", flush=True)
            return rec
    host_state(f"{name}-pre")
    env = os.environ.copy()
    env.update(BASE_ENV)
    if env_extra:
        env.update(env_extra)
    log = LOGS / f"{name}.log"
    tracker = bench_pids.OwnedProcessTracker(PIDS)
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        tracker.record_child(proc.pid, task=f"009i6r-{name}")
        try:
            rc = proc.wait(timeout=timeout_s)
            rec["status"] = "OK" if rc == 0 else f"RC_{rc}"
        except subprocess.TimeoutExpired:
            rec["status"] = "TIMEOUT"
            tracker.cleanup_owned(kill=True)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        finally:
            tracker.cleanup_owned(kill=True)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["log"] = str(log.relative_to(ROOT))
    rec["owned_none_running"] = tracker.verify_none_running()
    host_state(f"{name}-post")
    print(f"[{name}] {rec['status']} secs={rec['seconds']} owned_none_running={rec['owned_none_running']}", flush=True)
    return rec


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    PIDS.mkdir(parents=True, exist_ok=True)
    steps = sys.argv[1:] or ["small-bench", "server-bench", "qwen27b", "llama-repack0", "focused"]
    results = []
    for step in steps:
        if step == "small-bench":
            results.append(run_step("small-model-bench-009i6r",
                                    [GFORTH, str(ROOT / "experiments/009i6-native-elementwise/probes/009i6-model-bench.fs")],
                                    1200))
        elif step == "server-bench":
            results.append(run_step("server-bench-009i6r",
                                    [sys.executable, str(ROOT / "experiments/009i6r-cpu-optimization-closure/probes/009i6r_server_bench.py")],
                                    1200, {"TERM": "dumb"}))
        elif step == "qwen27b":
            results.append(run_step("qwen27b-qualification-009i6r",
                                    [GFORTH, str(ROOT / "experiments/009i6r-cpu-optimization-closure/probes/009i6r-qwen27b-qualification.fs")],
                                    2700, {"FB27B_CAP": "4096", "FB27B_REPS": "3", "FB27B_PATH": M27B}, gate=True))
        elif step == "qwen27b-reps5":
            results.append(run_step("qwen27b-qualification-reps5-009i6r",
                                    [GFORTH, str(ROOT / "experiments/009i6r-cpu-optimization-closure/probes/009i6r-qwen27b-qualification.fs")],
                                    3600, {"FB27B_CAP": "4096", "FB27B_REPS": "5", "FB27B_PATH": M27B}, gate=True))
        elif step == "llama-repack0":
            results.append(run_step("llama-pinned-repack0-009i6r",
                                    ["/usr/bin/time", "-l", str(TMP / "bin/llama-bench-all"), M27B, "256", "0", "1", "10"],
                                    1800, gate=True))
        elif step == "llama-repack1":
            results.append(run_step("llama-pinned-repack1-009i6r",
                                    ["/usr/bin/time", "-l", str(TMP / "bin/llama-bench-all"), M27B, "256", "1", "1", "10"],
                                    1800, gate=True))
        elif step == "focused":
            results.append(run_step("focused-regression-009i6r",
                                    [sys.executable, "-m", "unittest", "-v",
                                     "tests.test_009i6_native_elementwise", "tests.test_009i5c_batched_gemm",
                                     "tests.test_009i5b_acceptance", "tests.test_009i5a_acceptance",
                                     "tests.test_server_compat_010c1", "tests.test_dynamic_context_010c2",
                                     "tests.test_terminal_rendering_009i3a1"],
                                    2700))
        else:
            print(f"unknown step {step}", flush=True)
    out = TMP / "data" / "bench-sequence-results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps(prev + results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
