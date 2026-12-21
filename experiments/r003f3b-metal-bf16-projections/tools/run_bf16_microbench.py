#!/usr/bin/env python3
"""Run R003.F.3B BF16 real-tensor microbenchmarks and parse structured JSON."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
PID_DIR = TMP / "pids"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def parse_rows(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("BF16BENCH "):
            continue
        kv = {}
        for tok in line[len("BF16BENCH "):].split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            if k in ("tensor", "kernel"):
                kv[k] = v
            elif k in ("max_abs", "max_rel"):
                kv[k] = float(v)
            else:
                try:
                    kv[k] = int(v)
                except ValueError:
                    kv[k] = v
        B, M, K = kv["B"], kv["M"], kv["K"]
        w_bytes = M * K * 2
        flops = 2 * B * M * K
        gpu_s = kv["gpu_us"] / 1e6 if kv.get("gpu_us", 0) > 0 else 0.0
        e2e_s = kv["e2e_us"] / 1e6 if kv.get("e2e_us", 0) > 0 else 0.0
        kv["weight_bytes"] = w_bytes
        kv["flops"] = flops
        kv["gpu_ms"] = round(kv["gpu_us"] / 1000.0, 4)
        kv["e2e_ms"] = round(kv["e2e_us"] / 1000.0, 4)
        kv["sync_wait_ms"] = round(kv["wait_us"] / 1000.0, 4)
        kv["submit_ms"] = round((kv["enc_us"] + kv["com_us"]) / 1000.0, 4)
        kv["bw_gbs_gpu"] = round(w_bytes / 1e9 / gpu_s, 3) if gpu_s > 0 else 0.0
        kv["bw_gbs_e2e"] = round(w_bytes / 1e9 / e2e_s, 3) if e2e_s > 0 else 0.0
        kv["gflops_gpu"] = round(flops / 1e9 / gpu_s, 3) if gpu_s > 0 else 0.0
        kv["gflops_e2e"] = round(flops / 1e9 / e2e_s, 3) if e2e_s > 0 else 0.0
        rows.append(kv)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["all", "qkv", "output", "quick"])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    TMP.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "KB_MODEL": MODEL,
        "KB_MODE": args.mode,
        "KB_REPS": str(args.reps),
        "KB_WARMUP": str(args.warmup),
        "KB_WORKERS": str(args.workers),
    })

    script = EXP / "forth/bf16-research-bench.fs"
    code, out = bench_pids.run_recorded(
        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=900, task=f"r003f3b-microbench-{args.mode}",
    )
    log_path = EVIDENCE / "microbench-bf16.log"
    json_path = EVIDENCE / "microbench-bf16.json"
    log_path.write_text(out)
    rows = parse_rows(out)

    done_line = next((ln for ln in out.splitlines() if ln.startswith("BF16BENCH_DONE ")), "")
    summary = {
        "mode": args.mode,
        "reps": args.reps,
        "warmup": args.warmup,
        "workers": args.workers,
        "exit_code": code,
        "done_line": done_line,
        "bandwidth_convention": "logical single-pass weight bandwidth: (M * K * 2 bytes) / 1e9 / seconds (excludes repeated DRAM reads and activation traffic)",
        "flops_convention": "2 * B * M * K / 1e9 / seconds",
        "rows": rows,
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    track_a = [r for r in rows if r["track"] == 1]
    track_a_fail = [r for r in track_a if r["exact"] != 1]
    print(f"exit={code} rows={len(rows)} track_a={len(track_a)} track_a_fail={len(track_a_fail)} {done_line}")
    if track_a_fail:
        print("TRACK A FAILURES:")
        for r in track_a_fail[:10]:
            print(f"  {r['tensor']} B={r['B']} {r['kernel']}: diff_elems={r['diff_elems']} max_abs={r['max_abs']}")
    if code != 0 or not done_line:
        print("TAIL OF OUTPUT:\n" + out[-1500:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
