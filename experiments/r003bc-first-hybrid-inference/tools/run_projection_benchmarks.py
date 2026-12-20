#!/usr/bin/env python3
"""Sequential, PID-tracked R003.B/C projection measurements and median summary."""
from __future__ import annotations
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build" / "tmp" / "r003bc" / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
REPEATS = os.environ.get("R003_NEURAL_REPEATS", "5")

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def host_snapshot() -> str:
    commands = [["memory_pressure"], ["sysctl", "vm.swapusage"],
                ["ps", "-axo", "pid,rss,comm,args"]]
    chunks = [f"recorded_unix={int(time.time())}"]
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        lines = result.stdout.splitlines()
        if command[0] == "ps":
            lines = [line for line in lines if any(term in line for term in
                     ("llama-server", "ollama", "gforth", "run-server"))]
        chunks.append("$ " + " ".join(command) + "\n" + "\n".join(lines))
    return "\n\n".join(chunks) + "\n"


def run_one(name: str, kernel: str) -> Path:
    env = os.environ.copy()
    env.update({
        "XDG_CACHE_HOME": str(ROOT / "build/tmp/r003bc/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "R003_NEURAL_REPEATS": REPEATS,
        "R003_NEURAL_MODE": "all",
        "R003_NEURAL_CSV": "1",
        "R003_CPU_WORKERS": "8",
        "R003_METAL_KERNEL": kernel,
    })
    command = [GFORTH, str(EXP / "forth/projection-bench.fs")]
    code, output = bench_pids.run_recorded(
        command, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=900, task=f"r003bc-projection-{name}")
    path = EVIDENCE / f"projection-{name}.log"
    header = ("# Raw projection rows; GPU execution overlaps wait and is not additive.\n"
              f"# kernel={kernel} repeats={REPEATS} cpu_workers=8\n"
              f"# command={json.dumps(command)}\n# model={MODEL}\n")
    path.write_text(header + output)
    if code != 0 or "R003A_NEURAL_OK" not in output:
        raise RuntimeError(f"{name} failed with status {code}; see {path}")
    return path


def rows(path: Path):
    with path.open() as handle:
        for row in csv.reader(line for line in handle if not line.startswith("#")):
            if row and row[0] == "R003NEURAL" and len(row) >= 25:
                yield row


def summarize(paths: dict[str, Path]) -> dict:
    cases = []
    for name, path in paths.items():
        groups = {}
        for row in rows(path):
            key = (name, row[1], int(row[3]), int(row[4]), int(row[5]))
            groups.setdefault(key, []).append(row)
        for (kernel, label, m, k, batch), values in sorted(groups.items()):
            def median(index: int) -> float:
                return statistics.median(float(row[index]) for row in values)
            cases.append({
                "kernel": kernel, "label": label, "M": m, "K": k, "B": batch,
                "repetitions": len(values),
                "native_single_us": median(6), "native_pool8_us": median(7),
                "gpu_encode_ms": median(8), "gpu_commit_ms": median(9),
                "gpu_wait_ms": median(10), "gpu_command_ms": median(11),
                "gpu_execution_ms": median(12), "retrieval_us": median(13),
                "e2e_us": median(14),
                "gpu_max_abs": max(float(row[15]) for row in values),
                "gpu_max_scaled_relative": max(float(row[16]) for row in values),
                "native_max_abs": max(float(row[17]) for row in values),
                "pool_max_abs": max(float(row[19]) for row in values),
                "nonfinite": max(int(row[22]) for row in values),
                "repeat_errors": max(int(row[23]) for row in values),
                "canary_errors": max(int(row[24]) for row in values),
            })
    return {"method": "medians independently recomputed from raw R003NEURAL rows",
            "gpu_timing_note": "execution overlaps wait; command includes encode+commit+blocking wait; E2E adds output retrieval",
            "cases": cases}


def main() -> int:
    EVIDENCE.mkdir(exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "host-resources-before-projection.txt").write_text(host_snapshot())
    paths = {}
    for name, kernel in (("r003a", "q8_0_projection"),
                         ("simd", "q8_0_projection_simd"),
                         ("fused2", "q8_0_projection_fused2")):
        print(f"running {name}: {kernel}", flush=True)
        paths[name] = run_one(name, kernel)
        print(f"completed {name}: {paths[name]}", flush=True)
    summary = summarize(paths)
    (EVIDENCE / "projection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not bench_pids.verify_no_owned(PID_DIR):
        raise RuntimeError("owned benchmark process still running")
    print(f"projection cases={len(summary['cases'])}; all runs passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
