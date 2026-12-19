#!/usr/bin/env python3
"""Bounded Qwen3.5-0.8B whole-model comparison for R003.B/C."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build/tmp/r003bc/pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))
spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

PROMPTS = {
    "short": "The capital of France is",
    # Long enough to make the configured batch-8 prefill path relevant while
    # keeping portable CPU's two full generations bounded.
    "long": "CPU and GPU have different execution costs. " * 2,
}


def parse_measurements(output: str) -> list[dict]:
    rows = []
    for match in re.finditer(r"R003_MEASURE([^\n]*)", output):
        fields = {}
        for key, value in re.findall(r"([A-Za-z_]+)=([^\s]+)", match.group(1)):
            fields[key] = int(value) if re.fullmatch(r"-?[0-9]+", value) else value
        rows.append(fields)
    return rows


def host_snapshot() -> str:
    pieces = []
    for command in (["memory_pressure"], ["sysctl", "vm.swapusage"],
                    ["ps", "-axo", "pid,rss,comm,args"]):
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        lines = result.stdout.splitlines()
        if command[0] == "ps":
            lines = [line for line in lines if any(term in line for term in
                     ("llama-server", "ollama", "gforth", "run-server"))]
        pieces.append("$ " + " ".join(command) + "\n" + "\n".join(lines))
    return "\n\n".join(pieces) + "\n"


def run_case(backend: str, prompt_name: str, *, configuration: str | None = None,
             r002: bool = False) -> dict:
    configuration = configuration or backend
    runs = 3 if prompt_name == "short" else 2
    env = os.environ.copy()
    env.update({
        "XDG_CACHE_HOME": str(ROOT / "build/tmp/r003bc/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_WORKERS": "8", "FORTHBRAIN_BATCH_SIZE": "8",
        "R003_BACKEND": backend, "R003_MAX_NEW": "2",
        "R003_RUNS": str(runs), "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy", "R003_PROMPT": PROMPTS[prompt_name],
        "R003_LOGITS": "",
        "R003_NATIVE_ELEM": "0" if backend == "portable" else "1",
        "R003_NATIVE_R002": "1" if r002 else "0",
    })
    command = ["/usr/bin/time", "-l", GFORTH,
               str(EXP / "forth/inference-probe.fs")]
    started = time.monotonic()
    code, output = bench_pids.run_recorded(
        command, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=900, task=f"r003bc-perf-{configuration}-{prompt_name}")
    wall_ms = (time.monotonic() - started) * 1000
    path = EVIDENCE / f"perf-{configuration}-{prompt_name}.log"
    path.write_text(f"# backend={configuration} engine_backend={backend} prompt={prompt_name} runs={runs}\n"
                    f"# command={json.dumps(command)}\n# model={MODEL}\n"
                    f"# prompt_text={json.dumps(PROMPTS[prompt_name])}\n" + output)
    if code != 0 or "R003_INFERENCE_OK" not in output:
        raise RuntimeError(f"{configuration}/{prompt_name} failed; see {path}")
    rows = parse_measurements(output)
    if len(rows) != runs:
        raise RuntimeError(f"{backend}/{prompt_name}: parsed {len(rows)} rows, expected {runs}")
    startup = re.search(r"R003_STARTUP_US=([0-9]+)", output)
    rss = re.search(r"([0-9]+)\s+maximum resident set size", output)
    warm = rows[1:]
    derived = {}
    for field in ("prompt_tokens", "generated", "prefill_us", "decode_us",
                  "ttft_us", "total_us", "batch"):
        derived[f"warm_{field}_median"] = statistics.median(row[field] for row in warm)
    derived["warm_prompt_tps_median"] = statistics.median(
        row["prompt_tokens"] * 1_000_000 / row["prefill_us"] for row in warm)
    derived["warm_committed_decode_tps_median"] = statistics.median(
        (row["generated"] - 1) * 1_000_000 / row["decode_us"]
        if row["generated"] > 1 and row["decode_us"] > 0 else 0.0 for row in warm)
    gpu_deltas = []
    for index in range(1, len(rows)):
        gpu_deltas.append({field: rows[index][field] - rows[index - 1][field]
                           for field in ("gpu_calls", "gpu_exec_us", "gpu_command_us",
                                         "gpu_submit_us", "gpu_wait_us")})
    for field in ("gpu_calls", "gpu_exec_us", "gpu_command_us",
                  "gpu_submit_us", "gpu_wait_us"):
        derived[f"warm_{field}_delta_median"] = statistics.median(
            delta[field] for delta in gpu_deltas)
    return {
        "backend": configuration, "engine_backend": backend,
        "prompt": prompt_name, "runs": runs,
        "native_elementwise": backend != "portable", "native_r002": r002, "workers": 8,
        "configured_batch": 8, "context": 512, "max_new": 2,
        "sampling": "greedy", "model": MODEL,
        "cold_load_us": int(startup.group(1)) if startup else None,
        "whole_process_wall_ms": wall_ms,
        "whole_process_peak_rss_bytes": int(rss.group(1)) if rss else None,
        "memory_metric": "macOS /usr/bin/time -l whole-process maximum resident set size, including all runs and mappings",
        "raw_measurements": rows, "warm_gpu_deltas": gpu_deltas,
        "derived": derived, "log": str(path.relative_to(EXP)),
    }


def run_native_r002_only() -> int:
    """Resume with the faster existing native R002 configuration only."""
    result_path = EVIDENCE / "model-performance.json"
    result = json.loads(result_path.read_text())
    for case in result["cases"]:
        output = (EXP / case["log"]).read_text()
        rss = re.search(r"([0-9]+)\s+maximum resident set size", output)
        case["whole_process_peak_rss_bytes"] = int(rss.group(1)) if rss else None
    result["cases"] = [case for case in result["cases"]
                       if case["backend"] != "native-r002"]
    for prompt_name in ("short", "long"):
        print(f"running native-r002/{prompt_name}", flush=True)
        case = run_case("native", prompt_name,
                        configuration="native-r002", r002=True)
        result["cases"].append(case)
        print(f"completed native-r002/{prompt_name}: {case['derived']}", flush=True)
    if not bench_pids.verify_no_owned(PID_DIR):
        raise RuntimeError("owned native R002 benchmark remains alive")
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return 0


def main() -> int:
    if "--native-r002-only" in sys.argv:
        return run_native_r002_only()
    EVIDENCE.mkdir(exist_ok=True)
    (EVIDENCE / "host-resources-before-model-bench.txt").write_text(host_snapshot())
    cases = []
    for prompt_name in ("short", "long"):
        for backend in ("portable", "native", "metal"):
            print(f"running {backend}/{prompt_name}", flush=True)
            case = run_case(backend, prompt_name)
            cases.append(case)
            print(f"completed {backend}/{prompt_name}: {case['derived']}", flush=True)
    (EVIDENCE / "host-resources-after-model-bench.txt").write_text(host_snapshot())
    if not bench_pids.verify_no_owned(PID_DIR):
        raise RuntimeError("owned model benchmark remains alive")
    result = {"ok": True, "timing_method": "cold load is engine-internal select+load; warm medians exclude run 0; GPU deltas subtract cumulative previous run; execution overlaps wait",
              "cases": cases}
    (EVIDENCE / "model-performance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"whole-model benchmark PASS: {len(cases)} configurations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
