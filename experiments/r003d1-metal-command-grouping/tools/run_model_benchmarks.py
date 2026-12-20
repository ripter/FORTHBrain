#!/usr/bin/env python3
"""Alternating whole-model benchmark comparing native-R002, metal-sync, and metal-grouped."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
PID_DIR = ROOT / "build/tmp/r003d1/pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)

PROMPTS = {
    "short17": "CPU and GPU have different execution costs. CPU and GPU have different execution costs. ",
    "medium55": (
        "In Forth, the programmer controls memory layout, stack discipline, and scheduling "
        "explicitly without hidden runtime abstractions. When pairing a Forth CPU controller "
        "with a Metal GPU backend, reducing synchronization boundaries allows independent "
        "projections to execute together in a single command buffer while keeping numerical "
        "contracts unchanged."
    ),
}

CONFIGS = [
    ("native-r002", "native", "", True),
    ("metal-sync", "metal", "sync", False),
    ("metal-grouped", "metal", "grouped", False),
]


def host_snapshot() -> str:
    pieces = []
    for cmd in (["date", "-u"], ["sysctl", "vm.swapusage"], ["vm_stat"],
                ["ps", "-axo", "pid,rss,comm,args"]):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        lines = p.stdout.splitlines()
        if cmd[0] == "vm_stat":
            lines = lines[:15]
        if cmd[0] == "ps":
            lines = [ln for ln in lines if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth", "mlx"))]
        pieces.append("$ " + " ".join(cmd) + "\n" + "\n".join(lines))
    return "\n\n".join(pieces) + "\n"


def run_one(prompt_name: str, cfg_name: str, backend: str, mode: str, r002: bool,
            rep: int, max_new: int, runs_per_proc: int) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(ROOT / "build/tmp/r003d1"),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": "8",
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_MAX_NEW": str(max_new),
        "R003_RUNS": str(runs_per_proc),
        "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy",
        "R003_PROMPT": PROMPTS[prompt_name],
        "R003_LOGIT_DIR": "",
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "1" if r002 else "0",
    })
    cmd = ["/usr/bin/time", "-l", GFORTH, str(EXP / "forth/inference-probe.fs")]
    t0 = time.monotonic()
    code, output = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=300, task=f"r003d1-bench-{cfg_name}-{prompt_name}-r{rep}",
    )
    wall_ms = (time.monotonic() - t0) * 1000.0
    if code != 0 or "R003_INFERENCE_OK" not in output:
        raise RuntimeError(f"bench {cfg_name}/{prompt_name}/r{rep} failed rc={code}:\n{output[-2000:]}")
    log_path = EVIDENCE / f"bench-{prompt_name}-{cfg_name}-r{rep}.log"
    log_path.write_text(
        f"# config={cfg_name} backend={backend} mode={mode} r002={int(r002)} "
        f"prompt={prompt_name} rep={rep} max_new={max_new} runs={runs_per_proc} "
        f"wall_ms={wall_ms:.3f}\n"
        f"# cmd={json.dumps(cmd)}\n# model={MODEL}\n"
        f"# prompt_text={json.dumps(PROMPTS[prompt_name])}\n" + output
    )
    return {"config": cfg_name, "prompt": prompt_name, "rep": rep, "log": str(log_path.relative_to(EXP)), "wall_ms": wall_ms}


def main() -> int:
    quick = "--quick" in sys.argv
    reps = 1 if quick else 3
    max_new = 4 if quick else 16
    runs_per_proc = 2  # run 0 = cold/warmup inside process; run 1 = warm measured
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)

    if not quick:
        (EVIDENCE / "host-resources-before-bench.txt").write_text(host_snapshot())

    entries = []
    for prompt_name in ("short17", "medium55"):
        for rep in range(reps):
            # Rotate config order each repetition to balance drift/thermal bias.
            order = CONFIGS[rep % len(CONFIGS):] + CONFIGS[:rep % len(CONFIGS)]
            for cfg_name, backend, mode, r002 in order:
                print(f"running {prompt_name} rep={rep} {cfg_name} (max_new={max_new})", flush=True)
                entries.append(run_one(prompt_name, cfg_name, backend, mode, r002, rep, max_new, runs_per_proc))

    if not quick:
        (EVIDENCE / "host-resources-after-bench.txt").write_text(host_snapshot())
    assert bench_pids.verify_no_owned(PID_DIR), "owned benchmark process remains alive"

    manifest = {
        "ok": True,
        "quick": quick,
        "model": MODEL,
        "reps": reps,
        "max_new": max_new,
        "runs_per_process": runs_per_proc,
        "prompts": PROMPTS,
        "entries": entries,
    }
    if not quick:
        (EVIDENCE / "bench-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"benchmarks complete: {len(entries)} invocations", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
