#!/usr/bin/env python3
"""R002.B — sequential benchmark-round orchestrator.

Runs one timed process at a time (R002.S / 009I.4A methodology), captures the
raw output of every step under evidence/, and records a machine-readable step
manifest (command, environment, exit status, wall time, load average before and
after). Failures are recorded, never discarded, and the run continues.

No production file is modified. Compilation products and logs live under the
ignored build/ tree; only this tool, the new decode tool, and the captured
evidence are archived.

Usage:
  run_round.py                 run every step not yet recorded
  run_round.py --only NAME     run a single step (repeatable)
  run_round.py --force         re-run steps that already have a recorded result
  run_round.py --list          print the step plan and exit
  run_round.py --group GROUP   run one group (gates|hardware|kernels|model|reference)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002b-benchmark-round"
EVIDENCE = EXP / "evidence"
BUILD = ROOT / "build/r002b"
MANIFEST = EVIDENCE / "steps.jsonl"

GFORTH = "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"
M08 = "/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
M27 = "/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"

R002S_TOOLS = ROOT / "experiments/r002s-m3-max-optimization-spike/tools"
I4A_TOOLS = ROOT / "experiments/009i4a-performance-characterization/tools"
I4D_TOOLS = ROOT / "experiments/009i4d-batched-prefill/tools"
R002P_TOOLS = ROOT / "experiments/r002p-hardware-research-preparation/tools"
I4A_BUILD = ROOT / "build/009i4a"
PINNED_BIN = ROOT / "build/pinned-llama-build/bin"
GGML_SRC = ROOT / "build/pinned-ggml-source"

BASE_ENV = {
    "PATH": f"/Users/<user>/local/gforth-1.0.2/bin:/opt/homebrew/bin:/usr/bin:/bin",
    "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    "XDG_CACHE_HOME": str(ROOT / "build/gforth-cache-009"),
    "OPENBLAS_NUM_THREADS": "1",
    "TERM": "dumb",
    "PYTHONDONTWRITEBYTECODE": "1",
}

SWEEP_WORKERS = (1, 2, 4, 6, 8, 10, 12, 16)
ISO_27B_WORKERS = (1, 4, 8, 10, 12, 16)


def step(name, argv, *, group, timeout, env=None, timed=True):
    return {
        "name": name,
        "group": group,
        "argv": [str(a) for a in argv],
        "env": env or {},
        "timeout": timeout,
        "timed": timed,
    }


def plan() -> list[dict]:
    steps: list[dict] = []

    # ---- build (not timed) -------------------------------------------------
    for name, src, out in (
        ("build-insn-probe", R002S_TOOLS / "insn_probe.c", BUILD / "insn_probe"),
        ("build-insn-bench", R002S_TOOLS / "insn_bench.c", BUILD / "insn_bench"),
        ("build-dram-bw", I4A_TOOLS / "dram-bw-ref.c", BUILD / "dram-bw-ref"),
    ):
        steps.append(step(
            name,
            ["clang", "-O2", "-march=armv8.6-a+dotprod+i8mm+bf16+fp16", str(src), "-o", str(out)],
            group="build", timeout=300, timed=False,
        ))
    steps.append(step(
        "build-llama-bench",
        [
            "clang", "-O2", "-arch", "arm64",
            f"-I{GGML_SRC}/include", f"-I{GGML_SRC}/ggml/include",
            str(I4A_TOOLS / "llama-bench-all.c"),
            f"-L{PINNED_BIN}", "-lllama", "-lggml", "-lggml-base",
            f"-Wl,-rpath,{PINNED_BIN}",
            "-o", str(BUILD / "llama-bench-all"),
        ],
        group="build", timeout=600, timed=False,
    ))

    # ---- stability gates ---------------------------------------------------
    steps.append(step(
        "gate-fullstack-identity-probe",
        [GFORTH, str(R002S_TOOLS / "stability-probe.fs")],
        group="gates", timeout=1200,
    ))
    for tag in ("a", "b"):
        steps.append(step(
            f"gate-27b-1w-vs-10w-identity-{tag}",
            [
                "python3", "-m", "unittest", "-v",
                "tests.test_performance_009i4a.TestPerformance009I4A."
                "test_04_target_27b_scratch_and_1w_vs_10w_bit_identity",
            ],
            group="gates", timeout=1200,
        ))

    # ---- hardware ---------------------------------------------------------
    steps.append(step("hw-insn-probe", [str(BUILD / "insn_probe")],
                      group="hardware", timeout=300))
    steps.append(step("hw-insn-bench", [str(BUILD / "insn_bench")],
                      group="hardware", timeout=900))
    steps.append(step("hw-dram-read-bw", [str(BUILD / "dram-bw-ref")],
                      group="hardware", timeout=1200))

    # ---- isolated kernels -------------------------------------------------
    steps.append(step(
        "kern-small-08b-real-tensors",
        [GFORTH, str(R002S_TOOLS / "bench-kernels-small.fs")],
        group="kernels", timeout=1800,
    ))
    for nw in SWEEP_WORKERS:
        steps.append(step(
            f"kern-iso-08b-nw{nw}",
            [GFORTH, str(I4A_BUILD / "bench-isolated-scaling.fs")],
            group="kernels", timeout=1800,
            env={"FB_EXP_27B": "0", "FB_WORKERS": str(nw)},
        ))
    for nw in ISO_27B_WORKERS:
        steps.append(step(
            f"kern-iso-27b-nw{nw}",
            [GFORTH, str(I4A_BUILD / "bench-isolated-scaling.fs")],
            group="kernels", timeout=2400,
            env={"FB_EXP_27B": "1", "FB_WORKERS": str(nw)},
        ))
    steps.append(step(
        "kern-batched-gemm-vs-gemv-sweep",
        [GFORTH, str(I4D_TOOLS / "bench-kernels-009i4d.fs")],
        group="kernels", timeout=2400,
    ))
    steps.append(step(
        "kern-r002p-harness-selfcheck",
        [GFORTH, str(R002P_TOOLS / "r002p-harness.fs")],
        group="kernels", timeout=1800,
        env={"FB_R002P_GATE": "byte"},
    ))
    # R002.P claim re-verification: the harness must reject deliberately
    # incorrect candidates and must pass the incumbent under the oracle gate.
    wrong = str(R002P_TOOLS / "r002p-wrong-candidates.fs")
    steps.append(step(
        "kern-r002p-wrong-offset-rejected",
        [GFORTH, str(R002P_TOOLS / "r002p-harness.fs")],
        group="kernels", timeout=1800,
        env={"FB_R002P_KERNEL_FILE": wrong, "FB_R002P_REF": "bf16.fused2",
             "FB_R002P_CANDIDATE": "wrong.bf16.offset", "FB_R002P_GATE": "byte"},
    ))
    steps.append(step(
        "kern-r002p-wrong-f32acc-rejected",
        [GFORTH, str(R002P_TOOLS / "r002p-harness.fs")],
        group="kernels", timeout=1800,
        env={"FB_R002P_KERNEL_FILE": wrong, "FB_R002P_REF": "bf16.fused2",
             "FB_R002P_CANDIDATE": "wrong.bf16.f32acc", "FB_R002P_GATE": "byte"},
    ))
    steps.append(step(
        "kern-r002p-oracle-incumbent",
        [GFORTH, str(R002P_TOOLS / "r002p-harness.fs")],
        group="kernels", timeout=1800,
        env={"FB_R002P_REF": "bf16.portable", "FB_R002P_CANDIDATE": "bf16.fused2",
             "FB_R002P_GATE": "oracle"},
    ))
    steps.append(step(
        "kern-r002p-oracle-wrong-rejected",
        [GFORTH, str(R002P_TOOLS / "r002p-harness.fs")],
        group="kernels", timeout=1800,
        env={"FB_R002P_KERNEL_FILE": wrong, "FB_R002P_REF": "bf16.portable",
             "FB_R002P_CANDIDATE": "wrong.bf16.f32acc", "FB_R002P_GATE": "oracle"},
    ))

    # ---- complete model ---------------------------------------------------
    steps.append(step(
        "model-08b-decode-8w",
        [GFORTH, str(R002S_TOOLS / "bench-08b-decode.fs")],
        group="model", timeout=1800,
    ))
    steps.append(step(
        "model-27b-decode-10w",
        [GFORTH, str(R002S_TOOLS / "bench-27b-decode.fs")],
        group="model", timeout=3600,
    ))
    for backend in ("portable", "native"):
        steps.append(step(
            f"model-08b-{backend}-1w",
            [GFORTH, str(EXP / "tools/bench-08b-mode-decode.fs")],
            group="model", timeout=3600,
            env={"FB_BENCH_BACKEND": backend, "FB_BENCH_WORKERS": "1",
                 "FB_BENCH_BATCH": "1", "FB_BENCH_MAXNEW": "6", "FB_BENCH_PASSES": "3"},
        ))
    for nw in SWEEP_WORKERS:
        steps.append(step(
            f"model-sweep-08b-nw{nw}",
            [GFORTH, str(I4A_BUILD / "bench-workloads.fs")],
            group="model", timeout=2400,
            # Match the 009I.4A "after optimizations" scaling table exactly:
            # spin 30000 and cap 128 for both models.
            env={"FB_EXP_27B": "0", "FB_WORKERS": str(nw), "FB_CAP": "128",
                 "FB_MODE": "0", "FB_REPS": "3", "FB_SPIN": "30000"},
        ))
    for nw in SWEEP_WORKERS:
        steps.append(step(
            f"model-sweep-27b-nw{nw}",
            [GFORTH, str(I4A_BUILD / "bench-workloads.fs")],
            group="model", timeout=3600,
            env={"FB_EXP_27B": "1", "FB_WORKERS": str(nw), "FB_CAP": "128",
                 "FB_MODE": "0", "FB_REPS": "3", "FB_SPIN": "30000"},
        ))

    # ---- independent competitor ------------------------------------------
    steps.append(step(
        "ref-llama-08b-nt1-nt8",
        [str(BUILD / "llama-bench-all"), M08, "320", "1", "0", "1", "8"],
        group="reference", timeout=2400,
    ))
    steps.append(step(
        "ref-llama-27b-nt10-nt12",
        [str(BUILD / "llama-bench-all"), M27, "128", "1", "0", "10", "12"],
        group="reference", timeout=3600,
    ))

    return steps


def loadavg() -> list[float]:
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return []


def recorded() -> set[str]:
    if not MANIFEST.is_file():
        return set()
    names = set()
    for line in MANIFEST.read_text().splitlines():
        if not line.strip():
            continue
        try:
            names.add(json.loads(line)["name"])
        except (json.JSONDecodeError, KeyError):
            continue
    return names


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    steps = plan()
    if args.list:
        for s in steps:
            print(f"{s['group']:<10} {s['name']:<38} {shlex.join(s['argv'])}"
                  + (f"  env={s['env']}" if s["env"] else ""))
        return 0

    selected = steps
    if args.only:
        wanted = set(args.only)
        selected = [s for s in steps if s["name"] in wanted]
        missing = wanted - {s["name"] for s in selected}
        if missing:
            print(f"unknown steps: {sorted(missing)}", file=sys.stderr)
            return 2
    if args.group:
        groups = set(args.group)
        selected = [s for s in selected if s["group"] in groups]

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    done = set() if args.force else recorded()

    failures = 0
    for s in selected:
        if s["name"] in done:
            print(f"[skip] {s['name']} (already recorded)", flush=True)
            continue
        env = dict(os.environ)
        env.update(BASE_ENV)
        env.update(s["env"])
        log = EVIDENCE / f"{s['name']}.log"
        before = loadavg()
        started = time.time()
        start_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        print(f"[run ] {s['name']} (timeout {s['timeout']} s)", flush=True)
        timed_out = False
        try:
            with open(log, "w") as handle:
                proc = subprocess.run(
                    s["argv"], cwd=ROOT, env=env, stdout=handle,
                    stderr=subprocess.STDOUT, timeout=s["timeout"],
                )
                rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -9
            timed_out = True
            with open(log, "a") as handle:
                handle.write(f"\nR002B_ORCHESTRATOR timeout after {s['timeout']} s\n")
        wall = time.time() - started
        after = loadavg()
        record = {
            "name": s["name"],
            "group": s["group"],
            "argv": s["argv"],
            "env_overrides": s["env"],
            "timed": s["timed"],
            "timeout_s": s["timeout"],
            "exit_status": rc,
            "timed_out": timed_out,
            "wall_seconds": round(wall, 3),
            "start": start_iso,
            "end": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "loadavg_before": before,
            "loadavg_after": after,
            "log": str(log.relative_to(ROOT)),
        }
        with open(MANIFEST, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        status = "ok" if rc == 0 else f"FAILED rc={rc}"
        if rc != 0:
            failures += 1
        print(f"[done] {s['name']} {status} wall={wall:.1f}s load={before}->{after}",
              flush=True)

    print(f"steps run: {len(selected)}; failures: {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
