#!/usr/bin/env python3
"""Focused validation suite for R003.D.1 Metal command grouping."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d1"
PID_DIR = TMP / "pids"
CACHE = ROOT / "build/cache"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
results = []


def base_env(libdir: Path | None = None, backend: str = "metal", mode: str = "grouped") -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(CACHE),
        "FORTHBRAIN_LIBDIR": str(libdir or ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_SMOLLM2": str(ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"),
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": "8",
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_MAX_NEW": "4",
        "R003_RUNS": "1",
        "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy",
        "R003_PROMPT": "CPU and GPU have different execution costs. CPU and GPU have different execution costs. ",
        "R003_LOGIT_DIR": "",
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "0",
    })
    return env


def run(name: str, cmd: list[str], *, env: dict[str, str], expected: int = 0,
        markers: tuple[str, ...] = (), timeout: int = 600) -> str:
    code, output = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"r003d1-{name}")
    log = EVIDENCE / f"test-{name}.log"
    log.write_text(f"# cmd={json.dumps(cmd)}\n" + output)
    problems = []
    if code != expected:
        problems.append(f"exit {code}, expected {expected}")
    for m in markers:
        if m not in output:
            problems.append(f"missing marker {m!r}")
    results.append({"name": name, "exit": code, "expected_exit": expected,
                    "ok": not problems, "problems": problems,
                    "log": str(log.relative_to(EXP))})
    print(f"{name}: {'PASS' if not problems else 'FAIL'} ({'; '.join(problems)})", flush=True)
    if problems:
        raise RuntimeError(f"{name}: {problems}\n{output[-2000:]}")
    return output


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    native_only = TMP / "native-only-libs"
    native_only.mkdir(parents=True, exist_ok=True)
    for lib in (ROOT / "build").glob("*.dylib"):
        if lib.name == "libforthbrain_metal.dylib":
            continue
        dst = native_only / lib.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(lib)

    # 1. Group bridge + all 6 fault injections
    run("group-bridge-normal", [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
        env=base_env(), markers=("R003D1_GROUP_BRIDGE_TEST_OK",))
    for phase in ("group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase
        run(f"group-bridge-fault-{phase}", [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
            env=e, markers=(f"R003D1_GROUP_FAULT_OK phase={phase}",))

    # 2. Full-model lifecycle: OPEN abort, COMMITTED abort, mid-forward CPU exception after GPU commit, unload while COMMITTED, backend switching
    run("group-lifecycle", [GFORTH, str(EXP / "forth/group-failure-test.fs")],
        env=base_env(), markers=("R003D1_LIFECYCLE_OK",))

    # 3. Injected faults during full model forward (grouped)
    for phase in ("dispatch", "group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase
        run(f"forward-fault-{phase}", [GFORTH, str(EXP / "forth/group-failure-test.fs")],
            env=e, markers=(f"R003D1_FAIL_STATE_OK phase={phase}",))

    # 4. Init faults
    for phase in ("device", "queue", "library", "pipeline", "buffer"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase; e["R003_MAX_NEW"] = "1"
        run(f"init-fault-{phase}", [GFORTH, str(EXP / "forth/inference-probe.fs")],
            env=e, expected=1, markers=("R003_INFERENCE_ERROR=", "R003_GPU_LIVE_BUFFERS=0", "R003_GPU_LIVE_GROUPS=0"))

    # 5. CPU-only startup without libforthbrain_metal.dylib
    e_nat = base_env(libdir=native_only, backend="native", mode="")
    e_nat["R003_MAX_NEW"] = "1"
    run("cpu-native-no-metal", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_nat, markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "projections=0", "R003_GPU_LIVE_BUFFERS=0"))
    e_port = base_env(libdir=native_only, backend="portable", mode="")
    e_port["R003_MAX_NEW"] = "1"; e_port["R003_NATIVE_ELEM"] = "0"
    run("cpu-portable-no-metal", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_port, markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "projections=0", "R003_GPU_LIVE_BUFFERS=0"), timeout=900)

    # 6. Repeated greedy/seeded + reload + exact counter check
    for mode, expected_cmds, expected_grp, expected_ovl in (
        ("grouped", 1224, 396, 378),
        ("sync", 1674, 0, 0),
    ):
        for sampler in ("greedy", "seeded"):
            e = base_env(backend="metal", mode=mode)
            e.update({"R003_MAX_NEW": "2", "R003_RUNS": "2", "R003_RELOAD": "1", "R003_SAMPLER": sampler})
            out = run(f"metal-{mode}-{sampler}-repeat", [GFORTH, str(EXP / "forth/inference-probe.fs")],
                      env=e, markers=("R003_INFERENCE_OK", "R003_RELOAD_OK", "R003_GPU_LIVE_BUFFERS=0", "R003_GPU_LIVE_GROUPS=0"))
            streams = [[int(x) for x in m.group(1).split(",") if x]
                       for m in re.finditer(r"^ids=([0-9,]+)$", out, re.MULTILINE)]
            assert len(streams) == 2 and streams[0] == streams[1], f"streams differ: {streams}"
            if sampler == "greedy":
                row0 = re.search(r"R003_MEASURE[^\n]+run=0[^\n]+", out).group(0)
                for k, v in (
                    ("projections", 1674), ("dispatches", 1674),
                    ("cmd_buffers", expected_cmds), ("commits", expected_cmds),
                    ("sync_waits", expected_cmds), ("grouped_cmds", expected_grp),
                    ("overlapped_cmds", expected_ovl), ("input_uploads", expected_cmds),
                    ("cpu_q8_fallbacks", 0),
                ):
                    assert f"{k}={v} " in row0, f"{mode} counter mismatch {k}={v} in {row0}"

    # 7. Focused CPU regressions
    run("contract-signature", [GFORTH, str(ROOT / "tests/contract-signature-009i5a5.fs")],
        env=base_env(backend="native", mode=""), markers=("009I5A5_SIGNATURE_OK",))
    for py_test in ("test_qwen_generation_009g3.py", "test_009i5a_acceptance.py", "test_cli_010a1.py"):
        e = base_env(backend="native", mode="")
        e["TERM"] = "xterm-256color"
        run(f"py-{py_test}", ["python3", "-m", "unittest", f"tests/{py_test}", "-v"],
            env=e, markers=("OK",), timeout=900)

    # 8. Interactive make metal-chat smoke (grouped & sync)
    for mode in ("grouped", "sync"):
        e = base_env(backend="metal", mode=mode)
        e.update({"FORTHBRAIN_CONFIG": "metal", "FORTHBRAIN_STATS": "1", "FORTHBRAIN_METAL_MODE": mode})
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003bc-first-hybrid-inference/forth/chat.fs")],
            cwd=ROOT, env=e, input="Hello!\n/quit\n", text=True, capture_output=True, timeout=180,
        )
        log = EVIDENCE / f"test-chat-smoke-{mode}.log"
        log.write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
        ok = proc.returncode == 0 and f"mode={mode}" in proc.stdout and "cmd_buffers=" in proc.stdout
        results.append({"name": f"chat-smoke-{mode}", "exit": proc.returncode, "ok": ok,
                        "log": str(log.relative_to(EXP))})
        print(f"chat-smoke-{mode}: {'PASS' if ok else 'FAIL'}", flush=True)
        assert ok, f"chat-smoke-{mode} failed"

    assert bench_pids.verify_no_owned(PID_DIR), "owned PID remains alive"
    summary = {"ok": True, "test_count": len(results), "tests": results, "recorded_unix": int(time.time())}
    (EVIDENCE / "focused-tests.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"R003.D.1 focused tests: {len(results)}/{len(results)} PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
