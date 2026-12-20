#!/usr/bin/env python3
"""Sequential focused regression driver for the R003.B/C shared-code changes."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import re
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
results = []


def run(name: str, script: Path, *, backend: str | None = None,
        extra: dict[str, str] | None = None, expected: int = 0,
        markers: tuple[str, ...] = (), libdir: Path | None = None,
        timeout: int = 600) -> str:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "XDG_CACHE_HOME": str(ROOT / "build/tmp/r003bc/cache"),
        "FORTHBRAIN_LIBDIR": str(libdir or ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "R003_BACKEND": backend or "native",
        "R003_MAX_NEW": "2", "R003_RUNS": "1", "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy", "R003_PROMPT": "The capital of France is",
        "R003_LOGITS": "",
    })
    env.update(extra or {})
    command = [GFORTH, str(script)]
    code, output = bench_pids.run_recorded(
        command, env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=timeout, task=f"r003bc-test-{name}")
    log = EVIDENCE / f"test-{name}.log"
    log.write_text(f"# command={json.dumps(command)}\n# backend={backend}\n"
                   f"# injected_env={json.dumps(extra or {})}\n" + output)
    problems = []
    if code != expected:
        problems.append(f"exit {code}, expected {expected}")
    for marker in markers:
        if marker not in output:
            problems.append(f"missing marker {marker!r}")
    record = {"name": name, "exit": code, "expected_exit": expected,
              "log": str(log.relative_to(EXP)), "ok": not problems,
              "problems": problems}
    results.append(record)
    print(f"{name}: {'PASS' if not problems else 'FAIL'} ({'; '.join(problems)})", flush=True)
    if problems:
        raise RuntimeError(f"{name}: {problems}; see {log}")
    return output


def token_streams(output: str) -> list[list[int]]:
    return [[int(v) for v in match.group(1).split(",") if v]
            for match in re.finditer(r"^ids=([0-9,]*)$", output, re.MULTILINE)]


def repeated(name: str, backend: str, sampler: str) -> None:
    output = run(name, EXP / "forth/inference-probe.fs", backend=backend,
                 extra={"R003_MAX_NEW": "4", "R003_RUNS": "2",
                        "R003_RELOAD": "1", "R003_SAMPLER": sampler},
                 markers=("R003_INFERENCE_OK", "R003_GPU_LIVE_BUFFERS=0",
                          "R003_RELOAD_OK"))
    streams = token_streams(output)
    if len(streams) != 2 or streams[0] != streams[1] or not streams[0]:
        raise RuntimeError(f"{name}: repeated {sampler} token streams differ: {streams}")
    if backend == "metal" and "gpu_calls=0" in output:
        raise RuntimeError(f"{name}: Metal made no GPU calls")


def main() -> int:
    EVIDENCE.mkdir(exist_ok=True)
    native_only = ROOT / "build/tmp/r003bc/native-only-libs"
    native_only.mkdir(parents=True, exist_ok=True)
    for library in (ROOT / "build").glob("*.dylib"):
        if library.name == "libforthbrain_metal.dylib":
            continue
        destination = native_only / library.name
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        destination.symlink_to(library)

    run("bridge", EXP / "forth/bridge-test.fs", markers=("R003BC_BRIDGE_TEST_OK",))
    run("projection-adversarial", EXP / "forth/projection-bench.fs",
        extra={"R003_NEURAL_TEST": "1", "R003_NEURAL_CSV": "1",
               "R003_NEURAL_REPEATS": "2", "R003_ADVERSARIAL": "1",
               "R003_METAL_KERNEL": "q8_0_projection_fused2"},
        markers=("R003A_NEURAL_OK",))
    run("backend-switch", EXP / "forth/backend-test.fs",
        markers=("R003BC_BACKEND_TEST_OK",))
    run("dispatch-state", EXP / "forth/failure-state-test.fs", backend="metal",
        extra={"FORTHBRAIN_METAL_FAIL": "dispatch"},
        markers=("R003BC_FAILURE_STATE_OK",))
    for phase in ("device", "queue", "library", "pipeline", "buffer"):
        run(f"init-{phase}", EXP / "forth/inference-probe.fs", backend="metal",
            extra={"FORTHBRAIN_METAL_FAIL": phase, "R003_MAX_NEW": "1"},
            expected=1, markers=("R003_INFERENCE_ERROR=", "R003_GPU_LIVE_BUFFERS=0"))
    run("cpu-native-no-metal", EXP / "forth/inference-probe.fs", backend="native",
        extra={"R003_MAX_NEW": "1"}, libdir=native_only,
        markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "gpu_calls=0",
                 "R003_GPU_LIVE_BUFFERS=0"))
    run("cpu-portable-no-metal", EXP / "forth/inference-probe.fs", backend="portable",
        extra={"R003_MAX_NEW": "1"}, libdir=native_only,
        markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "gpu_calls=0",
                 "R003_GPU_LIVE_BUFFERS=0"), timeout=900)
    repeated("metal-greedy-repeat", "metal", "greedy")
    repeated("metal-seeded-repeat", "metal", "seeded")
    repeated("native-greedy-repeat", "native", "greedy")
    run("contract-signature", ROOT / "tests/contract-signature-009i5a5.fs",
        markers=("009I5A5_SIGNATURE_OK",))
    if not bench_pids.verify_no_owned(PID_DIR):
        raise RuntimeError("owned test process remains alive")
    summary = {"ok": True, "test_count": len(results), "tests": results,
               "recorded_unix": int(time.time())}
    (EVIDENCE / "focused-tests.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"focused tests: {len(results)} PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
