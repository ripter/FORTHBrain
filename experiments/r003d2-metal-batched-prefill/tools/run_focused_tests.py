#!/usr/bin/env python3
"""Focused validation suite for R003.D.2 batched Metal prefill."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d2"
PID_DIR = TMP / "pids"
CACHE = ROOT / "build/cache"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)
results = []


def base_env(libdir: Path | None = None, backend: str = "metal", mode: str = "grouped", batch: int = 8) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(CACHE),
        "FORTHBRAIN_LIBDIR": str(libdir or ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_SMOLLM2": str(ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"),
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent),
        "FORTHBRAIN_WORKERS": "8",
        "FORTHBRAIN_BATCH_SIZE": str(batch),
        "R003_BACKEND": backend,
        "R003_METAL_MODE": mode,
        "R003_CONTEXT": "512",
        "R003_MAX_NEW": "4",
        "R003_RUNS": "1",
        "R003_RELOAD": "0",
        "R003_SAMPLER": "greedy",
        "R003_PROMPT": "CPU and GPU have different execution costs. CPU and GPU have different execution costs. ",
        "R003_PROMPT_FILE": "",
        "R003_LOGIT_DIR": "",
        "R003_NATIVE_ELEM": "1",
        "R003_NATIVE_R002": "0",
    })
    return env


def run(name: str, cmd: list[str], *, env: dict[str, str], expected: int = 0,
        markers: tuple[str, ...] = (), input_text: str | None = None, timeout: int = 600) -> str:
    if input_text is None:
        code, output = bench_pids.run_recorded(
            cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"r003d2-{name}")
    else:
        proc = subprocess.run(
            cmd, env=env, cwd=ROOT, input=input_text, capture_output=True, text=True, timeout=timeout)
        code, output = proc.returncode, proc.stdout + proc.stderr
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

    # 1. Batch contract & adversarial Q8_0 projections
    run("batch-contract", [GFORTH, str(EXP / "forth/batch-contract-test.fs")],
        env=base_env(), markers=("R003D2_BATCH_CONTRACT_TEST_OK",))

    # 2. Group bridge + all 6 fault injections
    run("group-bridge-normal", [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
        env=base_env(), markers=("R003D1_GROUP_BRIDGE_TEST_OK",))
    for phase in ("group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase
        run(f"group-bridge-fault-{phase}", [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
            env=e, markers=(f"R003D1_GROUP_FAULT_OK phase={phase}",))

    # 3. Batched lifecycle: mid-batch CPU exception (both block types), reload, backend switch
    run("batch-lifecycle", [GFORTH, str(EXP / "forth/batch-failure-test.fs")],
        env=base_env(), markers=("R003D2_LIFECYCLE_OK",))

    # 4. Injected faults during batched full model forward (B=8 grouped)
    for phase in ("dispatch", "group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase
        run(f"forward-fault-{phase}", [GFORTH, str(EXP / "forth/batch-failure-test.fs")],
            env=e, markers=(f"R003D2_FAIL_STATE_OK phase={phase}",))

    # 5. Init faults
    for phase in ("device", "queue", "library", "pipeline", "buffer"):
        e = base_env(); e["FORTHBRAIN_METAL_FAIL"] = phase; e["R003_MAX_NEW"] = "1"
        run(f"init-fault-{phase}", [GFORTH, str(EXP / "forth/inference-probe.fs")],
            env=e, expected=1, markers=("R003_INFERENCE_ERROR=", "R003_GPU_LIVE_BUFFERS=0", "R003_GPU_LIVE_GROUPS=0"))

    # 6. CPU-only startup without libforthbrain_metal.dylib
    e_nat = base_env(libdir=native_only, backend="native", mode="")
    e_nat["R003_MAX_NEW"] = "1"
    run("cpu-native-no-metal", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_nat, markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "projections=0", "eff_batch=8", "R003_GPU_LIVE_BUFFERS=0"))
    e_port = base_env(libdir=native_only, backend="portable", mode="")
    e_port["R003_MAX_NEW"] = "1"; e_port["R003_NATIVE_ELEM"] = "0"
    run("cpu-portable-no-metal", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_port, markers=("R003_INFERENCE_OK", "R003_DEVICE=none", "projections=0", "R003_GPU_LIVE_BUFFERS=0"))

    # 7. Repeated greedy & seeded requests + reload with exact batched counters
    e_rep = base_env(batch=8)
    e_rep["R003_RUNS"] = "2"; e_rep["R003_RELOAD"] = "1"; e_rep["R003_MAX_NEW"] = "4"
    run("repeated-greedy-reload", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_rep, markers=("R003_INFERENCE_OK", "eff_batch=8", "batch_fb=none", "gemm_calls=186", "R003_RELOAD_OK"))
    e_seed = base_env(batch=8)
    e_seed["R003_RUNS"] = "2"; e_seed["R003_SAMPLER"] = "seeded"; e_seed["R003_MAX_NEW"] = "4"
    run("repeated-seeded", [GFORTH, str(EXP / "forth/inference-probe.fs")],
        env=e_seed, markers=("R003_INFERENCE_OK", "eff_batch=8", "batch_fb=none", "gemm_calls=186"))

    # 8. Existing CPU contract, generation & CLI regression tests
    run("contract-kernel-009i5a3", [GFORTH, str(ROOT / "tests/kernel-contract-009i5a3.fs")],
        env=base_env(backend="native", mode=""), markers=("009I5A3_CONTRACT_OK",))
    run("contract-signature-009i5a5", [GFORTH, str(ROOT / "tests/contract-signature-009i5a5.fs")],
        env={**base_env(backend="native", mode=""), "FORTHBRAIN_PORTABLE_CORE": "1"},
        markers=("009I5A5_SIGNATURE_OK",))
    run("pytest-009i5a-acceptance", ["python3", "-m", "unittest", "tests.test_009i5a_acceptance"],
        env=base_env(backend="native", mode=""), markers=("OK",))
    run("pytest-qwen-gen-009g3", ["python3", "-m", "unittest", "tests.test_qwen_generation_009g3"],
        env=base_env(backend="native", mode=""), markers=("OK",))
    run("pytest-cli-010a1", ["python3", "-m", "unittest", "tests.test_cli_010a1"],
        env=base_env(backend="native", mode=""), markers=("OK",))

    # 9. Interactive chat.fs smoke in grouped (batched B=8) and sync (B=1) modes
    for mode, bsz in (("grouped", 8), ("sync", 1)):
        e_chat = base_env(mode=mode, batch=bsz)
        e_chat["FORTHBRAIN_CONFIG"] = "metal"
        e_chat["FORTHBRAIN_METAL_MODE"] = mode
        e_chat["FORTHBRAIN_STATS"] = "1"
        run(f"chat-smoke-{mode}", [GFORTH, str(EXP / "forth/chat.fs")],
            env=e_chat,
            input_text="/max 16\nCPU and GPU have different execution costs. CPU and GPU have different execution costs.\n/quit\n",
            markers=(f"mode={mode}", "gemm=", "tok_proj=", "cmd_buffers="))

    assert bench_pids.verify_no_owned(PID_DIR), "owned test process still alive"
    summary = {"ok": True, "passed": len(results), "total": len(results), "tests": results}
    (EVIDENCE / "focused-tests.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"FOCUSED SUITE COMPLETE: {len(results)}/{len(results)} PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())