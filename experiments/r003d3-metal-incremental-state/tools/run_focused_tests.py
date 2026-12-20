#!/usr/bin/env python3
"""Focused regression suite for R003.D.3 incremental Metal state reuse."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d3"
PID_DIR = TMP / "pids"
CACHE = ROOT / "build/cache"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def base_env(libdir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    env.pop("FORTHBRAIN_STATE_REUSE", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(CACHE),
        "FORTHBRAIN_LIBDIR": str(libdir or ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_SMOLLM2": str(ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"),
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent),
        "FORTHBRAIN_GFORTH": GFORTH,
        "TERM": "xterm-256color",
    })
    return env


def run(name: str, cmd: list[str], *, env: dict[str, str], markers: tuple[str, ...] = (), timeout: int = 900) -> dict:
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"r003d3-reg-{name}")
    log = EVIDENCE / f"test-reg-{name}.log"
    log.write_text(f"# cmd={json.dumps(cmd)}\n" + out)
    problems = []
    if code != 0:
        problems.append(f"exit {code}")
    for m in markers:
        if m not in out:
            problems.append(f"missing marker {m!r}")
    ok = not problems
    print(f"reg {name}: {'PASS' if ok else 'FAIL'} ({'; '.join(problems)})", flush=True)
    if not ok:
        raise RuntimeError(f"reg {name} failed: {problems}\n{out[-2000:]}")
    return {"name": name, "exit": code, "ok": ok, "log": str(log.relative_to(EXP))}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare native-only libdir (no libforthbrain_metal.dylib)
    native_only = TMP / "native-only-libs"
    native_only.mkdir(parents=True, exist_ok=True)
    for lib in (ROOT / "build").glob("*.dylib"):
        if lib.name == "libforthbrain_metal.dylib":
            continue
        dst = native_only / lib.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(lib)

    res = []
    # Forth contract & signature regressions
    res.append(run("contract-signature-009i5a5", [GFORTH, "tests/contract-signature-009i5a5.fs"],
                   env=base_env(), markers=("009I5A5_SIGNATURE_OK",)))
    res.append(run("kernel-contract-009i5a3", [GFORTH, "tests/kernel-contract-009i5a3.fs"],
                   env=base_env(), markers=("009I5A3_CONTRACT_OK",)))
    res.append(run("batch-contract", [GFORTH, str(EXP / "forth/batch-contract-test.fs")],
                   env=base_env(), markers=("R003D2_BATCH_CONTRACT_TEST_OK",)))

    # CPU-only startup without Metal dylib
    for cfg in ("native", "portable"):
        e = base_env(libdir=native_only)
        e["FORTHBRAIN_CONFIG"] = cfg
        res.append(run(
            f"cpu-{cfg}-no-metal",
            [GFORTH, "-e", 'require forthbrain.fs fb-gpu-device$ type cr s" CPU_ONLY_OK" type cr bye'],
            env=e, markers=("none", "CPU_ONLY_OK"),
        ))

    # Pytest focused regression modules
    py_modules = [
        ("pytest-009i5a-acceptance", "tests/test_009i5a_acceptance.py"),
        ("pytest-incremental-009i4c", "tests/test_incremental_conversation_009i4c.py"),
        ("pytest-server-reuse-010b3", "tests/test_server_reuse_010b3.py"),
        ("pytest-server-compat-010c1", "tests/test_server_compat_010c1.py"),
        ("pytest-qwen-gen-009g3", "tests/test_qwen_generation_009g3.py"),
        ("pytest-cli-010a1", "tests/test_cli_010a1.py"),
    ]
    for name, mod in py_modules:
        res.append(run(name, ["python3", "-m", "unittest", mod], env=base_env(), timeout=1200))

    assert bench_pids.verify_no_owned(PID_DIR), "owned regression process remained"
    (EVIDENCE / "focused-tests.json").write_text(json.dumps({
        "ok": all(r["ok"] for r in res),
        "total": len(res),
        "passed": sum(1 for r in res if r["ok"]),
        "cases": res,
    }, indent=2) + "\n")
    print(f"FOCUSED REGRESSIONS: {len(res)}/{len(res)} PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
