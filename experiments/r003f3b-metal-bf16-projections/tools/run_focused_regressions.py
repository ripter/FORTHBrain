#!/usr/bin/env python3
"""Run focused regression suite for R003.F.3B (incl. CPU-only no-Metal startup)."""
from __future__ import annotations
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f3b"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


def run_test(name: str, cmd: list[str], extra_env: dict | None = None, expect: str = "") -> dict:
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
    })
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    dt = round(time.monotonic() - t0, 3)
    log_file = f"reg-{name}.log"
    (EVIDENCE / log_file).write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    ok = (p.returncode == 0) and (not expect or expect in (p.stdout + p.stderr))
    print(f"  [{ 'PASS' if ok else 'FAIL' }] {name:32s} exit={p.returncode} ({dt:.2f}s)", flush=True)
    return {"name": name, "exit_code": p.returncode, "duration_s": dt, "ok": ok, "log_file": log_file}


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    empty_lib = TMP / "no-metal-lib"
    empty_lib.mkdir(parents=True, exist_ok=True)
    native_only = TMP / "native-no-metal-lib"
    native_only.mkdir(parents=True, exist_ok=True)
    # Symlink only non-metal dylibs into native_only
    for dl in (ROOT / "build").glob("libforth*.dylib"):
        if "metal" in dl.name:
            continue
        dst = native_only / dl.name
        if not dst.exists():
            dst.symlink_to(dl)

    tests = [
        ("cpu_portable_no_metal", [GFORTH, "-e", 'require forthbrain.fs ." CPU_PORT_OK " fb-gpu-live-buffers 0 .r cr bye'], {"FORTHBRAIN_LIBDIR": str(empty_lib), "FORTHBRAIN_CONFIG": "portable"}, "CPU_PORT_OK 0"),
        ("cpu_native_no_metal", [GFORTH, "-e", 'require forthbrain.fs ." CPU_NAT_OK " fb-gpu-live-buffers 0 .r cr bye'], {"FORTHBRAIN_LIBDIR": str(native_only), "FORTHBRAIN_CONFIG": "native"}, "CPU_NAT_OK 0"),
        ("forth_batch_ops_009i4d", [GFORTH, "tests/batch-ops-contract-009i4d.fs"], {}, "009I4D_BATCH_CONTRACT_OK"),
        ("forth_kernel_contract_009i5a3", [GFORTH, "tests/kernel-contract-009i5a3.fs"], {}, "009I5A3_CONTRACT_OK"),
        ("forth_contract_sig_009i5a5", [GFORTH, "tests/contract-signature-009i5a5.fs"], {}, ""),
        ("forth_metal_q8_opt_r003f1", [GFORTH, "tests/metal-q8-opt-r003f1.fs"], {}, "PASS"),
        ("forth_metal_q8_tiled_r003f2", [GFORTH, "tests/metal-q8-tiled-r003f2.fs"], {}, "PASS"),
        ("forth_metal_bf16_r003f3b", [GFORTH, "tests/metal-bf16-r003f3b.fs"], {}, "PASS metal-bf16-r003f3b"),
        ("py_metal_q8_r003f1", ["python3", "-m", "unittest", "tests/test_metal_q8_r003f1.py", "-v"], {}, "OK"),
        ("py_metal_q8_r003f2", ["python3", "-m", "unittest", "tests/test_metal_q8_r003f2.py", "-v"], {}, ""),
        ("py_metal_bf16_r003f3b", ["python3", "-m", "unittest", "tests/test_metal_bf16_r003f3b.py", "-v"], {}, ""),
    ]

    results = []
    for name, cmd, eenv, exp in tests:
        results.append(run_test(name, cmd, eenv, exp))

    passed = sum(1 for r in results if r["ok"])
    doc = {"total": len(results), "passed": passed, "all_pass": (passed == len(results)), "tests": results}
    (EVIDENCE / "focused-regressions.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"Focused regressions: {passed}/{len(results)} PASS")
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
