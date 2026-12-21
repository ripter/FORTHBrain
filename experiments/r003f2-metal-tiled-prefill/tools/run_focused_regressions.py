#!/usr/bin/env python3
"""Focused regression suite for R003.F.2 (incl. CPU-only startup without Metal dylib)."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def run_step(label: str, cmd: list[str], extra_env: dict | None = None, timeout: int = 180) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL_08B,
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL_08B).parent),
    })
    if extra_env:
        env.update(extra_env)
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"r003f2-reg-{label}")
    dt = time.monotonic() - t0
    (EVIDENCE / f"reg-{label}.log").write_text(out)
    ok = (code == 0)
    print(f"  {label:32s}: {'PASS' if ok else 'FAIL'} (rc={code}, {dt:.1f}s)", flush=True)
    return {"label": label, "exit_code": code, "wall_s": round(dt, 2), "ok": ok}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    nometal_dir = TMP / "nometal-lib"
    nometal_dir.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "build").glob("libforth*.dylib"):
        if "metal" not in f.name:
            dst = nometal_dir / f.name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(f)

    steps = [
        ("forth-metal-q8-tiled-r003f2", [GFORTH, "tests/metal-q8-tiled-r003f2.fs"], None),
        ("py-metal-q8-r003f2", ["python3", "-m", "unittest", "tests.test_metal_q8_r003f2"], None),
        ("forth-metal-q8-opt-r003f1", [GFORTH, "tests/metal-q8-opt-r003f1.fs"], None),
        ("py-metal-q8-r003f1", ["python3", "-m", "unittest", "tests.test_metal_q8_r003f1"], None),
        ("08b-metal-nocopy", [GFORTH, str(ROOT / "experiments/r003f2-metal-tiled-prefill/forth/lifecycle-r003f2-test.fs")], {
            "R003E_MODEL": MODEL_08B, "R003E_EXPECT_CONFIG": "qwen35-0.8b",
            "R003E_EXPECT_PROJS": "93", "R003E_EXPECT_CMDS": "68",
            "R003E_CONTEXT": "2048", "R003E_WORKERS": "8",
            "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        }),
        ("08b-metal-copy", [GFORTH, str(ROOT / "experiments/r003f2-metal-tiled-prefill/forth/lifecycle-r003f2-test.fs")], {
            "R003E_MODEL": MODEL_08B, "R003E_EXPECT_CONFIG": "qwen35-0.8b",
            "R003E_EXPECT_PROJS": "93", "R003E_EXPECT_CMDS": "68",
            "R003E_CONTEXT": "2048", "R003E_WORKERS": "8",
            "FORTHBRAIN_METAL_WEIGHT_MODE": "copy",
        }),
        ("cpu-native-no-metal", [GFORTH, "-e", f'require forthbrain.fs fb-use-native s" {MODEL_08B}" 512 fb-load ." NO_METAL_NATIVE_OK" cr fb-close bye'], {
            "FORTHBRAIN_LIBDIR": str(nometal_dir),
        }),
        ("cpu-portable-no-metal", [GFORTH, "-e", f'require forthbrain.fs fb-use-portable s" {MODEL_08B}" 512 fb-load ." NO_METAL_PORTABLE_OK" cr fb-close bye'], {
            "FORTHBRAIN_LIBDIR": str(nometal_dir), "FORTHBRAIN_PORTABLE_CORE": "1",
        }),
        ("forth-kernel-contract-009i5a3", [GFORTH, "tests/kernel-contract-009i5a3.fs"], None),
        ("forth-contract-sig-009i5a5", [GFORTH, "tests/contract-signature-009i5a5.fs"], None),
        ("py-009i5a-acceptance", ["python3", "-m", "unittest", "tests.test_009i5a_acceptance"], None),
        ("py-incremental-009i4c", ["python3", "-m", "unittest", "tests.test_incremental_conversation_009i4c"], None),
        ("py-server-reuse-010b3", ["python3", "-m", "unittest", "tests.test_server_reuse_010b3"], None),
        ("py-server-compat-010c1", ["python3", "-m", "unittest", "tests.test_server_compat_010c1"], None),
        ("py-qwen-gen-009g3", ["python3", "-m", "unittest", "tests.test_qwen_generation_009g3"], None),
        ("py-cli-010a1", ["python3", "-m", "unittest", "tests.test_cli_010a1"], None),
    ]
    results = [run_step(lbl, cmd, env) for lbl, cmd, env in steps]
    all_ok = all(r["ok"] for r in results)
    (EVIDENCE / "focused-regressions.json").write_text(json.dumps({
        "total": len(results), "passed": sum(1 for r in results if r["ok"]),
        "all_ok": all_ok, "results": results,
    }, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
