#!/usr/bin/env python3
"""010A.2 — closure-verification driver.

Runs the independent engine probes for F1 and F2 plus the recovered 010A.R
reproduction probe, recording every owned pid under build/tmp/010a2/pids/ via
tools/bench-pids.py. Fixtures come from
build/tmp/010a2/scripts/make_fixtures_010a2.py (independent GGUF writer).

Usage: python3 build/tmp/010a2/scripts/run_010a2.py [task ...]
Tasks: f1 f2sm f2q repro
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)

GFORTH = "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"
TMP = ROOT / "build/tmp/010a2"
SCRIPTS = TMP / "scripts"
FIX = TMP / "data" / "fixtures"
OUT = TMP / "data" / "out"
LOGS = TMP / "logs"
PID_DIR = TMP / "pids"

SMALL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08 = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-010")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_WORKERS", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def fixture_env() -> dict[str, str]:
    env = {
        "FB2_SMOLLM2": str(SMALL),
        "FB2_QWEN08": str(QWEN08),
        "FB2_OUT": str(OUT),
    }
    for name in ("SM_ZERO", "SM_MISSING", "SM_WRONGDIM", "SM_WRONGFMT",
                 "SM_WRONGRANK", "SM_VALID", "Q_ZERO", "Q_MISSING",
                 "Q_WRONGDIM", "Q_WRONGFMT", "Q_VALID", "Q27_PROFILE"):
        key = f"FB2_{name}"
        # fixture file names follow the make_fixtures_010a2.py naming
        mapping = {
            "SM_ZERO": "sm2-metadata-only.gguf",
            "SM_MISSING": "sm2-missing-tensor.gguf",
            "SM_WRONGDIM": "sm2-wrong-dims.gguf",
            "SM_WRONGFMT": "sm2-wrong-format.gguf",
            "SM_WRONGRANK": "sm2-wrong-rank.gguf",
            "SM_VALID": "sm2-valid-layout.gguf",
            "Q_ZERO": "q08-metadata-only.gguf",
            "Q_MISSING": "q08-missing-tensor.gguf",
            "Q_WRONGDIM": "q08-wrong-dims.gguf",
            "Q_WRONGFMT": "q08-wrong-format.gguf",
            "Q_VALID": "q08-valid-layout.gguf",
            "Q27_PROFILE": "q27-profile-zero-tensors.gguf",
        }
        p = FIX / mapping[name]
        if not p.is_file():
            raise SystemExit(f"missing fixture {p}; run make_fixtures_010a2.py")
        env[key] = str(p)
    return env


def repro_env() -> dict[str, str]:
    """Environment for the recovered 010A.R independent probe (verbatim)."""
    fix = TMP / "data" / "repro-fix"
    fix.mkdir(parents=True, exist_ok=True)
    OUTA = TMP / "data" / "outA"
    OUTA.mkdir(parents=True, exist_ok=True)
    misnamed = fix / "Qwen3.8-27B-UD-Q8_K_XL.gguf"
    if misnamed.is_symlink() or misnamed.exists():
        misnamed.unlink()
    misnamed.symlink_to(SMALL)
    # reuse the 010A.R fixtures where they still exist, else rebuild minimal
    src = ROOT / "build/tmp/010ar/data/fix"
    env = {
        "FB_OUT": str(OUTA),
        "FB_A_SMOLLM2": str(SMALL),
        "FB_A_QWEN08": str(QWEN08),
        "FB_A_MISNAMED": str(misnamed),
        "FB_A_ZERO_TENSOR": str(src / "llama-smollm2-dims-zero-tensors.gguf"),
        "FB_A_BAD_CONFIG": str(src / "llama-wrong-dims.gguf"),
        "FB_A_BAD_MAGIC": str(src / "bad-magic.gguf"),
        "FB_A_BAD_ARCH": str(src / "future-arch.gguf"),
        "FB_A_TOK_MISMATCH": str(src / "llama-wrong-tokenizer.gguf"),
    }
    for k, v in env.items():
        if k.startswith("FB_A_") and not Path(v).exists():
            raise SystemExit(f"recovered 010A.R fixture missing: {k}={v}")
    return env


TASKS = {
    "f1": (SCRIPTS / "f1-closure-010a2.fs", fixture_env, 1800,
           "F1_CLOSURE_010A2_OK"),
    "f2sm": (SCRIPTS / "f2-smollm2-010a2.fs", fixture_env, 1800,
             "F2_SMOLLM2_010A2_OK"),
    "f2q": (SCRIPTS / "f2-qwen35-010a2.fs", fixture_env, 2400,
            "F2_QWEN35_010A2_OK"),
    "repro": (SCRIPTS / "indep-a-010a2.fs", repro_env, 1800,
              "INDEP_A_010AR_OK"),
}


def main(argv: list[str]) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tasks = argv or ["f1", "f2sm", "f2q", "repro"]
    overall = 0
    for t in tasks:
        script, envfn, timeout, sentinel = TASKS[t]
        env = base_env()
        env.update(envfn())
        print(f"=== {t}: {script.name} ===", flush=True)
        try:
            rc, out = bench_pids.run_recorded(
                [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
                timeout=timeout, task=f"010a2-{t}")
        except TimeoutError as exc:
            print(f"  TIMEOUT: {exc}")
            (LOGS / f"{t}.out").write_text(f"TIMEOUT: {exc}\n")
            overall = 1
            continue
        (LOGS / f"{t}.out").write_text(out)
        ok = sentinel in out
        print(f"  rc={rc} sentinel={sentinel} present={ok}")
        if not ok or rc != 0:
            overall = 1
            print("  --- tail ---")
            print("\n".join(out.splitlines()[-40:]))
    print(f"=== overall rc={overall} ===")
    print(f"verify_no_owned: {bench_pids.verify_no_owned(PID_DIR)}")
    return overall


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
