#!/usr/bin/env python3
"""R003.F.3A focused regression checks (bounded, no whole-model inference).

Verifies unaffected CPU BF16 contract, existing qualified Metal Q8_0 kernels,
our reference-module smoke test, and capture raw logs into evidence/.
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
BUILD = ROOT / "build/tmp/r003f3a"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH") or shutil.which("gforth-fast") or shutil.which("gforth")
if not GFORTH:
    raise SystemExit("gforth-fast not found")

def env() -> dict:
    e = os.environ.copy()
    e.update({
        "TMPDIR": str(BUILD),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_R003F3A_LIBDIR": str(BUILD / "lib"),
    })
    return e

CASES = [
    ("cpu_batch_ops_contract_009i4d", ROOT / "tests/batch-ops-contract-009i4d.fs", "009I4D_BATCH_CONTRACT_OK"),
    ("metal_q8_opt_r003f1", ROOT / "tests/metal-q8-opt-r003f1.fs", "PASS metal-q8-opt-r003f1 live_bufs=0 live_grps=0"),
    ("metal_q8_tiled_r003f2", ROOT / "tests/metal-q8-tiled-r003f2.fs", "PASS metal-q8-tiled-r003f2 live_bufs=0 live_grps=0"),
    ("r003f3a_reference_smoke", EXP / "forth/smoke.fs", "SMOKE_PASS live_bufs=0 live_grps=0"),
]

def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-C", str(EXP), "metal-build"], cwd=ROOT, check=True)
    results = []
    ok = True
    for name, script, marker in CASES:
        try:
            p = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env(),
                               capture_output=True, text=True, timeout=120)
            raw = p.stdout + p.stderr
            (EVID / f"focused-{name}.log").write_text(raw)
            passed = p.returncode == 0 and marker in raw
            results.append({
                "name": name, "script": str(script.relative_to(ROOT)),
                "returncode": p.returncode, "marker": marker,
                "marker_found": marker in raw, "passed": passed,
            })
            print(f"FOCUSED {name}: {'PASS' if passed else 'FAIL'} rc={p.returncode}")
            ok = ok and passed
        except subprocess.TimeoutExpired:
            results.append({"name": name, "script": str(script.relative_to(ROOT)),
                            "passed": False, "error": "timeout"})
            print(f"FOCUSED {name}: FAIL timeout")
            ok = False
    out = {"assignment": "R003.F.3A", "gforth": GFORTH, "results": results,
           "status": "PASS" if ok else "FAIL"}
    (EVID / "focused-regressions.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", EVID / "focused-regressions.json", "status=" + out["status"])
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
