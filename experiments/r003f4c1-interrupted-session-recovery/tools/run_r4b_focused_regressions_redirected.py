#!/usr/bin/env python3
"""Run the R003.F.4B focused regression suites with evidence redirected.

Derived from experiments/r003f4b-metal-residual-rmsnorm/tools/run_focused_regressions.py
(the R4B archive's own runner) with two changes for R003.F.4C.1 recovery work:

  1. Evidence is written to this recovery archive
     (experiments/r003f4c1-interrupted-session-recovery/evidence/) instead of
     the historical R003.F.4B archive, which must remain byte-for-byte intact.
  2. This file is a snapshot copy; the test list below is verbatim from the
     R4B runner at commit 4d9b354.

Purpose: verify that the recovered / repaired R003.F.4C branch (production
hooks added by the interrupted session in src/batch-config.fs,
src/qwen35-model.fs, src/qwen35-recurrent.fs) leaves the existing R003.F.4B
behavior unaffected.
"""
from __future__ import annotations
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4c1-interrupted-session-recovery" / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

TESTS = [
    ("009i4d_batch_ops",        [GFORTH, "tests/batch-ops-contract-009i4d.fs"], True, {}),
    ("009i5a3_contract_state",  [GFORTH, "tests/contract-state-009i5a3.fs"], True, {
        "TEST_STATE_CASE": "replacement", "TEST_STATE_ORDER": "incremental",
        "TEST_LOGITS": str(ROOT / "build/tmp/r003f4b/reg-009i5a3.logits"),
    }),
    ("009i5a5_contract_sig",    [GFORTH, "tests/contract-signature-009i5a5.fs"], False, {}),
    ("009i5a5_contract_state",  [GFORTH, "tests/contract-state-009i5a5.fs"], True, {
        "TEST_STATE_CASE": "unchanged", "TEST_STATE_ORDER": "incremental",
        "TEST_STATE_OBSERVE": "0", "TEST_LOGITS": str(ROOT / "build/tmp/r003f4b/reg-009i5a5.logits"),
    }),
    ("009i6_elem_contract",     [GFORTH, "tests/elem-contract-009i6.fs"], True, {}),
    ("009i6_elem_state",        [GFORTH, "tests/elem-state-009i6.fs"], True, {}),
    ("r003f1_metal_q8_opt",     [GFORTH, "tests/metal-q8-opt-r003f1.fs"], True, {}),
    ("r003f2_metal_q8_tiled",   [GFORTH, "tests/metal-q8-tiled-r003f2.fs"], True, {}),
    ("r003f3b_metal_bf16",      [GFORTH, "tests/metal-bf16-r003f3b.fs"], True, {}),
    ("r003f4a_metal_graph_fs",  [GFORTH, "tests/metal-exec-graph-r003f4a.fs"], True, {}),
    ("r003f4a_metal_graph_py",  [sys.executable, "-m", "unittest", "tests/test_metal_exec_graph_r003f4a.py"], True, {}),
    ("r003f4b_metal_res_fs",    [GFORTH, "tests/metal-residual-rmsnorm-r003f4b.fs"], True, {}),
    ("r003f4b_metal_res_py",    [sys.executable, "-m", "unittest", "tests/test_metal_residual_rmsnorm_r003f4b.py"], True, {}),
    ("011a_portable_startup",   [sys.executable, "-m", "unittest", "tests/test_portable_startup_011a.py"], False, {}),
]


def main() -> int:
    (ROOT / "build/tmp/r003f4b").mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    results = []
    log_parts = []
    all_pass = True
    for name, cmd, use_metal, extra_env in TESTS:
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_GFORTH"] = GFORTH
        env["FORTHBRAIN_QWEN35_08B"] = MODEL_08B
        env["REVIEW_MODEL"] = MODEL_08B
        env["MODEL_08B"] = MODEL_08B
        env.update(extra_env)
        if use_metal:
            env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        else:
            env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build" / "nonexistent-libdir")
        t0 = time.monotonic()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=180, check=False)
        dt = time.monotonic() - t0
        passed = (proc.returncode == 0)
        all_pass = all_pass and passed
        results.append({
            "name": name,
            "cmd": " ".join(cmd),
            "metal_enabled": use_metal,
            "returncode": proc.returncode,
            "elapsed_s": round(dt, 2),
            "passed": passed,
        })
        log_parts.append(f"=== {name} passed={passed} rc={proc.returncode} dt={dt:.2f}s ===\n{proc.stdout}\n{proc.stderr}")
        print(f"[{name:24s}] passed={passed} rc={proc.returncode} dt={dt:.2f}s", flush=True)

    (EV / "r4b-focused-regressions.log").write_text("\n".join(log_parts) + "\n")
    (EV / "r4b-focused-regressions.json").write_text(json.dumps({
        "all_pass": all_pass,
        "count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "note": "R4B focused regression suite re-run from the R003.F.4C branch; "
                "evidence redirected here so the R4B archive stays byte-for-byte.",
        "results": results,
    }, indent=2) + "\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
