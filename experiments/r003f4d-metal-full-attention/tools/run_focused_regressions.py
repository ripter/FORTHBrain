#!/usr/bin/env python3
"""Focused R003.F.4D regression suite (new + existing contracts/backends/CLI/server)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4d-metal-full-attention" / "evidence"
TMP = ROOT / "build/tmp/r003f4d"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

TESTS = [
    ("r003f4d_full_attention", [sys.executable, "-m", "unittest", "tests/test_metal_full_attention_r003f4d.py"], True, {}),
    ("009i4d_batch_ops", [GFORTH, "tests/batch-ops-contract-009i4d.fs"], True, {}),
    ("009i5a3_contract_state", [GFORTH, "tests/contract-state-009i5a3.fs"], True, {
        "TEST_STATE_CASE": "replacement", "TEST_STATE_ORDER": "incremental",
        "TEST_LOGITS": str(TMP / "reg-009i5a3.logits"),
    }),
    ("009i5a5_contract_sig", [GFORTH, "tests/contract-signature-009i5a5.fs"], False, {}),
    ("009i5a5_contract_state", [GFORTH, "tests/contract-state-009i5a5.fs"], True, {
        "TEST_STATE_CASE": "unchanged", "TEST_STATE_ORDER": "incremental",
        "TEST_STATE_OBSERVE": "0", "TEST_LOGITS": str(TMP / "reg-009i5a5.logits"),
    }),
    ("009i6_elem_contract", [GFORTH, "tests/elem-contract-009i6.fs"], True, {}),
    ("009i6_elem_state", [GFORTH, "tests/elem-state-009i6.fs"], True, {}),
    ("r003f4a_metal_graph_fs", [GFORTH, "tests/metal-exec-graph-r003f4a.fs"], True, {}),
    ("r003f4b_metal_res_py", [sys.executable, "-m", "unittest", "tests/test_metal_residual_rmsnorm_r003f4b.py"], True, {}),
    ("r003f4c3_metal_deltanet", [sys.executable, "-m", "unittest", "tests/test_metal_deltanet_conv1d_r003f4c3.py"], True, {}),
    ("010a1_cli_lifecycle", [sys.executable, "-m", "unittest", "tests/test_cli_010a1.py"], True, {}),
    ("010b1_server_json", [sys.executable, "-m", "unittest", "tests/test_server_json_010b1.py"], True, {}),
    ("010b1_server_http", [sys.executable, "-m", "unittest", "tests/test_server_http_010b1.py"], True, {}),
    ("010b3_server_reuse", [sys.executable, "-m", "unittest", "tests/test_server_reuse_010b3.py"], True, {}),
    ("011a_portable_startup", [sys.executable, "-m", "unittest", "tests/test_portable_startup_011a.py"], False, {}),
]


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    EV.mkdir(parents=True, exist_ok=True)
    results = []
    log_parts = []
    all_pass = True
    for name, cmd, use_metal, extra_env in TESTS:
        env = os.environ.copy()
        env["TMPDIR"] = str(TMP)
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_GFORTH"] = GFORTH
        env["FORTHBRAIN_QWEN35_08B"] = MODEL_08B
        env["MODEL_08B"] = MODEL_08B
        env["REVIEW_MODEL"] = MODEL_08B
        env.update(extra_env)
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build") if use_metal else str(ROOT / "build" / "nonexistent-libdir")
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900, check=False)
            rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            stdout = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "") + "\nTIMEOUT after 900s"
        dt = time.monotonic() - t0
        passed = rc == 0 and not timed_out
        all_pass = all_pass and passed
        skipped = sum(int(x) for x in re.findall(r"skipped=(\d+)", stdout + "\n" + stderr))
        ran = sum(int(x) for x in re.findall(r"Ran (\d+) tests?", stdout + "\n" + stderr))
        results.append({
            "name": name, "cmd": " ".join(cmd), "metal_enabled": use_metal,
            "returncode": rc, "elapsed_s": round(dt, 2), "passed": passed,
            "timed_out": timed_out, "skipped_tests": skipped, "ran_tests": ran,
        })
        log_parts.append(f"=== {name} passed={passed} rc={rc} dt={dt:.2f}s ===\n{stdout}\n{stderr}")
        print(f"[{name:26s}] passed={passed} rc={rc} dt={dt:.2f}s", flush=True)
    summary = {
        "all_pass": all_pass, "count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": sum(1 for r in results if not r["passed"]),
        "skipped_count": sum(r.get("skipped_tests", 0) for r in results),
        "unittest_cases_ran": sum(r.get("ran_tests", 0) for r in results),
        "results": results,
    }
    (EV / "focused-regressions.log").write_text("\n".join(log_parts) + "\n")
    (EV / "focused-regressions.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"FOCUSED_REGRESSIONS all_pass={all_pass} passed={summary['passed_count']}/{len(results)}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
