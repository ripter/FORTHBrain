#!/usr/bin/env python3
"""Run focused R003.F.4C.3 regression suites (contracts, Metal backends, CPU-only startup)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4c3-metal-deltanet-integration" / "evidence"
TMP = ROOT / "build/tmp/r003f4c3"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

TESTS = [
    ("009i4d_batch_ops",        [GFORTH, "tests/batch-ops-contract-009i4d.fs"], True, {}),
    ("009i5a3_contract_state",  [GFORTH, "tests/contract-state-009i5a3.fs"], True, {
        "TEST_STATE_CASE": "replacement", "TEST_STATE_ORDER": "incremental",
        "TEST_LOGITS": str(TMP / "reg-009i5a3.logits"),
    }),
    ("009i5a5_contract_sig",    [GFORTH, "tests/contract-signature-009i5a5.fs"], False, {}),
    ("009i5a5_contract_state",  [GFORTH, "tests/contract-state-009i5a5.fs"], True, {
        "TEST_STATE_CASE": "unchanged", "TEST_STATE_ORDER": "incremental",
        "TEST_STATE_OBSERVE": "0", "TEST_LOGITS": str(TMP / "reg-009i5a5.logits"),
    }),
    ("009i6_elem_contract",     [GFORTH, "tests/elem-contract-009i6.fs"], True, {}),
    ("009i6_elem_state",        [GFORTH, "tests/elem-state-009i6.fs"], True, {}),
    ("r003f4c1_conv1d",         [GFORTH, "experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-conv1d.fs"], True, {"MTL_DEBUG_LAYER": "1"}),
    ("r003f4c1_delta",          [GFORTH, "experiments/r003f4c-metal-deltanet-conv1d/forth/qualify-delta.fs"], True, {"MTL_DEBUG_LAYER": "1"}),
    ("r003f4c3_exceptional",    [GFORTH, "experiments/r003f4c3-metal-deltanet-integration/forth/qualify-exceptional-fidelity.fs"], True, {"MTL_DEBUG_LAYER": "1"}),
    ("r003f1_metal_q8_opt",     [GFORTH, "tests/metal-q8-opt-r003f1.fs"], True, {}),
    ("r003f2_metal_q8_tiled",   [GFORTH, "tests/metal-q8-tiled-r003f2.fs"], True, {}),
    ("r003f3b_metal_bf16",      [GFORTH, "tests/metal-bf16-r003f3b.fs"], True, {}),
    ("r003f4a_metal_graph_fs",  [GFORTH, "tests/metal-exec-graph-r003f4a.fs"], True, {}),
    ("r003f4a_metal_graph_py",  [sys.executable, "-m", "unittest", "tests/test_metal_exec_graph_r003f4a.py"], True, {}),
    ("r003f4b_metal_res_fs",    [GFORTH, "tests/metal-residual-rmsnorm-r003f4b.fs"], True, {}),
    ("r003f4b_metal_res_py",    [sys.executable, "-m", "unittest", "tests/test_metal_residual_rmsnorm_r003f4b.py"], True, {}),
    ("r003f4c3_metal_deltanet", [sys.executable, "-m", "unittest", "tests/test_metal_deltanet_conv1d_r003f4c3.py"], True, {}),
    ("010a1_cli_lifecycle",     [sys.executable, "-m", "unittest", "tests/test_cli_010a1.py"], True, {}),
    ("010c2_dynamic_context",   [sys.executable, "-m", "unittest",
                                   "tests.test_dynamic_context_010c2.TestDynamicContext010C2.test_01_forth_dynamic_tokenizer_reset_and_arch_limits",
                                   "tests.test_dynamic_context_010c2.TestDynamicContext010C2.test_04_cli_dynamic_context_configuration"], True, {}),
    ("010b1_server_json",       [sys.executable, "-m", "unittest", "tests/test_server_json_010b1.py"], True, {}),
    ("010b1_server_http",       [sys.executable, "-m", "unittest", "tests/test_server_http_010b1.py"], True, {}),
    ("010b3_server_reuse",      [sys.executable, "-m", "unittest", "tests/test_server_reuse_010b3.py"], True, {}),
    ("011a_portable_startup",   [sys.executable, "-m", "unittest", "tests/test_portable_startup_011a.py"], False, {}),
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
        env["REVIEW_MODEL"] = MODEL_08B
        env["MODEL_08B"] = MODEL_08B
        env.update(extra_env)
        if use_metal:
            env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        else:
            env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build" / "nonexistent-libdir")
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=420, check=False)
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            stdout = (exc.stdout or b"").decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = (exc.stderr or b"").decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "") + "\nTIMEOUT after 420s"
        dt = time.monotonic() - t0
        passed = (rc == 0 and not timed_out)
        all_pass = all_pass and passed
        skipped_tests = sum(int(x) for x in re.findall(r"skipped=(\d+)", stdout + "\n" + stderr))
        results.append({
            "name": name,
            "cmd": " ".join(cmd),
            "metal_enabled": use_metal,
            "returncode": rc,
            "elapsed_s": round(dt, 2),
            "passed": passed,
            "timed_out": timed_out,
            "skipped_tests": skipped_tests,
        })
        log_parts.append(f"=== {name} passed={passed} rc={rc} dt={dt:.2f}s ===\n{stdout}\n{stderr}")
        print(f"[{name:26s}] passed={passed} rc={rc} dt={dt:.2f}s", flush=True)

    (EV / "focused-regressions.log").write_text("\n".join(log_parts) + "\n")
    (EV / "focused-regressions.json").write_text(json.dumps({
        "all_pass": all_pass,
        "count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": sum(1 for r in results if not r["passed"]),
        "skipped_count": sum(r.get("skipped_tests", 0) for r in results),
        "results": results,
    }, indent=2) + "\n")
    print(f"FOCUSED_REGRESSIONS all_pass={all_pass} passed={sum(1 for r in results if r['passed'])}/{len(results)}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
