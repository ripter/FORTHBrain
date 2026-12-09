#!/usr/bin/env python3
"""010C.2.R — run the targeted existing regression tests at HEAD.

Runs the two 010C.1/010C.2 Forth test files and the two focused Python suites.
The full broad regression is intentionally NOT repeated.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
GFORTH = os.environ.get(
    "FORTHBRAIN_GFORTH", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
OUT = ROOT / "build" / "tmp" / "010c2r" / "data" / "targeted-tests.json"


def env() -> dict:
    e = os.environ.copy()
    e["TERM"] = "xterm-256color"
    e["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    e["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
    e["OPENBLAS_NUM_THREADS"] = "1"
    e["PATH"] = "/Users/<user>/local/gforth-1.0.2/bin:" + e.get("PATH", "")
    e.pop("FORTHBRAIN_CHAT_SERIALIZER", None)
    return e


def run(name: str, cmd: list[str], timeout: float) -> dict:
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env(), capture_output=True,
                           text=True, errors="replace", timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        rc, out, err = -1, (exc.stdout or ""), (exc.stderr or "")
    rec = {
        "name": name,
        "command": " ".join(cmd),
        "returncode": rc,
        "duration_s": round(time.time() - t0, 2),
        "tail": (out + "\n" + err)[-3000:],
    }
    print(f"[{name}] rc={rc} dur={rec['duration_s']}s")
    return rec


def main() -> int:
    results = []
    results.append(run("tests/chat-compat-010c1.fs",
                       [GFORTH, str(ROOT / "tests" / "chat-compat-010c1.fs")], 600))
    results.append(run("tests/dynamic-context-010c2.fs",
                       [GFORTH, str(ROOT / "tests" / "dynamic-context-010c2.fs")], 900))
    results.append(run("tests.test_server_compat_010c1",
                       [sys.executable, "-m", "unittest", "-v",
                        "tests.test_server_compat_010c1"], 1800))
    results.append(run("tests.test_dynamic_context_010c2",
                       [sys.executable, "-m", "unittest", "-v",
                        "tests.test_dynamic_context_010c2"], 3600))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"results": results}, indent=1) + "\n")
    for r in results:
        print("=" * 70)
        print(r["name"], "rc=", r["returncode"])
        print(r["tail"][-1500:])
    return 0 if all(r["returncode"] == 0 for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
