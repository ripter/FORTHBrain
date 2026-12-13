"""FORTHBrain 009I.4R.3 — pool exception-safety regression driver.

Every Forth probe runs in a subprocess with a hard timeout so that a failed
implementation (e.g. a worker-side exception that hangs the dispatcher, or a
pool lock left busy) cannot hang the broad suite: the timeout asserts failure
instead of blocking discovery forever.
"""

import os
import subprocess
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

ENV = dict(
    os.environ,
    PATH=f"{Path(fb_config.resolve_gforth(fast=True)).parent}:{os.environ.get('PATH', '')}",
    TERM="xterm-256color",
    FORTHBRAIN_LIBDIR=str(BUILD),
    XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
    PYTHONDONTWRITEBYTECODE="1",
)
FORTH = "gforth-fast"

# Model-free probes: a regression here is fast and must not hang either.
# The SmolLM2 probe runs real 30-layer prefills and allows more time.
PROBES = {
    "pool_exception_safety": {
        "script": "tests/pool-exception-safety-009i4r3.fs",
        "marker": "009I4R3_POOL_EXCEPTION_SAFETY_OK",
        "timeout": 180,
    },
    "worker_exception": {
        "script": "tests/pool-worker-exception-009i4r3.fs",
        "marker": "009I4R3_WORKER_EXCEPTION_OK",
        "timeout": 180,
    },
    "partition_compat": {
        "script": "tests/pool-partition-compat-009i4r3.fs",
        "marker": "009I4R3_PARTITION_COMPAT_OK",
        "timeout": 180,
    },
    "chat_history_bytes": {
        "script": "tests/chat-history-bytes-009i4r3.fs",
        "marker": "009I4R3_CHAT_HISTORY_BYTES_OK",
        "timeout": 60,
    },
    "worker_exception_smollm2": {
        "script": "tests/pool-worker-exception-smollm2-009i4r3.fs",
        "marker": "009I4R3_SMOLLM_WORKER_EXCEPTION_OK",
        "timeout": 400,
    },
    "qwen35_worker_reuse": {
        "script": "tests/qwen35-worker-reuse-009i4r3.fs",
        "marker": "009I4R3_QWEN35_WORKER_REUSE_OK",
        "timeout": 900,
    },
}


def run_probe(name: str) -> tuple[bool, str]:
    spec = PROBES[name]
    try:
        p = subprocess.run(
            [FORTH, spec["script"]],
            cwd=ROOT,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=spec["timeout"],
        )
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {spec['timeout']} s (implied hang)"
    out = p.stdout + p.stderr
    ok = p.returncode == 0 and spec["marker"] in out
    detail = out[-1200:] if ok else out[-4000:]
    return ok, f"exit={p.returncode} {detail}"


class TestPoolSafety009I4R3(unittest.TestCase):
    def test_01_pool_exception_safety(self):
        ok, detail = run_probe("pool_exception_safety")
        self.assertTrue(ok, detail)

    def test_02_worker_side_exception_containment(self):
        ok, detail = run_probe("worker_exception")
        self.assertTrue(ok, detail)

    def test_03_partition_compat(self):
        ok, detail = run_probe("partition_compat")
        self.assertTrue(ok, detail)

    def test_04_chat_history_bytes(self):
        ok, detail = run_probe("chat_history_bytes")
        self.assertTrue(ok, detail)

    @unittest.skipUnless(
        (BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf").is_file(),
        "SmolLM2 fixture required",
    )
    def test_05_worker_exception_smollm2(self):
        ok, detail = run_probe("worker_exception_smollm2")
        self.assertTrue(ok, detail)

    @unittest.skipUnless(
        Path("../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf").resolve().is_file(),
        "Qwen3.5-0.8B fixture required",
    )
    def test_06_qwen35_worker_reuse(self):
        ok, detail = run_probe("qwen35_worker_reuse")
        self.assertTrue(ok, detail)


if __name__ == "__main__":
    unittest.main()
