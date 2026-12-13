"""R001.M — focused regression for the recurrent SiLU buffer contract."""
from __future__ import annotations

import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import shutil
import subprocess
import unittest

REPO = Path(__file__).resolve().parents[1]
SMALL = fb_config.qwen08b_model()
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")


class TestR001MSiluBufferContract(unittest.TestCase):
    def test_recurrent_silu_requires_disjoint_buffers(self) -> None:
        if not SMALL.exists():
            self.skipTest("0.8B model unavailable")
        env = os.environ.copy()
        for k in list(env):
            if k.startswith("FB_"):
                del env[k]
        env.pop("FORTHBRAIN_LIBDIR", None)
        env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
        env["FB_SMALL_MODEL"] = str(SMALL)
        proc = subprocess.run(
            [GFORTH, str(REPO / "tests/r001m-silu-buffer-contract.fs")],
            env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"strict SiLU replacement failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn("R001M_SILU_BUFFER_FAILS=0", proc.stdout)
        self.assertIn("R001M_STRICT_CALLS=", proc.stdout)
        self.assertNotIn("FAIL:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
