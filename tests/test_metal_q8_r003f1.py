"""Durable unittest wrapper for R003.F.1 Metal Q8_0 decode optimization."""
from __future__ import annotations
import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
METAL_LIB = ROOT / "build/libforthbrain_metal.dylib"
GFORTH = os.environ.get(
    "FORTHBRAIN_GFORTH",
    shutil.which("gforth-fast") or str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"),
)


class TestMetalQ8OptR003F1(unittest.TestCase):
    @unittest.skipUnless(METAL_LIB.exists(), "build/libforthbrain_metal.dylib not built")
    @unittest.skipUnless(Path(GFORTH).exists(), "gforth-fast not available")
    def test_projection_parity_and_kernel_switch(self) -> None:
        env = os.environ.copy()
        env.pop("FORTHBRAIN_METAL_FAIL", None)
        tmp = ROOT / "build/tmp/r003f1"
        tmp.mkdir(parents=True, exist_ok=True)
        env.update({
            "TMPDIR": str(tmp),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        })
        proc = subprocess.run(
            [GFORTH, "tests/metal-q8-opt-r003f1.fs"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("PASS metal-q8-opt-r003f1", proc.stdout)


if __name__ == "__main__":
    unittest.main()
