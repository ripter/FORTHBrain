#!/usr/bin/env python3
"""Durable unittest regression suite for R003.F.4B GPU-resident residuals & RMSNorm."""
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
))
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


class TestMetalResidualRmsnormR003F4B(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env.update(extra)
        return env

    def test_cpu_only_startup_without_metal_dylib(self):
        script = (
            "require forthbrain.fs\n"
            "fb-gpu-graph-mode$ type cr\n"
            ".\" CPU_ONLY_R003F4B_OK\" cr bye\n"
        )
        proc = subprocess.run(
            [GFORTH, "-e", script],
            cwd=str(ROOT),
            env=self._env(FORTHBRAIN_LIBDIR=str(ROOT / "build" / "nonexistent-libdir")),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("CPU_ONLY_R003F4B_OK", proc.stdout)

    def test_metal_residual_rmsnorm_08b_regression(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        proc = subprocess.run(
            [GFORTH, "tests/metal-residual-rmsnorm-r003f4b.fs"],
            cwd=str(ROOT),
            env=self._env(FORTHBRAIN_QWEN35_08B=str(MODEL_08B)),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS metal-residual-rmsnorm-r003f4b", proc.stdout)


if __name__ == "__main__":
    unittest.main()
