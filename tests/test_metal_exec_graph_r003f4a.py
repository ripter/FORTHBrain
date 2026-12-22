#!/usr/bin/env python3
"""Durable pytest/unittest regression suite for R003.F.4A Metal execution graph."""
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
))


class TestMetalExecGraphR003F4A(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env.update(extra)
        return env

    def test_cpu_only_startup_without_metal_dylib(self):
        script = (
            "require forthbrain.fs\n"
            "fb-gpu-graph-mode$ type cr\n"
            "fb-gpu-graph-chains . cr\n"
            "fb-gpu-graph-saved-waits . cr\n"
            "fb-gpu-graph-barriers . cr\n"
            ".\" CPU_ONLY_OK\" cr bye\n"
        )
        proc = subprocess.run(
            ["gforth", "-e", script],
            cwd=str(ROOT),
            env=self._env(FORTHBRAIN_LIBDIR=str(ROOT / "build" / "nonexistent-libdir")),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("CPU_ONLY_OK", proc.stdout)

    def test_metal_exec_graph_08b_regression(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        proc = subprocess.run(
            ["gforth", "tests/metal-exec-graph-r003f4a.fs"],
            cwd=str(ROOT),
            env=self._env(FORTHBRAIN_QWEN35_08B=str(MODEL_08B)),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS metal-exec-graph-r003f4a", proc.stdout)


if __name__ == "__main__":
    unittest.main()
