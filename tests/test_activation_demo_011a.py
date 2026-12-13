"""011A — Durable tests for repaired examples/activation-research-demo.fs (RB-4)."""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
import sys as _fb_sys

if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

ROOT = fb_config.ROOT
GFORTH_FAST = fb_config.resolve_gforth(fast=True)


class TestActivationDemo011A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smollm2 = fb_config.require_smollm2()

    def _run_demo(self, *, portable: bool) -> str:
        env = fb_config.default_env(
            cache_dir=ROOT / "build" / "tmp" / "011a" / "gforth-cache",
            portable_core=portable,
        )
        proc = subprocess.run(
            [GFORTH_FAST, "examples/activation-research-demo.fs"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-3000:])
        self.assertIn("Observed blk.22 elem=75 at final prompt token =", out)
        self.assertIn("obs_preserves_logits_bytes_differ=0", out)
        self.assertIn("restored_bytes_differ=0", out)
        self.assertIn("ACT_DEMO_PASS", out)
        return out

    def test_01_activation_demo_portable(self):
        self._run_demo(portable=True)

    def test_02_activation_demo_native_when_built(self):
        fb_config.require_native_lib("libforth_q4q8.dylib")
        self._run_demo(portable=False)


if __name__ == "__main__":
    unittest.main()
