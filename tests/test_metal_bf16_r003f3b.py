"""Durable Python regression tests for R003.F.3B Metal BF16 backend."""
from __future__ import annotations
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
METAL_DYLIB = ROOT / "build/libforthbrain_metal.dylib"


class TestMetalBf16R003F3B(unittest.TestCase):
    @unittest.skipUnless(MODEL_08B.exists() and METAL_DYLIB.exists(), "0.8B model or Metal dylib missing")
    def test_contract_modes_and_lifecycle(self) -> None:
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(ROOT / "build/tmp/r003f3b"),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "FORTHBRAIN_QWEN35_08B": str(MODEL_08B),
        })
        (ROOT / "build/tmp/r003f3b").mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [GFORTH, str(ROOT / "tests/metal-bf16-r003f3b.fs")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("PASS metal-bf16-r003f3b", res.stdout)

    def test_cpu_portable_without_metal(self) -> None:
        empty = ROOT / "build/tmp/r003f3b/no-metal-lib"
        empty.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(ROOT / "build/tmp/r003f3b"),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(empty),
            "FORTHBRAIN_CONFIG": "portable",
        })
        res = subprocess.run(
            [GFORTH, "-e", 'require forthbrain.fs ." CPU_OK " fb-gpu-live-buffers 0 .r cr bye'],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("CPU_OK 0", res.stdout)


if __name__ == "__main__":
    unittest.main()
