"""011A — Durable portability and configuration tests (RB-3)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import sys as _fb_sys

if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

ROOT = fb_config.ROOT
GFORTH_FAST = fb_config.resolve_gforth(fast=True)


class TestConfigPortability011A(unittest.TestCase):
    def test_01_no_developer_paths_outside_experiments(self):
        # Detect real developer home paths (/Users/<name>) while allowing the
        # anonymized placeholder form /Users/<user> and documentation ellipses.
        pattern = r"/Users/[A-Za-z0-9]"
        res = subprocess.run(
            ["git", "grep", "-l", "-E", pattern, "--", ":!experiments/"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        # git grep returns 1 when no matches exist (desired)
        self.assertEqual(
            res.returncode, 1,
            f"Developer-specific path found outside experiments/:\n{res.stdout}",
        )

    def test_02_models_dir_override_and_missing_optional_skip(self):
        with tempfile.TemporaryDirectory(prefix="fb-011a-cfg-") as td:
            fake_models = Path(td) / "models"
            fake_models.mkdir()
            fake_q08 = fake_models / fb_config.QWEN08B_FILENAME
            fake_q08.write_bytes(b"stub")

            old_env = dict(os.environ)
            try:
                os.environ["FORTHBRAIN_MODELS_DIR"] = str(fake_models)
                os.environ.pop("FORTHBRAIN_QWEN35_08B", None)
                os.environ.pop("FORTHBRAIN_QWEN38_27B", None)
                self.assertEqual(fb_config.qwen08b_model(), fake_q08)
                self.assertEqual(
                    fb_config.qwen27b_model(),
                    fake_models / fb_config.QWEN27B_FILENAME,
                )
                with self.assertRaises(unittest.SkipTest) as ctx:
                    fb_config.require_qwen27b()
                self.assertIn("FORTHBRAIN_QWEN38_27B", str(ctx.exception))
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_03_forth_test_paths_env_resolution(self):
        code = (
            "require tests/test-paths.fs\n"
            ".\" SMOL=\" fb-test-smollm2$ type cr\n"
            ".\" Q08=\" fb-test-qwen08b$ type cr\n"
            ".\" Q27=\" fb-test-qwen27b$ type cr\n"
            "depth . fdepth . cr bye\n"
        )
        with tempfile.TemporaryDirectory(prefix="fb-011a-tp-") as td:
            custom_dir = Path(td) / "models"
            custom_dir.mkdir()
            stub_smol = custom_dir / fb_config.SMOLLM2_FILENAME
            stub_smol.write_bytes(b"stub")
            env = fb_config.default_env()
            env["FORTHBRAIN_MODELS_DIR"] = str(custom_dir)
            env.pop("FORTHBRAIN_SMOLLM2", None)
            env.pop("FORTHBRAIN_QWEN35_08B", None)
            env["FORTHBRAIN_QWEN38_27B"] = "/tmp/explicit-27b.gguf"
            proc = subprocess.run(
                [GFORTH_FAST, "-e", code],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn(f"SMOL={stub_smol}", proc.stdout)
            if (ROOT / "build" / "models" / fb_config.QWEN08B_FILENAME).exists():
                self.assertIn(f"Q08=build/models/{fb_config.QWEN08B_FILENAME}", proc.stdout)
            else:
                self.assertIn(f"Q08={custom_dir}/{fb_config.QWEN08B_FILENAME}", proc.stdout)
            self.assertIn("Q27=/tmp/explicit-27b.gguf", proc.stdout)
            self.assertIn("0 0", proc.stdout)

        # Also confirm fallback to build/models when FORTHBRAIN_MODELS_DIR lacks SmolLM2
        if (ROOT / "build" / "models" / fb_config.SMOLLM2_FILENAME).exists():
            env2 = fb_config.default_env()
            env2["FORTHBRAIN_MODELS_DIR"] = "/tmp/custom-gguf-dir"
            env2.pop("FORTHBRAIN_SMOLLM2", None)
            proc2 = subprocess.run(
                [GFORTH_FAST, "-e", code],
                cwd=ROOT,
                env=env2,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stdout + proc2.stderr)
            self.assertIn(f"SMOL=build/models/{fb_config.SMOLLM2_FILENAME}", proc2.stdout)


if __name__ == "__main__":
    unittest.main()
