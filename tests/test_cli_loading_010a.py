#!/usr/bin/env python3
"""010A — CLI-level unified loading tests.

Verifies the user-facing /load workflow (names, paths with spaces, reload,
failure diagnostics), the deprecation of /load-experimental-27b as an alias
to the same mechanism, the /strict qualified-kernel configuration path, model
information via /info, and the /help surface. Uses the SmolLM2 reference
Brain and the optional 0.8B model; the 27B CLI path is covered by the heavy
010A archive validation.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)
PID_DIR = ROOT / "build/tmp/010a/pids"

GFORTH = fb_config.resolve_gforth(fast=True)
SMALL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08 = fb_config.qwen08b_model()


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-010")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_WORKERS", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def run_cli(commands: str, env_extra: dict | None = None, timeout: int = 900):
    env = base_env()
    if env_extra:
        env.update(env_extra)
    return bench_pids.run_recorded(
        [GFORTH, str(ROOT / "cli.fs")], env=env, cwd=ROOT,
        pid_dir=PID_DIR, timeout=timeout, task="010a-cli",
        input_text=commands)


class TestCliLoading010A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # a symlinked model path containing spaces
        cls.link_dir = ROOT / "build/tmp/010a/tests/cli-link"
        cls.link_dir.mkdir(parents=True, exist_ok=True)
        cls.spaced = cls.link_dir / "my brain model.gguf"
        try:
            cls.spaced.unlink()
        except FileNotFoundError:
            pass
        cls.spaced.symlink_to(SMALL)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_load_info_generate_unload_reload(self):
        code, out = run_cli(
            "/load smollm2\n/info\n/temperature 0\nHello\n/unload\n/load\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("model loaded", out)
        self.assertIn("class=supported", out)
        self.assertIn("config=smollm2-135m", out)
        self.assertIn("support:  supported", out)
        self.assertIn("unloaded", out)
        self.assertEqual(out.count("model loaded:"), 2, out)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_path_with_spaces(self):
        code, out = run_cli(f"/load {self.spaced}\n/info\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("model loaded", out)
        self.assertIn("config=smollm2-135m", out)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_load_failure_diagnostic(self):
        code, out = run_cli("/load /definitely/not/a/model.gguf\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("load failed:", out)
        self.assertIn("file not found", out)
        self.assertNotIn("model loaded:", out)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_legacy_alias_deprecated_but_functional(self):
        code, out = run_cli(
            f"/load-experimental-27b {SMALL}\n/info\n/unload\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("deprecated", out)
        self.assertIn("model loaded", out)
        self.assertIn("config=smollm2-135m", out)

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_strict_configuration_command(self):
        code, out = run_cli(
            "/load smollm2\n/strict\n/ops\n/workers 2\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("strict-parity kernels selected", out)
        # /ops still lists the live bindings
        self.assertIn("matvec-q4-q8", out)

    def test_help_surface(self):
        code, out = run_cli("/help\n/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("/load", out)
        self.assertIn("/strict", out)
        self.assertIn("deprecated alias", out)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_load_qwen08_by_path_and_unload(self):
        code, out = run_cli(
            f"/context 512\n/load {QWEN08}\n/info\n/unload\n/quit\n",
            env_extra={"FORTHBRAIN_QWEN35_08B": str(QWEN08)})
        self.assertEqual(code, 0, out)
        self.assertIn("model loaded", out)
        self.assertIn("config=qwen35-0.8b", out)
        self.assertIn("class=supported", out)
        self.assertIn("unloaded", out)


if __name__ == "__main__":
    unittest.main()
