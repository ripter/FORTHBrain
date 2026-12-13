#!/usr/bin/env python3
"""010A.1 — CLI-level lifecycle and admission regression.

User-visible behavior changes of this assignment:
  - a degenerate file (valid metadata, unusable tensor layout) is now
    rejected at pre-flight with a model-loading diagnostic (F2), instead of
    failing deep inside the swap with an engine message;
  - ordinary /load performs the full validation once per request (F10);
  - /ops reports the live pool kernels so the qualified strict-parity pool
    is distinguishable from the incumbent pool (F4);
  - the graduated 27B no longer carries an "experimental" notice (F5).
"""
from __future__ import annotations

import os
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
PID_DIR = ROOT / "build/tmp/010a1/pids"

GFORTH = fb_config.resolve_gforth(fast=True)
SMALL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08 = fb_config.qwen08b_model()
QWEN27 = fb_config.qwen27b_model()

from tests.test_model_lifecycle_010a1 import prepare_fixtures  # noqa: E402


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


def run_cli(commands: str, env_extra: dict | None = None,
            timeout: int = 900):
    env = base_env()
    if env_extra:
        env.update(env_extra)
    return bench_pids.run_recorded(
        [GFORTH, str(ROOT / "cli.fs")], env=env, cwd=ROOT,
        pid_dir=PID_DIR, timeout=timeout, task="010a1-cli",
        input_text=commands)


class TestCliLifecycle010A1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = prepare_fixtures()

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_degenerate_file_rejected_at_preflight(self):
        """F2 + F10: /load of a supported-metadata file with an unusable
        tensor layout is refused at pre-flight with a model-loading
        diagnostic; the loaded model survives; /info and /ops stay safe."""
        zero = self.env["FB_AD_ZERO"]
        code, out = run_cli(
            "/load smollm2\n"
            f"/load {zero}\n"
            "/info\n"
            "/ops\n"
            "/strict\n"
            "/workers 2\n"
            "/portable\n"
            "/native\n"
            f"/load {zero}\n"
            "/load smollm2\n"
            "/info\n"
            "/quit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("load failed:", out)
        self.assertIn("required tensor layout", out)
        self.assertNotIn("metadata index out of range", out)
        # a rejected replacement preserves the loaded model; /info and /ops
        # survive
        self.assertIn("status: loaded", out)
        self.assertIn("config:   smollm2-135m", out)
        # recovery load works
        self.assertEqual(out.count("model loaded:"), 2, out)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_pooled_strict_selection_reported_by_ops(self):
        """F4: /ops reports the live pool kernels, so /strict 4 is
        distinguishable from the incumbent pool."""
        code, out = run_cli(
            f"/context 512\n/load {QWEN08}\n"
            "/strict 4\n"
            "/ops\n"
            "/info\n"
            "/strict\n"
            "/ops\n"
            "/quit\n",
            env_extra={"FORTHBRAIN_QWEN35_08B": str(QWEN08)}, timeout=1800)
        self.assertEqual(code, 0, out)
        # pooled strict form: the pool kernels are the qualified ones
        self.assertIn("pool-f16-kernel", out)
        self.assertIn("pool-bf16-kernel", out)
        self.assertIn("r002-f16-f2-pw-ldnp", out)
        self.assertIn("r002-bf16-f2-pw-ldnp", out)
        # the single-worker form publishes the direct op binding
        self.assertIn("op-matvec-bf16", out)

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_27b_cli_notice_graduated(self):
        """F5: the graduated 27B loads without the obsolete
        'experimental:' notice."""
        code, out = run_cli(
            f"/context 128\n/load {QWEN27}\n/quit\n",
            env_extra={"FORTHBRAIN_QWEN35_08B": str(QWEN08)},
            timeout=2400)
        self.assertEqual(code, 0, out)
        self.assertIn("model loaded", out)
        self.assertIn("config=qwen35-27b", out)
        self.assertIn("Qwen3.8-27B active", out)
        self.assertNotIn("experimental: Qwen3.8-27B", out)


if __name__ == "__main__":
    unittest.main()