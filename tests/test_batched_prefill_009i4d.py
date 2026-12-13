"""Experiment 009I.4D — Focused batched prefill contract, kernel, and integration tests."""
from __future__ import annotations

import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import re
import shutil
import subprocess
import unittest

from tests.test_terminal_rendering_009i3a1 import VisualPtyCli

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SMALL = fb_config.qwen08b_model()
BIG27 = fb_config.qwen27b_model()
SMOLLM = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GFORTH = (
    shutil.which("gforth-fast")
    or fb_config.resolve_gforth(fast=True)
)


def make_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{Path(fb_config.resolve_gforth(fast=True)).parent}:{env.get('PATH', '')}"
    env["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    env["FORTHBRAIN_LIBDIR"] = str(BUILD)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    if extra_env:
        env.update(extra_env)
    return env


def run_forth_file(path: Path, extra_env: dict[str, str] | None = None, timeout: int = 600) -> str:
    proc = subprocess.run(
        [GFORTH, str(path)],
        cwd=ROOT,
        env=make_env(extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={proc.returncode}\n{out[-6000:]}")
    return out


def run_cli(commands: str, extra_env: dict[str, str] | None = None, timeout: int = 180) -> tuple[int, str]:
    proc = subprocess.run(
        [GFORTH, "cli.fs"],
        cwd=ROOT,
        env=make_env(extra_env),
        input=commands,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout + proc.stderr


class TestBatchedPrefill009I4D(unittest.TestCase):
    def test_01_batch_operation_contract_portable(self):
        out = run_forth_file(ROOT / "tests/batch-ops-contract-009i4d.fs")
        self.assertIn("009I4D_BATCH_CONTRACT_OK", out)

    def test_02_native_batched_gemm_exactness(self):
        out = run_forth_file(ROOT / "tests/gemm-native-009i4d.fs")
        self.assertIn("009I4D_NATIVE_GEMM_OK", out)

    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_03_smollm2_sequential_fallback_and_interventions(self):
        out = run_forth_file(ROOT / "tests/batched-prefill-smollm2-009i4d.fs")
        self.assertIn("009I4D_SMOLLM2_REGRESSION_OK", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_04_qwen08b_comprehensive_batched_prefill_correctness(self):
        out = run_forth_file(ROOT / "tests/batched-prefill-qwen08b-009i4d.fs", timeout=600)
        self.assertIn("009I4D_QWEN08B_INTEGRATION_OK", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_05_cli_batch_command_env_and_stats_observability(self):
        cmds = (
            "/stats on\n"
            "/batch\n"
            "/workers 8\n"
            "/load qwen35-0.8b\n"
            "/thinking off\n"
            "/temperature 0\n"
            "/max-tokens 4\n"
            "Say OK.\n"
            "/batch 8\n"
            "/context\n"
            "What is 2+2?\n"
            "/batch seq\n"
            "/quit\n"
        )
        rc, out = run_cli(cmds)
        self.assertEqual(rc, 0, out[-4000:])
        self.assertIn("batch_size: 1 (mode: sequential)", out)
        self.assertIn("batch_size: 8 (mode: batched)", out)
        self.assertIn("batch_size=8", out)

        stats_lines = [ln for ln in out.splitlines() if ln.startswith("stats: ")]
        self.assertEqual(len(stats_lines), 2, stats_lines)
        self.assertIn("batch=1/1(batch-size-1)", stats_lines[0])
        self.assertRegex(stats_lines[1], r"batch=[2-8]/8\b")
        self.assertNotIn("(", stats_lines[1].split("batch=")[1])

        rc_env, out_env = run_cli(
            "/batch\n/quit\n",
            extra_env={"FORTHBRAIN_BATCH_SIZE": "8"},
        )
        self.assertEqual(rc_env, 0, out_env[-2000:])
        self.assertIn("batch_size: 8 (mode: batched)", out_env)

    def test_06_pty_batch_autocomplete(self):
        cli = VisualPtyCli(
            rows=24,
            cols=80,
            extra_env={
                "TERM": "xterm-256color",
                "PATH": f"{Path(fb_config.resolve_gforth(fast=True)).parent}:{os.environ.get('PATH', '')}",
            },
        )
        try:
            cli.wait_for_prompt(timeout=10.0)
            cli.send("/ba")
            cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /ba")
            prow = cli.screen.cur_row
            cli.wait_for_screen(
                lambda s: s.row_text(prow + 1).startswith("> /batch "),
                timeout=5.0,
            )
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /batch" and s.cur_col == 11,
                timeout=5.0,
            )
            cli.send("8\r")
            cli.wait_for_screen(
                lambda s: any("batch_size: 8" in ln for ln in s.lines()),
                timeout=5.0,
            )
            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()), timeout=10.0)
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    @unittest.skipUnless(BIG27.is_file(), "local Qwen3.8-27B Brain required")
    def test_07_qwen27b_batched_prefill_zero_byte_diff(self):
        out = run_forth_file(ROOT / "tests/batched-prefill-qwen27b-009i4d.fs", timeout=300)
        self.assertIn("009I4D_QWEN27B_INTEGRATION_OK", out)


if __name__ == "__main__":
    unittest.main()
