"""Experiment 009I.4A — worker scaling, parallel SSM, tensor-ID cache, and CLI /workers tests."""
from __future__ import annotations

import hashlib
import subprocess
import unittest

from tests.qwen35_generation_ref import GFORTH, ROOT, SMALL, TARGET, env, run_cli, run_fs_file
from tests.test_terminal_rendering_009i3a1 import VisualPtyCli

START_COMMIT = "a274cdd172e5ead376b6e01148ff2d8d3af7863b"
DRAFT_HASHES = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


class TestPerformance009I4A(unittest.TestCase):
    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_01_engine_worker_lifecycle_and_bit_exact_parallel_ssm(self):
        out = run_fs_file(
            ROOT / "tests/performance-009i4a.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(ROOT / "build")},
            timeout=180,
        )
        self.assertIn("009I4A_ENGINE_OK", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_02_env_forthbrain_workers_and_cli_workers_command(self):
        commands = (
            "/workers\n"
            "/workers 6\n"
            f"/load {SMALL}\n"
            "/info\n"
            "/ops\n"
            "/profile reference\n"
            "/workers\n"
            "/profile precision\n"
            "/workers\n"
            "/max-tokens 6\n"
            "/temperature 0\n"
            "Hi\n"
            "/workers 1\n"
            "/ops\n"
            "/quit\n"
        )
        rc, out = run_cli(commands, timeout=180)
        self.assertEqual(rc, 0, out[-4000:])
        self.assertIn("workers: 1\n", out)
        self.assertIn("workers: 1 (configured: 6)", out)
        self.assertIn("workers: 6", out)
        self.assertIn("op-ssm-delta     -> pool-ssm-delta", out)
        self.assertIn("op-ssm-conv      -> pool-ssm-conv", out)
        self.assertIn("Hello! How can I", out)
        self.assertIn("op-ssm-delta     -> ssm-delta-f32-native", out)

        rc_env, out_env = run_cli(
            f"/load {SMALL}\n/workers\n/quit\n",
            extra_env={"FORTHBRAIN_WORKERS": "4"},
            timeout=120,
        )
        self.assertEqual(rc_env, 0, out_env[-2000:])
        self.assertIn("workers: 4", out_env)

    def test_03_pty_workers_autocomplete(self):
        cli = VisualPtyCli(rows=24, cols=80)
        try:
            cli.wait_for_prompt(timeout=10.0)
            cli.send("/wo")
            cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /wo")
            prow = cli.screen.cur_row
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> /workers "))
            cli.send("\r")
            cli.wait_for_screen(lambda s: s.row_text(prow) == "fb> /workers" and s.cur_col == 13)
            self.assertTrue(cli.screen.row_text(prow + 1).startswith("> 1 "))
            cli.send("10\r")
            cli.wait_for_screen(
                lambda s: any("workers: 1 (configured: 10)" in ln for ln in s.lines()),
                timeout=5.0,
            )
            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()), timeout=10.0)
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()

    @unittest.skipUnless(TARGET.is_file(), "local Qwen3.8-27B Brain required")
    def test_04_target_27b_scratch_and_1w_vs_10w_bit_identity(self):
        script = f"""
require {ROOT / 'forthbrain.fs'}
: run-27b-chk ( -- )
  fb-use-native
  10 fb-set-workers
  s" {TARGET}" 64 fb-open-experimental-27b
  fb-worker-count 10 = 0= if s" expected 10 workers" exception throw then
  s" q35m-recurrent-scratch-bytes" evaluate 650240 = 0= if s" 27B rec scratch changed" exception throw then
  s" q35m-block-scratch-bytes" evaluate 485440 = 0= if s" 27B full scratch changed" exception throw then
  fb-model-vocab 4 * allocate throw {{ lo10 }}
  fb-model-vocab 4 * allocate throw {{ lo1 }}
  5120 4 * allocate throw {{ hi10 }}
  5120 4 * allocate throw {{ hi1 }}
  fb-reset
  760 lo10 arch-step
  s" q35m-hidden" evaluate drop hi10 5120 4 * move
  1 fb-set-workers
  fb-reset
  760 lo1 arch-step
  s" q35m-hidden" evaluate drop hi1 5120 4 * move
  hi10 5120 4 * hi1 5120 4 * compare 0<> if s" 27B hidden mismatch" exception throw then
  lo10 fb-model-vocab 4 * lo1 fb-model-vocab 4 * compare 0<> if s" 27B logits mismatch" exception throw then
  lo10 fb-model-vocab sample-greedy 2614 = 0= if s" 27B top1 mismatch" exception throw then
  lo10 free throw lo1 free throw hi10 free throw hi1 free throw
  fb-close ;
run-27b-chk
." 009I4A_27B_BIT_EXACT_OK" cr
bye
"""
        proc = subprocess.run(
            [GFORTH, "-e", script],
            cwd=ROOT,
            env=env({"FORTHBRAIN_LIBDIR": str(ROOT / "build")}),
            capture_output=True,
            text=True,
            timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-4000:])
        self.assertIn("009I4A_27B_BIT_EXACT_OK", out)

    def test_05_historical_archives_and_recovery_drafts_unchanged(self):
        diff = subprocess.run(
            [
                "git", "diff", "--diff-filter=MDR", "--name-only", START_COMMIT, "--",
                "experiments", ":(exclude)experiments/009i4a-performance-characterization",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(diff.stdout.strip(), "")
        for rel, expected in DRAFT_HASHES.items():
            p = ROOT / rel
            if p.exists():
                actual = hashlib.sha256(p.read_bytes()).hexdigest()
                self.assertEqual(actual, expected, rel)


if __name__ == "__main__":
    unittest.main()
