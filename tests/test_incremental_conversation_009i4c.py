"""Experiment 009I.4C — Incremental conversation state reuse correctness and CLI tests."""
from __future__ import annotations

import re
import unittest

from tests.qwen35_generation_ref import ROOT, SMALL, run_cli, run_fs_file, run_gforth
from tests.test_terminal_rendering_009i3a1 import VisualPtyCli

SMOLLM = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"


class TestIncrementalConversation009I4C(unittest.TestCase):
    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_01_smollm2_incremental_correctness_and_invalidation(self):
        out = run_fs_file(
            ROOT / "tests/incremental-smollm2-009i4c.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(ROOT / "build")},
            timeout=180,
        )
        self.assertIn("009I4C_SMOLLM2_CORRECTNESS_OK", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_02_qwen08b_incremental_correctness_and_invalidation(self):
        out = run_fs_file(
            ROOT / "tests/incremental-qwen08b-009i4c.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(ROOT / "build")},
            timeout=300,
        )
        self.assertIn("009I4C_QWEN08B_CORRECTNESS_OK", out)

    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_03_cli_incremental_stats_reuse_command_and_env(self):
        commands = (
            "/stats on\n"
            "/reuse\n"
            "/load smollm2\n"
            "/max-tokens 4\n"
            "/temperature 0\n"
            "Remember COBALT.\n"
            "What is 2+2?\n"
            "/reuse off\n"
            "Name a color.\n"
            "/reuse on\n"
            "/context\n"
            "/new\n"
            "Hello again.\n"
            "/system You are concise.\n"
            "Hi.\n"
            "/forth\n"
            "chat-resume\n"
            "After forth.\n"
            "/quit\n"
        )
        rc, out = run_cli(
            commands,
            extra_env={"FORTHBRAIN_LIBDIR": str(ROOT / "build")},
            timeout=180,
        )
        self.assertEqual(rc, 0, out[-4000:])
        self.assertIn("state_reuse: on", out)
        self.assertIn("state_reuse: off", out)
        self.assertIn("state_reuse=1", out)

        stats_lines = [ln for ln in out.splitlines() if ln.startswith("stats: ")]
        self.assertEqual(len(stats_lines), 6, stats_lines)
        # Turn 1: empty-state full replay
        self.assertIn("reused=0", stats_lines[0])
        self.assertIn("replay=full(empty-state)", stats_lines[0])
        # Turn 2: exact-prefix incremental reuse
        self.assertRegex(stats_lines[1], r"reused=[1-9]\d* new_prompt=[1-9]\d* replay=incremental")
        # Turn 3: /reuse off -> reuse-disabled full replay
        self.assertIn("reused=0", stats_lines[2])
        self.assertIn("replay=full(reuse-disabled)", stats_lines[2])
        # Turn 4: after /new -> empty-state
        self.assertIn("reused=0", stats_lines[3])
        self.assertIn("replay=full(empty-state)", stats_lines[3])
        # Turn 5: after /system -> empty-state
        self.assertIn("reused=0", stats_lines[4])
        self.assertIn("replay=full(empty-state)", stats_lines[4])
        # Turn 6: after /forth + chat-resume -> empty-state
        self.assertIn("reused=0", stats_lines[5])
        self.assertIn("replay=full(empty-state)", stats_lines[5])

        # Verify FORTHBRAIN_STATE_REUSE=0 disables reuse at startup
        rc_env, out_env = run_cli(
            "/stats on\n/reuse\n/load smollm2\n/max-tokens 2\n/temperature 0\nHi\nNext\n/quit\n",
            extra_env={
                "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
                "FORTHBRAIN_STATE_REUSE": "0",
            },
            timeout=120,
        )
        self.assertEqual(rc_env, 0, out_env[-3000:])
        self.assertIn("state_reuse: off", out_env)
        env_stats = [ln for ln in out_env.splitlines() if ln.startswith("stats: ")]
        self.assertEqual(len(env_stats), 2, env_stats)
        self.assertIn("replay=full(reuse-disabled)", env_stats[1])

    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_04_progress_reflects_actual_new_prompt_tokens(self):
        script = f"""
require {ROOT / 'forthbrain.fs'}
require {ROOT / 'src/chat-session.fs'}
Variable p-total  0 p-total !
Variable p-last   0 p-last !
: cb ( phase done total -- )
  rot PROGRESS-PREFILL = if p-total ! p-last ! else 2drop then ;
Create msg 4096 allot
Create ids 128 cells allot
Create asst 512 allot
: run-prog ( -- )
  s" {SMOLLM}" 128 fb-open
  s" smollm2" chat-select-id drop
  chat-init
  s" Keep brief." chat-system!
  fb-sampler-greedy 0 fb-set-stream
  ['] cb fb-set-progress
  0 s" Hi" chat-add
  msg 4096 chat-build msg swap ids 128 fb-tokenize {{ np1 }}
  ids np1 3 fb-generate-tokens-incremental {{ ng1 }}
  ." T1_TOTAL=" p-total @ . ." T1_NEW=" fb-last-new-prompt-tokens . cr
  p-total @ np1 = 0= if s" t1 progress total mismatch" exception throw then
  fb-stop-reason GEN-STOP-EOG = if ng1 1- else ng1 then {{ ntext }}
  cgen-out-ids ntext asst 512 fb-decode {{ alen }}
  1 asst alen chat-add
  0 s" Next" chat-add
  msg 4096 chat-build msg swap ids 128 fb-tokenize {{ np2 }}
  0 p-total ! 0 p-last !
  ids np2 3 fb-generate-tokens-incremental drop
  ." T2_TOTAL=" p-total @ . ." T2_NEW=" fb-last-new-prompt-tokens . ." T2_REUSED=" fb-last-reused-tokens . cr
  p-total @ fb-last-new-prompt-tokens = 0= if s" t2 progress total != new_prompt" exception throw then
  p-last @ fb-last-new-prompt-tokens = 0= if s" t2 progress done != new_prompt" exception throw then
  fb-last-reused-tokens 0> 0= if s" t2 expected nonzero reused" exception throw then
  fb-progress-off
  fb-close ;
run-prog
." 009I4C_PROGRESS_OK" cr
bye
"""
        out = run_gforth(
            script,
            extra_env={"FORTHBRAIN_LIBDIR": str(ROOT / "build")},
            timeout=120,
        )
        self.assertIn("009I4C_PROGRESS_OK", out)

    def test_05_pty_reuse_autocomplete(self):
        cli = VisualPtyCli(rows=24, cols=80, extra_env={"TERM": "xterm-256color"})
        try:
            cli.wait_for_prompt(timeout=10.0)
            cli.send("/re")
            cli.wait_for_screen(lambda s: s.row_text(s.cur_row) == "fb> /re")
            prow = cli.screen.cur_row
            cli.wait_for_screen(
                lambda s: s.row_text(prow + 1).startswith("> /reuse "),
                timeout=5.0,
            )
            cli.send("\r")
            cli.wait_for_screen(
                lambda s: s.row_text(prow) == "fb> /reuse" and s.cur_col == 11,
                timeout=5.0,
            )
            cli.wait_for_screen(
                lambda s: s.row_text(prow + 1).startswith("> on "),
                timeout=5.0,
            )
            cli.send("off\r")
            cli.wait_for_screen(
                lambda s: any("state_reuse: off" in ln for ln in s.lines()),
                timeout=5.0,
            )
            cli.send("/quit\r")
            cli.wait_for_screen(lambda s: any("unloaded" in ln for ln in s.lines()), timeout=10.0)
            self.assertEqual(cli.proc.wait(timeout=10), 0)
        finally:
            cli.close()


if __name__ == "__main__":
    unittest.main()
