"""Public experimental opt-in and numerical profile/lifecycle regressions."""
import unittest

from tests.qwen35_generation_ref import ROOT, SMALL, TARGET, run_cli, run_fs_file


class TestQwen27bInteractive009I3(unittest.TestCase):
    @unittest.skipUnless(SMALL.is_file() and TARGET.is_file(), "local Qwen Brains required")
    def test_engine_opt_in_and_profile_state(self):
        out = run_fs_file(
            ROOT / "tests/qwen27b-interactive-009i3.fs",
            extra_env={"FB_27B_TEST_MODEL": str(TARGET), "FORTHBRAIN_PORTABLE_CORE": "1"},
            timeout=300,
        )
        self.assertIn("009I3_ENGINE_OK", out)

    @unittest.skipUnless(TARGET.is_file(), "local Qwen3.8-27B Brain required")
    def test_cli_experimental_load_requires_opt_in_each_time(self):
        commands = (
            f"/context 96\n/load {TARGET}\n/load-experimental-27b {TARGET}\n"
            "/thinking\n/thinking off\n/profile reference\n/ops\n"
            "/profile precision\n/context\n/unload\n/load\n/quit\n"
        )
        code, out = run_cli(commands, timeout=180)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("model loaded:"), 1, out)
        self.assertEqual(out.count("load failed: qwen35: unsupported configuration"), 2, out)
        self.assertNotIn("redefined qwen35-arch-", out)
        self.assertIn("experimental=Qwen3.8-27B", out)
        self.assertIn("thinking: on (serializer qwen38-27b)", out)
        self.assertIn("thinking: off", out)
        self.assertRegex(out, r"profile: reference +backend: PORTABLE / CPU +workers: 1")
        self.assertIn("rms-norm-f32-ggml-exact", out)
        self.assertRegex(out, r"profile: precision +backend: .+ +workers: 1")
        self.assertIn("context_used=0  capacity=96", out)
