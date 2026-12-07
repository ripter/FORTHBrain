"""Public loading, graduation and numerical profile/lifecycle regressions.

010A: the Qwen3.8-27B is a supported configuration; the ordinary /load path
now succeeds without the experimental opt-in, and /load-experimental-27b
remains as a deprecated alias to the same mechanism.
"""
import unittest

from tests.qwen35_generation_ref import ROOT, SMALL, TARGET, run_cli, run_fs_file


class TestQwen27bInteractive009I3(unittest.TestCase):
    @unittest.skipUnless(SMALL.is_file() and TARGET.is_file(), "local Qwen Brains required")
    def test_engine_load_and_profile_state(self):
        out = run_fs_file(
            ROOT / "tests/qwen27b-interactive-009i3.fs",
            extra_env={"FB_27B_TEST_MODEL": str(TARGET), "FORTHBRAIN_PORTABLE_CORE": "1"},
            timeout=300,
        )
        self.assertIn("009I3_ENGINE_OK", out)

    @unittest.skipUnless(TARGET.is_file(), "local Qwen3.8-27B Brain required")
    def test_cli_loads_27b_ordinarily_and_via_deprecated_alias(self):
        commands = (
            f"/context 96\n/load {TARGET}\n/load-experimental-27b {TARGET}\n"
            "/thinking\n/thinking off\n/profile reference\n/ops\n"
            "/profile precision\n/context\n/unload\n/load\n/quit\n"
        )
        code, out = run_cli(commands, timeout=180)
        self.assertEqual(code, 0, out)
        # both the ordinary path and the deprecated alias load the 27B,
        # and /load after /unload reloads it
        self.assertEqual(out.count("model loaded:"), 3, out)
        self.assertNotIn("load failed:", out)
        self.assertNotIn("redefined qwen35-arch-", out)
        self.assertIn("deprecated", out)
        self.assertIn("config=qwen35-27b", out)
        self.assertIn("class=supported", out)
        self.assertIn("thinking: on (serializer qwen38-27b)", out)
        self.assertIn("thinking: off", out)
        self.assertRegex(out, r"profile: reference +backend: PORTABLE / CPU +workers: 1")
        self.assertIn("rms-norm-f32-ggml-exact", out)
        self.assertRegex(out, r"profile: precision +backend: .+ +workers: 1")
        self.assertIn("context_used=0  capacity=96", out)
