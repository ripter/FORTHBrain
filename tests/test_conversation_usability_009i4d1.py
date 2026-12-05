"""Experiment 009I.4D.1 — dynamic conversation history, interactive limits, UTF-8."""
from __future__ import annotations

import re
import unittest

from tests.qwen35_generation_ref import BUILD, SMALL, run_cli, run_fs_file


class TestConversationUsability009I4D1(unittest.TestCase):
    def test_01_dynamic_history_cleanup_and_allocation_failure(self):
        out = run_fs_file(
            BUILD.parent / "tests/dynamic-history-009i4d1.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=120,
        )
        self.assertIn("009I4D1_DYNAMIC_HISTORY_OK", out)
        self.assertIn("DYNAMIC_HISTORY_TURNS=24", out)
        self.assertIn("ALLOC_FAILURE_SAFE=1", out)
        self.assertIn("CLEAR_RELEASES=1", out)
        self.assertIn("QWEN38_TRANSIENT_RELEASED=1", out)
        m = re.search(r"HISTORY_BYTES=(\d+) BUILD_BYTES=(\d+)", out)
        self.assertIsNotNone(m, out)
        self.assertGreaterEqual(int(m.group(1)), 120000)
        self.assertGreater(int(m.group(2)), int(m.group(1)))
        self.assertNotIn("history full", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_02_long_conversation_reuse_batched_context_and_reload(self):
        out = run_fs_file(
            BUILD.parent / "tests/conversation-reuse-009i4d1.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=600,
        )
        self.assertIn("009I4D1_CONVERSATION_REUSE_OK", out)
        self.assertIn("LONG_CONVERSATION_REUSE_OK", out)
        self.assertIn("EXHAUSTION_SAFE=1", out)
        self.assertIn("RESET_OK=1", out)
        self.assertIn("RELOAD_OK=1", out)
        self.assertIn("EXPLICIT_LIMIT_3_OK=1", out)
        m = re.search(r"LONG_TURNS=(\d+) CAPACITY=(\d+) PROMPT_TOKENS=(\d+) CONTEXT_USED=(\d+)", out)
        self.assertIsNotNone(m, out)
        turns, capacity, prompt_tokens, used = map(int, m.groups())
        self.assertEqual(turns, 24)
        self.assertGreater(turns, 16)
        self.assertGreaterEqual(capacity, turns)
        self.assertGreater(prompt_tokens, 200)
        self.assertGreaterEqual(used, prompt_tokens)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_03_utf8_streaming_split_pieces_and_incomplete_termination(self):
        out = run_fs_file(
            BUILD.parent / "tests/utf8-streaming-009i4d1.fs",
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=120,
        )
        self.assertIn("009I4D1_UTF8_STREAM_OK", out)
        stream = re.search(r"STREAM_HEX=([0-9A-Fa-f]*)", out)
        full = re.search(r"FULL_HEX=([0-9A-Fa-f]*)", out)
        self.assertIsNotNone(stream)
        self.assertIsNotNone(full)
        stream_bytes = bytes.fromhex(stream.group(1))
        full_bytes = bytes.fromhex(full.group(1))
        self.assertEqual(stream_bytes, full_bytes)
        self.assertEqual(
            full_bytes.decode("utf-8"),
            "Hello 世界! 😀🚀 Family: 👨‍👩‍👧‍👦",
        )

        pieces = [bytes.fromhex(h) for h in re.findall(r"PIECE_HEX=([0-9A-Fa-f]*)", out)]
        self.assertGreater(len(pieces), 1)
        self.assertEqual(b"".join(pieces), full_bytes)
        split_count = 0
        for piece in pieces:
            try:
                piece.decode("utf-8")
            except UnicodeDecodeError:
                split_count += 1
        self.assertGreater(split_count, 0, "fixture did not split multibyte UTF-8")

        self.assertIn("FINISH_INCOMPLETE_HEX=\n", out)
        self.assertIn("FINISH_COMPLETE_HEX=F09F9880", out)
        self.assertIn("FINISH_INVALID_HEX=EFBFBD4F4B", out)
        self.assertNotIn("\ufffd", stream_bytes.decode("utf-8"))

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_04_cli_default_limit_long_history_and_stop_reporting(self):
        base_env = {"FORTHBRAIN_LIBDIR": str(BUILD)}

        rc, defaults = run_cli("/max-tokens\n/help\n/quit\n", extra_env=base_env, timeout=120)
        self.assertEqual(rc, 0, defaults[-4000:])
        self.assertIn("max_tokens=512", defaults)
        self.assertIn("response limit (default 512)", defaults)

        long_cmds = (
            "/stats on\n/load qwen35-0.8b\n/thinking off\n/temperature 0\n"
            "/max-tokens 2\n"
            + "".join(f"Reply OK {i}.\n" for i in range(10))
            + "/context\n/quit\n"
        )
        rc, out = run_cli(long_cmds, extra_env=base_env, timeout=300)
        self.assertEqual(rc, 0, out[-6000:])
        self.assertNotIn("chat history full", out)
        self.assertNotIn("generation failed", out)
        stats = [ln for ln in out.splitlines() if ln.startswith("stats: ")]
        self.assertEqual(len(stats), 10, stats)
        self.assertEqual(len(re.findall(r"stop=(?:max_tokens|eog)\b", out)), 10, out[-4000:])
        self.assertIn("turns=20", out)
        self.assertRegex(out, r"context_used=\d+  capacity=2048  turns=20")

        rc, limited = run_cli(
            "/stats on\n/load qwen35-0.8b\n/thinking off\n/temperature 0\n"
            "/max-tokens 3\nWrite a long story about the ocean.\n/quit\n",
            extra_env=base_env,
            timeout=180,
        )
        self.assertEqual(rc, 0, limited[-4000:])
        self.assertIn("generated=3", limited)
        self.assertIn("stop=max_tokens", limited)

        rc, clamped = run_cli(
            "/stats on\n/context 20\n/load qwen35-0.8b\n/thinking off\n"
            "/temperature 0\n/max-tokens 512\n"
            "Write a long story about the ocean.\n/quit\n",
            extra_env=base_env,
            timeout=180,
        )
        self.assertEqual(rc, 0, clamped[-4000:])
        self.assertIn("prompt_tokens=20", clamped)
        self.assertIn("stop=context_capacity", clamped)

        rc, recovered = run_cli(
            "/stats on\n/context 16\n/load qwen35-0.8b\n/thinking off\n"
            "/temperature 0\n/max-tokens 2\n"
            "Write a long story about the ocean.\n/context\n/new\nHi\n/quit\n",
            extra_env=base_env,
            timeout=180,
        )
        self.assertEqual(rc, 0, recovered[-5000:])
        self.assertIn("context exhausted: prompt=20 tokens, capacity=16 tokens", recovered)
        self.assertIn("context_used=0  capacity=16  turns=0", recovered)
        self.assertIn("new conversation", recovered)
        self.assertIn("prompt_tokens=13", recovered)
        self.assertIn("stop=max_tokens", recovered)


if __name__ == "__main__":
    unittest.main()
