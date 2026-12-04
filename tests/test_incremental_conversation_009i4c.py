"""Experiment 009I.4C — Incremental conversation state reuse correctness and lifecycle tests."""
from __future__ import annotations

import unittest

from tests.qwen35_generation_ref import ROOT, SMALL, run_fs_file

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


if __name__ == "__main__":
    unittest.main()
