"""Experiment 009I.4R.1 — remediation regressions for the 009I.4R review."""
from __future__ import annotations

import unittest

from tests.qwen35_generation_ref import BUILD, SMALL, TARGET, run_fs_file

SMOLLM = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"


def probe(name: str):
    return BUILD.parent / "tests" / name


class TestPerformanceRemediation009I4R1(unittest.TestCase):
    def test_01_conversation_growth_formatter_and_size_arithmetic(self):
        out = run_fs_file(
            probe("performance-remediation-model-free-009i4r1.fs"),
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=180,
        )
        self.assertIn("009I4R1_MODEL_FREE_OK", out)
        self.assertIn("GROWTH_FIRST_BOUNDARY_PREFIX_BYTES=4096/4096", out)
        self.assertIn("GROWTH_MULTI_EXPANSION_BYTES=20480/20480 CAP=32768", out)
        self.assertIn("GROWTH_UTF8_BOUNDARY_BYTES=4/4_AT_4094", out)
        self.assertIn("GROWTH_SERIALIZATION_AND_REUSE=1", out)
        self.assertIn("GROWTH_OOM_SAFE=1", out)
        self.assertIn("FORMATTER_OOM_TRANSIENT_RELEASED=1", out)
        self.assertIn("SIZE_OVERFLOW_REJECTED=1", out)
        self.assertIn("EMPTY_SERIALIZER_OK=1", out)

    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_02_smollm2_hook_continuation_and_failed_rebuild(self):
        out = run_fs_file(
            probe("performance-remediation-smollm2-009i4r1.fs"),
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=180,
        )
        self.assertIn("009I4R1_SMOLLM2_OK", out)
        self.assertIn("SMOLL_UNCHANGED_HOOK_REUSABLE=1", out)
        self.assertIn("SMOLL_CHANGED_HOOK_CONTINUATION_REJECTED=1", out)
        self.assertIn("SMOLL_REBUILT_CONTINUATION_LOGITS_EQUAL_REPLAY=1", out)
        self.assertIn("SMOLL_FAILED_REBUILD_RESTORED_BOUNDARY=1", out)
        self.assertIn("SMOLL_FAILED_REBUILD_RECOVERY_MATCHES_REPLAY=1", out)

    @unittest.skipUnless(SMOLLM.is_file(), "local SmolLM2 Brain required")
    def test_02b_cli_failed_assistant_commit_invalidates_sequence(self):
        out = run_fs_file(
            probe("performance-remediation-cli-rollback-009i4r1.fs"),
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=180,
        )
        self.assertIn("009I4R1_CLI_ROLLBACK_OK", out)
        self.assertIn("ASSISTANT_OOM_HISTORY_TURNS=2", out)
        self.assertIn("CACHE_VALID=0", out)
        self.assertIn("ASSISTANT_OOM_RETRY_FULL_REPLAY=1", out)

    @unittest.skipUnless(SMALL.is_file(), "local Qwen3.5-0.8B Brain required")
    def test_03_qwen08b_partition_invalidation_and_batch_scratch(self):
        out = run_fs_file(
            probe("performance-remediation-qwen08b-009i4r1.fs"),
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=300,
        )
        self.assertIn("009I4R1_QWEN08B_OK", out)
        self.assertIn("QWEN_CANCEL_RETRY_LOGITS_EXACT=1", out)
        self.assertIn("BATCH_OOM_RETRY_EXACT=1", out)
        self.assertIn("LIVE_VALUES_FREE=1", out)
        self.assertIn("REJECTED_GEMM_JOB_ROWS_UNCHANGED=1", out)
        self.assertIn("PARTITION_INVALIDATION_REPLAY_EXACT=1", out)
        self.assertIn("PARTITION_CONTINUATION_MATCHES_REPLAY=1", out)

    @unittest.skipUnless(TARGET.is_file(), "local Qwen3.8-27B Brain required")
    def test_04_qwen27b_custom_bf16_prepare_batching(self):
        out = run_fs_file(
            probe("performance-remediation-qwen27b-009i4r1.fs"),
            extra_env={"FORTHBRAIN_LIBDIR": str(BUILD)},
            timeout=600,
        )
        self.assertIn("009I4R1_QWEN27B_OK", out)
        self.assertIn("BUILTIN_27B_BATCH_LOGITS_EXACT=1", out)
        self.assertIn("CUSTOM_BF16_FALLBACK_EXACT=1", out)
        self.assertIn("RESTORED_BUILTIN_BATCHING_OK=1", out)


if __name__ == "__main__":
    unittest.main()
