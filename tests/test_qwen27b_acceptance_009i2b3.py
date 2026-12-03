"""Focused regression for the frozen Gate E evaluator."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = (Path(__file__).resolve().parents[1] / "experiments"
          / "009i2b3-qwen27b-multi-token" / "compare_single.py")
SPEC = importlib.util.spec_from_file_location("compare_single", SCRIPT)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


class TestFrozenGateE(unittest.TestCase):
    def test_complete_vocab_gate_rejects_one_near_zero_outlier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hidden = np.ones(5120, dtype="<f4")
            reference = -np.arange(248320, dtype="<f4")
            reference[:6] = [10, 9, 8, 7, 6, 5]
            reference[-1] = 0
            candidate = reference.copy()
            candidate[-1] = 1e-6
            hidden.tofile(root / "tok0-hidden.bin")
            hidden.tofile(root / "result_norm.bin")
            reference.tofile(root / "result_output.bin")
            reference.tofile(root / "tok0-logits.bin")
            self.assertTrue(GATE.compare_single(root, root)["gate_e_pass"])

            candidate.tofile(root / "tok0-logits.bin")
            result = GATE.compare_single(root, root)
            logits = result["logits"]
            self.assertFalse(result["gate_e_pass"])
            self.assertEqual(logits["values_compared"], 248320)
            self.assertEqual(logits["worst_relative_entry"]["index"], 248319)
            self.assertEqual(logits["entries_over_relative_limit"], 1)
            self.assertAlmostEqual(logits["row_rel"], float(candidate[-1]) / 1e-12)
            self.assertTrue(logits["checks"]["max_abs_le_1"])
            self.assertTrue(logits["checks"]["cosine_ge_0_999"])
            self.assertEqual(logits["ranks"]["top1"], "agree")
            self.assertEqual(logits["ranks"]["top5"], "agree")

    def test_rank_tie_and_qualified_disagreement(self):
        reference = GATE.rank(np.array([10., 9., 8., 7., 6., 5.]))
        tied = GATE.rank(np.array([9.99, 9.995, 8., 7., 6., 5.]))
        changed = GATE.rank(np.array([9., 10., 8., 7., 6., 5.]))
        self.assertEqual(GATE.rank_disposition(tied, reference, "top1_margin", False),
                         "numerical tie")
        self.assertEqual(GATE.rank_disposition(changed, reference, "top1_margin", False),
                         "disagree")

    def test_short_and_nonfinite_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "row.bin"
            np.array([np.inf], dtype="<f4").tofile(path)
            with self.assertRaisesRegex(ValueError, "expected 8 bytes"):
                GATE.read_row(path, 2)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                GATE.read_row(path, 1)


if __name__ == "__main__":
    unittest.main()
