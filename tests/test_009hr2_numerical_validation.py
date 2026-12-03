"""Experiment 009HR.2 focused validation-tooling tests.

These tests exercise the corrected independent references and the distinction
between numerical equality and byte identity.  They complement, rather than
replace, the existing 009F/009H.1 acceptance suites.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "009hr2-numerical-evidence-remediation" / "tools"))

from oracle_009hr2 import head_map, metrics  # noqa: E402

TOOLS = ROOT / "experiments" / "009hr2-numerical-evidence-remediation" / "tools"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
PINNED_OPS = ROOT / "build" / "pinned-ggml-source" / "ggml" / "src" / "ggml-cpu" / "ops.cpp"


class Test009HR2Oracle(unittest.TestCase):
    def test_metrics_keep_numeric_equality_separate_from_bytes(self):
        a = np.array([0.0, 1.0, -0.0], dtype=np.float32)
        b = np.array([-0.0, 1.0, 0.0], dtype=np.float32)
        m = metrics(a, b)
        self.assertEqual(m["nonzero_diff_elements"], 0)
        self.assertGreater(m["byte_diff_elements"], 0)
        self.assertFalse(m["bit_identical"])

    def test_modulo_head_mapping(self):
        self.assertEqual([head_map(h, 16) for h in range(48)],
                         [h % 16 for h in range(48)])
        self.assertEqual(head_map(47, 16), 15)

    @unittest.skipUnless(PINNED_OPS.exists(), "pinned llama.cpp source not present")
    def test_pinned_source_uses_modulo_head_mapping(self):
        text = PINNED_OPS.read_text()
        self.assertIn("const int64_t iq1 = iv1 % neq1;", text)
        self.assertIn("const int64_t ik1 = iv1 % nek1;", text)

    @unittest.skipUnless(GFORTH is not None, "gforth missing")
    def test_synthetic_oracle_matches_portable_kernels(self):
        with tempfile.TemporaryDirectory(prefix="009hr2-oracle-test-") as td:
            out = Path(td) / "oracle.json"
            work = Path(td) / "work"
            p = subprocess.run(
                [sys.executable, str(TOOLS / "synthetic_oracle.py"),
                 "--output", str(out), "--workdir", str(work)],
                cwd=ROOT, capture_output=True, text=True, timeout=900,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            data = json.loads(out.read_text())
            self.assertLessEqual(data["summary"]["conv_max_abs"], 1e-6)
            self.assertLessEqual(data["summary"]["conv_history_max_abs"], 1e-6)
            self.assertLessEqual(data["summary"]["delta_max_abs"], 1e-6)
            self.assertLessEqual(data["summary"]["delta_state_max_abs"], 1e-6)
            # The corrected oracle must differ from the old pre-SiLU rounding.
            self.assertGreater(data["summary"]["legacy_conv_oracle_max_abs"], 0.0)
            for case in data["delta_cases"]:
                self.assertGreater(case["analytic_zero_state"]["expected_entry"], 0.0)
                self.assertLessEqual(case["analytic_zero_state"]["max_abs_from_6"], 1e-6)


if __name__ == "__main__":
    unittest.main()
