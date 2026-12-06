#!/usr/bin/env python3
"""R002.E focused test — corrected documentation and archive integrity.

Asserts that the current documentation no longer carries the overstated R001
accuracy claim, that it points at the erratum, that the two stale roadmap rows
are refreshed, that the erratum itself states the recomputed evidence, and that
every historical experiment archive is still byte-for-byte unchanged.
"""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002e-research-errata"
README = ROOT / "README.md"
RESEARCH = ROOT / "docs/research.md"
VISION = ROOT / "docs/vision.md"
ERRATUM = EXP / "numerical-accuracy-erratum.md"

FORBIDDEN_IN_CURRENT_DOCS = [
    "on every evaluated operation family",
    "factors from about `1.96x` to `43,300x`",
    "factors from about 1.96x to 43,300x",
    "Next assignment (009I.4)",
]


def normalized(path: Path) -> str:
    return re.sub(r"\s+", " ", path.read_text())


class TestCorrectedDocumentation(unittest.TestCase):
    def test_01_erratum_exists_and_states_the_recomputed_evidence(self):
        self.assertTrue(ERRATUM.is_file(), "numerical-accuracy-erratum.md missing")
        text = normalized(ERRATUM)
        for needle in ("43", "31", "10", "2", "1.04", "54,988"):
            self.assertIn(needle, text, f"erratum must state {needle!r}")
        self.assertIn("portable binary64", text.lower())
        self.assertIn("production native", text.lower())
        self.assertIn("not established", text.lower())

    def test_02_current_docs_do_not_carry_the_overstated_claim(self):
        for path in (README, RESEARCH):
            with self.subTest(document=path.name):
                text = normalized(path)
                for phrase in FORBIDDEN_IN_CURRENT_DOCS:
                    if phrase.startswith("Next assignment"):
                        continue
                    self.assertNotIn(phrase, text,
                                     f"{path.name} still carries {phrase!r}")

    def test_03_current_docs_reference_the_erratum(self):
        for path in (README, RESEARCH):
            with self.subTest(document=path.name):
                self.assertIn("numerical-accuracy-erratum.md", path.read_text())

    def test_04_roadmap_rows_refreshed(self):
        for path in (README, VISION):
            with self.subTest(document=path.name):
                text = path.read_text()
                self.assertNotIn("Next assignment (009I.4)", text)
                row = [line for line in text.splitlines()
                       if line.startswith("| 1 | Complete-model performance engineering")]
                self.assertTrue(row, f"{path.name}: priority-1 roadmap row not found")
                self.assertIn("Completed", row[0])
                row2 = [line for line in text.splitlines()
                        if line.startswith("| 2 | Incremental conversation state reuse")]
                self.assertTrue(row2, f"{path.name}: priority-2 roadmap row not found")
                self.assertIn("Completed", row2[0])

    def test_05_historical_archives_unchanged(self):
        proc = subprocess.run(
            ["python3", str(EXP / "tools/verify_archives.py")],
            cwd=ROOT, capture_output=True, text=True, timeout=1800,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-3000:])
        data = json.loads(proc.stdout)
        self.assertTrue(data["byte_for_byte_preserved"])
        self.assertEqual(data["missing"], [])
        self.assertEqual(data["changed"], [])
        for name, row in data["recovery_drafts"].items():
            self.assertTrue(row["untracked"], f"{name} must remain untracked")
            self.assertEqual(row["expected_sha256"], row["current_sha256"],
                             f"{name} must remain byte-identical")


if __name__ == "__main__":
    unittest.main()
