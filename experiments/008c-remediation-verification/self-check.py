#!/usr/bin/env python3
"""Validate this verification's deliverables without modifying prior archives."""
import ast
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
REQUIRED = [
    "REPORT.md", "environment.json", "finding-verification.json",
    "reproduction-results.json", "scientific-claim-assessment.md",
    "release-readiness.md", "next-experiment.md",
]
for name in REQUIRED:
    assert (HERE / name).is_file(), name
for p in HERE.glob("*.json"):
    json.loads(p.read_text())
for p in HERE.glob("*.py"):
    ast.parse(p.read_text(), filename=str(p))
for p in HERE.glob("*.md"):
    for link in re.findall(r"\]\(([^)]+)\)", p.read_text()):
        if not link.startswith(("http:", "https:", "#")):
            assert (p.parent / link.split("#")[0]).exists(), (p.name, link)
findings = json.loads((HERE / "finding-verification.json").read_text())
assert [f["id"] for f in findings["findings"]] == [f"F{i:02d}" for i in range(1, 12)]
assert all(f["status"] in findings["allowed_statuses"] for f in findings["findings"])
science = json.loads((HERE / "science-recalculated.json").read_text())
assert science["tests"]["zero_two_sided"]["holm"] == [0.0234375] * 3
assert abs(science["tests"]["paired_t7_two_sided"]["holm"][0] - 5.424660595e-8) < 1e-16
q81 = json.loads((HERE / "q81-recalculated.json").read_text())
assert q81["cases"]["uniform_2048"]["native_status"] == 3
tiny = q81["cases"]["tiny_uniform_1e-37"]
assert tiny["native_status"] == tiny["portable_status"] == 0
assert tiny["current_native_equals_previous_native"] and not tiny["current_equals_ggml"]
gen = json.loads((HERE / "generation-recalculated.json").read_text())
assert gen["matching_prefix"] == 19 and gen["matching_positions"] == 23
clean = json.loads((HERE / "clean-build-results.json").read_text())
assert clean["build_exit"] == clean["test_exit"] == 0 and not clean["archive_changes"]
clean_tiny = json.loads((HERE / "clean-build-verified-results.json").read_text())
assert clean_tiny["build_exit"] == clean_tiny["test_exit"] == clean_tiny["fresh_build_tiny_q8_1_probe_exit"] == 0
assert not clean_tiny["fresh_build_tiny_q8_1_probe"]["bytes_equal"] and not clean_tiny["archive_changes"]
archive = json.loads((HERE / "archive-verification.json").read_text())
assert archive["tracked_archive_files"] == 254 and not archive["files_mismatched_or_missing"]
assert not archive["experiment_008_historical_mismatches"]
print("PASS: required deliverables, JSON syntax, Python syntax, local links, F01-F11 statuses, key science/quantizer/generation/clean-build results and archive manifest.")
