#!/usr/bin/env python3
"""Check review artifacts and recompute their key numerical assertions."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("review_recalculate", here / "recalculate.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
with (here / "replay-prompt-scores.csv").open(newline="") as source:
    rows = list(csv.DictReader(source))
for row in rows:
    for key in ("n_tokens", "top_id"):
        row[key] = int(row[key])
    for key in ("target_logit", "alt_logit", "target_probability", "alt_probability"):
        row[key] = float(row[key])
assert len(rows) == 760
archive_analysis, dataset, top = mod.archived_analysis()
fresh = mod.summarize(rows, mod.prompt_map(dataset))
stored = json.loads((here / "recalculated-statistics.json").read_text())
assert fresh == stored["fresh_replay"]
assert archive_analysis["family_overlap"] == {}
assert archive_analysis["reversal_pairs_identical_after_label_order_normalization"]
assert [(int(row["blk"]), int(row["elem"])) for row in top[:3]] == [(22, 75), (22, 524), (22, 801)]
held = mod.read_json("held-out-results.json")
controls = mod.read_json("control-results.json")
for ours, old in (("primary", "frozen_primary"), ("opposite", "frozen_opposite"),
                  ("identity", "frozen_identity"), ("actual_dev_top2", "dev_top2"),
                  ("actual_dev_top3", "dev_top3")):
    reference = (next(row for row in held["dev_runner_ups"] if row["label"] == old)
                 if old.startswith("dev_") else held[old])
    actual = fresh["held_out"][ours]
    assert abs(actual["mean_logit_shift"] - reference["family_bootstrap"]["family_mean"]) < 1e-12
    assert abs(actual["bootstrap_95_percentile"][0] - reference["family_bootstrap"]["ci95_low"]) < 1e-12
    assert abs(actual["bootstrap_95_percentile"][1] - reference["family_bootstrap"]["ci95_high"]) < 1e-12
for control in controls["random_controls_held_out"]:
    actual = fresh["held_out"][control["label"]]
    assert abs(actual["mean_logit_shift"] - control["family_bootstrap"]["family_mean"]) < 1e-12
assert fresh["held_out"]["primary"]["n_negative"] == 32
assert fresh["held_out"]["opposite"]["n_positive"] == 32
assert fresh["held_out"]["identity"]["mean_logit_shift"] == 0
assert abs(fresh["held_out"]["report_e696"]["mean_logit_shift"] -
           held["dev_runner_ups"][0]["family_bootstrap"]["family_mean"]) > 0.3
bench = json.loads((here / "benchmark-recalculated.json").read_text())
assert bench["raw_rows"] == 1630 and bench["summary_groups"] == 118
assert bench["unmatched_groups"] == 0 and not bench["median_discrepancies_over_rounding"]
archives = json.loads(subprocess.check_output([sys.executable, str(here / "archive-check.py")], text=True))
assert archives == json.loads((here / "archive-verification.json").read_text())
print("PASS: 760 scores; paired effects, family CIs, controls, runner-up mismatch, benchmark summaries, and 204 prior archive hashes")
