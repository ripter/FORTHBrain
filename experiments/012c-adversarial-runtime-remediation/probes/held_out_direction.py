"""Reconcile the 012C field rename from archived held-out rows; no model load."""
import csv
import json
from pathlib import Path

with Path("experiments/008a-independent-review/replay-prompt-scores.csv").open() as source:
    rows = [r for r in csv.DictReader(source) if r["split"] == "held_out"]
historical = json.loads(Path("experiments/008-activation-research/held-out-results.json").read_text())


def margins(condition):
    return {r["prompt_id"]: float(r["target_logit"]) - float(r["alt_logit"])
            for r in rows if r["condition"] == condition}


base = margins("baseline")
for arm in ("primary", "opposite", "identity"):
    values = margins(arm)
    assert len(base) == 32 and base.keys() == values.keys()
    negative = sum(values[k] < base[k] for k in base)
    positive = sum(values[k] > base[k] for k in base)
    fraction = negative / len(base)
    assert fraction == historical["frozen_" + arm]["directional_consistency"]
    print(arm, "negative", negative, "positive", positive,
          "fraction_matching_primary_direction", fraction)
