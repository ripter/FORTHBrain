#!/usr/bin/env python3
"""Recompute Experiment 007D summary medians from its archived raw samples."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

archive = Path(__file__).resolve().parent.parent / "007d-native-attention"
with (archive / "raw-results.csv").open(newline="") as source:
    raw = list(csv.DictReader(source))
with (archive / "summary-results.csv").open(newline="") as source:
    summary = list(csv.DictReader(source))
keys = ("category", "benchmark", "engine", "workers", "ctx_len", "gen_toks")
groups = defaultdict(list)
for row in raw:
    groups[tuple(row[key] for key in keys)].append(row)
differences = []
selected = []
for row in summary:
    key = tuple(row[k] for k in keys)
    sample = groups[key]
    actual = statistics.median(float(x["total_ms"]) for x in sample)
    reported = float(row["median_total_ms"])
    if abs(actual - reported) > 0.000051:
        differences.append({"key": key, "actual": actual, "reported": reported})
    if row["category"] == "cached_gen" and row["benchmark"] == "chat_37p_16g" and row["engine"] in (
            "forth_007d_lmh_4T", "llama_cached_1T", "llama_cached_4T"):
        selected.append({"engine": row["engine"], "samples": len(sample), "median_total_ms": actual,
                         "median_decode_tok_s": statistics.median(float(x["decode_tok_per_s"]) for x in sample)})
print(json.dumps({"raw_rows": len(raw), "summary_groups": len(summary),
                  "unmatched_groups": len(set(groups) - {tuple(row[k] for k in keys) for row in summary}),
                  "median_discrepancies_over_rounding": differences,
                  "selected": selected}, indent=2))
