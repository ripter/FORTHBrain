#!/usr/bin/env python3
"""Assemble 012E numerical-equivalence summary from archived evidence."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "experiments/012e-alpha2-release-preparation"
OUT = A / "numerical-equivalence-results.json"

small = json.loads((ROOT / "experiments/012c-adversarial-runtime-remediation/numerical-equivalence-results.json").read_text())
head = json.loads((ROOT / "experiments/012d-independent-final-verification/head-parity-reproduction.json").read_text())
caps = json.loads((ROOT / "experiments/012d-independent-final-verification/capture-verification.json").read_text())
q27_path = A / "27b-validation-results.json"
q27 = json.loads(q27_path.read_text()) if q27_path.is_file() else None
out = {
    "schema_version": "1.0.0",
    "assignment": "012E",
    "small_models": {
        "baseline_and_candidate_source": "experiments/012c-adversarial-runtime-remediation/numerical-equivalence-results.json",
        "baseline": small["baseline"],
        "direct_engine_candidate": small["direct_engine_candidate"],
        "configuration": small["configuration"],
        "paired_vectors": small["paired_vectors"],
        "compared_bytes_per_revision": small["compared_bytes_per_revision"],
        "differing_bytes": small["differing_bytes"],
        "qwen_api_vs_fresh": small["qwen_api_vs_fresh"],
        "head_epoch_reproduction_source": "experiments/012d-independent-final-verification/head-parity-reproduction.json",
        "head_epoch_reproduction_all_verified": head["all_verified"],
        "head_epoch_results": [
            {"model": r["model"], "mode": r["mode"], "exit_status": r["exit_status"],
             "all_phases_match_candidate": r["all_phases_match_candidate"],
             "phases": r["phases"]}
            for r in head["results"]
        ],
        "capture_reverification_source": "experiments/012d-independent-final-verification/capture-verification.json",
        "capture_reverification": {
            "pairs_verified": caps["pairs_verified"],
            "total_bytes_per_revision": caps["total_bytes_per_revision"],
            "all_match": all(r["whole_file_identical"] for r in caps["results"]),
        },
        "excluded": small["excluded"],
    },
    "qwen27b": {
        "source": "experiments/012e-alpha2-release-preparation/27b-validation-results.json",
        "model_identity": q27["model_identity"] if q27 else None,
        "configuration": q27["configuration"] if q27 else None,
        "baseline_revision": q27["baseline_revision"] if q27 else None,
        "head_revision": q27["head_revision"] if q27 else None,
        "vocab_size": q27["vocab_size"] if q27 else None,
        "phases": q27["phases"] if q27 else None,
        "baseline_states_equal_head": q27["baseline_states_equal_head"] if q27 else None,
        "decode_commit_evidence": q27["decode_commit_evidence"] if q27 else None,
        "histories": q27["histories"] if q27 else None,
        "all_phases_baseline_equal_head": q27["all_phases_baseline_equal_head"] if q27 else None,
        "all_phases_fresh_equal_head": q27["all_phases_fresh_equal_head"] if q27 else None,
        "compared_bytes_per_revision": q27["compared_bytes_per_revision"] if q27 else None,
    },
    "all_verified": (
        small["differing_bytes"] == 0 and head["all_verified"]
        and caps["pairs_verified"] == 6
        and all(r["whole_file_identical"] for r in caps["results"])
        and q27 is not None and q27["all_phases_baseline_equal_head"]
        and q27["all_phases_fresh_equal_head"]
    ),
}
OUT.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({"all_verified": out["all_verified"],
                  "small_pairs": out["small_models"]["paired_vectors"],
                  "small_bytes_per_revision": out["small_models"]["compared_bytes_per_revision"],
                  "27b_baseline_eq_head": out["qwen27b"]["all_phases_baseline_equal_head"],
                  "27b_fresh_eq_head": out["qwen27b"]["all_phases_fresh_equal_head"]}, indent=2))
