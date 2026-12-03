#!/usr/bin/env python3
"""Evaluate frozen Gate E on the recovered token-760 capture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_row(path, width):
    raw = path.read_bytes()
    if len(raw) != width * 4:
        raise ValueError(f"{path}: expected {width * 4} bytes, got {len(raw)}")
    row = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if not np.isfinite(row).all():
        raise ValueError(f"{path}: non-finite output")
    return row, hashlib.sha256(raw).hexdigest()


def compare_row(candidate, reference, relative_limit):
    difference = np.abs(candidate - reference)
    relative = difference / np.maximum(np.abs(reference), 1e-12)
    worst = int(np.argmax(relative))
    max_abs = float(difference.max())
    max_relative = float(relative[worst])
    norm_product = float(np.linalg.norm(candidate) * np.linalg.norm(reference))
    if not norm_product:
        raise ValueError("cosine undefined for a zero row")
    cosine = float(np.dot(candidate, reference)) / norm_product
    return {
        "values_compared": int(candidate.size),
        "max_abs": max_abs,
        "row_rel": max_relative,
        "cosine": cosine,
        "relative_limit": relative_limit,
        "entries_over_relative_limit": int(np.count_nonzero(relative > relative_limit)),
        "worst_relative_entry": {
            "index": worst,
            "candidate": float(candidate[worst]),
            "reference": float(reference[worst]),
            "abs_error": float(difference[worst]),
        },
        "checks": {
            "max_abs_le_1": max_abs <= 1.0,
            "row_rel_within_limit": max_relative <= relative_limit,
            "cosine_ge_0_999": cosine >= 0.999,
        },
    }


def rank(logits):
    order = np.argsort(-logits, kind="stable")[:6]
    scores = logits[order]
    return {
        "top6": order.tolist(),
        "top6_logits": scores.tolist(),
        "top1_margin": float(scores[0] - scores[1]),
        "top5_boundary_margin": float(scores[4] - scores[5]),
        "tie_threshold": max(1e-3, 1e-3 * abs(float(scores[0]))),
    }


def rank_disposition(candidate, reference, margin, same_tokens):
    if any(row[margin] <= row["tie_threshold"] for row in (candidate, reference)):
        return "numerical tie"
    return "agree" if same_tokens else "disagree"


def compare_single(candidate_dir, reference_dir):
    result = {"token": 760, "position": 0}
    for name, ref_name, width, limit in (
        ("hidden", "result_norm.bin", 5120, 0.04),
        ("logits", "result_output.bin", 248320, 0.05),
    ):
        candidate, candidate_hash = read_row(candidate_dir / f"tok0-{name}.bin", width)
        reference, reference_hash = read_row(reference_dir / ref_name, width)
        row = compare_row(candidate, reference, limit)
        row["candidate_sha256"] = candidate_hash
        row["reference_sha256"] = reference_hash
        if name == "logits":
            c = rank(candidate)
            r = rank(reference)
            top1 = rank_disposition(c, r, "top1_margin", c["top6"][0] == r["top6"][0])
            top5 = rank_disposition(c, r, "top5_boundary_margin",
                                    set(c["top6"][:5]) == set(r["top6"][:5]))
            row["ranks"] = {"candidate": c, "reference": r, "top1": top1, "top5": top5}
            row["checks"]["top1_no_qualified_disagreement"] = top1 != "disagree"
            row["checks"]["top5_no_qualified_disagreement"] = top5 != "disagree"
        row["pass"] = all(row["checks"].values())
        result[name] = row
    result["gate_e_pass"] = result["hidden"]["pass"] and result["logits"]["pass"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_dir", type=Path, help="directory from the recovered Forth driver")
    parser.add_argument("reference_dir", type=Path, help="llama.cpp capture's t0 directory")
    args = parser.parse_args()
    result = compare_single(args.candidate_dir, args.reference_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["gate_e_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
