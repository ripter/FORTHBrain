#!/usr/bin/env python3
"""Review saved FP32 rows; verify provenance and archive bytes without inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np


START = "74fef904d0f7154fc44f1caf47beecd3e35a59cf"
ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "experiments/009i2b3-qwen27b-multi-token"
PERCENTILES = (0, 50, 90, 95, 99, 99.9, 99.99, 100)
UPPER_BOUNDS = (1e-12, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, math.inf)
TOP_K = (1, 5, 10, 20, 50, 100)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_archives():
    manifest = hashlib.sha256()
    entries = git("ls-tree", "-rz", START, "--", "experiments").split(b"\0")[:-1]
    for entry in entries:
        metadata, path_bytes = entry.split(b"\t", 1)
        mode, kind, oid = metadata.decode().split()
        if kind != "blob" or mode not in ("100644", "100755"):
            raise ValueError(f"unsupported archive entry: {entry!r}")
        path = ROOT / path_bytes.decode("utf-8")
        expected = sha256(git("cat-file", "blob", oid))
        if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()) != expected:
            raise ValueError(f"historical archive differs: {path}")
        manifest.update(path_bytes + b"\t" + expected.encode() + b"\n")
    return {
        "baseline_commit": START,
        "verified_files": len(entries),
        "manifest_method": "git ls-tree recursive tree order; UTF-8 path, tab, hex blob SHA-256, LF",
        "manifest_sha256": manifest.hexdigest(),
        "mismatches": [],
    }


def read_verified(path, width, expected_hash):
    raw = path.read_bytes()
    if len(raw) != width * 4 or sha256(raw) != expected_hash:
        raise ValueError(f"length or SHA-256 does not match archived evidence: {path}")
    row = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    if not np.isfinite(row).all():
        raise ValueError(f"non-finite capture: {path}")
    return row, raw


def percentiles(values):
    return dict(zip(map(str, PERCENTILES),
                    np.percentile(values, PERCENTILES, method="linear").tolist()))


def vector_metrics(candidate, reference, limit):
    delta = candidate - reference
    error = np.abs(delta)
    magnitude = np.abs(reference)
    relative = error / np.maximum(magnitude, 1e-12)
    breached = relative > limit
    norm = float(np.linalg.norm(reference))
    norm_candidate = float(np.linalg.norm(candidate))
    if not norm or not norm_candidate:
        raise ValueError("cosine or normalized L2 is undefined on a zero row")

    by_magnitude = []
    lower = -math.inf
    for upper in UPPER_BOUNDS:
        selected = (magnitude > lower) & (magnitude <= upper)
        by_magnitude.append({
            "lower_exclusive": lower if math.isfinite(lower) else None,
            "upper_inclusive": upper if math.isfinite(upper) else None,
            "elements": int(np.count_nonzero(selected)),
            "frozen_limit_breaches": int(np.count_nonzero(breached & selected)),
        })
        lower = upper

    def element(index):
        return {
            "index": int(index),
            "reference": float(reference[index]),
            "forthbrain": float(candidate[index]),
            "signed_difference": float(delta[index]),
            "absolute_difference": float(error[index]),
            "effective_denominator": float(max(magnitude[index], 1e-12)),
            "relative_difference": float(relative[index]),
        }

    worst = {
        "largest_frozen_relative_errors": [
            element(i) for i in np.argsort(-relative, kind="stable")[:10]
        ],
        "largest_absolute_error": element(np.argmax(error)),
    }
    metrics = {
        "elements": int(reference.size),
        "reference_rms": norm / math.sqrt(reference.size),
        "reference_max_abs": float(magnitude.max()),
        "max_absolute_error": float(error.max()),
        "mean_absolute_error": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "normalized_l2_error": float(np.linalg.norm(delta)) / norm,
        "cosine_similarity": float(np.dot(candidate, reference)) / (norm * norm_candidate),
        "max_absolute_error_over_reference_max_abs": float(error.max() / magnitude.max()),
        "absolute_error_percentiles": percentiles(error),
        "frozen_relative_error_percentiles": percentiles(relative),
        "frozen_relative_limit": limit,
        "frozen_relative_limit_breaches": int(np.count_nonzero(breached)),
        "reference_exact_zeros": int(np.count_nonzero(magnitude == 0)),
        "reference_magnitudes_below_denominator_floor": int(np.count_nonzero(magnitude < 1e-12)),
        "min_reference_magnitude": float(magnitude.min()),
        "reference_magnitude_bins": by_magnitude,
        "relative_percentile_sensitivity_diagnostic_only": {
            str(floor): percentiles(error / np.maximum(magnitude, floor))
            for floor in (1e-3, 1e-2, 1e-1)
        },
    }
    return metrics, worst


def log_softmax(row):
    shifted = row - row.max()
    return shifted - np.log(np.exp(shifted).sum())


def kl_divergence(log_p, log_q, p, q):
    # Sum p*log(p/q) + q - p, using the Taylor remainder when q/p is near 1.
    z = log_q - log_p
    near = np.abs(z) <= 1e-3
    above = z > 1e-3
    below = z < -1e-3
    s = z[near]
    remainder = s**2 * (0.5 + s * (1 / 6 + s * (1 / 24 + s * (1 / 120 + s / 720))))
    terms = np.empty_like(z)
    terms[near] = p[near] * remainder
    terms[above] = q[above] * (-np.expm1(-z[above]) - z[above] * np.exp(-z[above]))
    terms[below] = p[below] * (np.expm1(z[below]) - z[below])
    return math.fsum(terms)


def distribution_metrics(log_p, log_q):
    p, q = np.exp(log_p), np.exp(log_q)
    distance = np.abs(p - q)
    return {
        "kl_reference_to_forthbrain_nats": kl_divergence(log_p, log_q, p, q),
        "kl_forthbrain_to_reference_nats": kl_divergence(log_q, log_p, q, p),
        "total_variation": 0.5 * math.fsum(distance),
        "max_absolute_probability_error": float(distance.max()),
        "probability_sums": {"reference": math.fsum(p), "forthbrain": math.fsum(q)},
        "probabilities_underflowed_to_zero": {
            "reference": int(np.count_nonzero(p == 0)),
            "forthbrain": int(np.count_nonzero(q == 0)),
        },
    }


def probability_comparison(candidate, reference):
    log_p = log_softmax(reference)
    log_q = log_softmax(candidate)
    p, q = np.exp(log_p), np.exp(log_q)
    delta = candidate - reference
    span = float(delta.max() - delta.min())
    centered_delta = delta - delta.mean()
    centered_reference = reference - reference.mean()
    result = {
        "method": {
            "temperature": 1,
            "support": "full vocabulary, no filtering, clipping or smoothing",
            "log_probability": "subtract max logit, then subtract log(sum(exp(shifted))) in FP64",
            "kl_units": "nats; equivalent per-entry terms p*log(p/q) + q - p, using "
                        "expm1 or the Taylor remainder to avoid cancellation, summed with math.fsum",
            "ranking": "descending logit, exact ties broken by ascending zero-based token ID",
        },
        "distribution": distribution_metrics(log_p, log_q),
        "logit_shift_diagnostics": {
            "mean_candidate_minus_reference": float(delta.mean()),
            "centered_rmse": float(np.sqrt(np.mean(centered_delta**2))),
            "centered_normalized_l2": float(np.linalg.norm(centered_delta)
                                            / np.linalg.norm(centered_reference)),
            "max_minus_min_logit_delta": span,
            "min_over_constant_shifts_max_absolute_error": span / 2,
            "kl_upper_bound_from_span_nats": span**2 / 8,
        },
    }

    def token(i):
        return {
            "token_id": int(i),
            "reference_logit": float(reference[i]),
            "forthbrain_logit": float(candidate[i]),
            "reference_probability": float(p[i]),
            "forthbrain_probability": float(q[i]),
            "forthbrain_minus_reference_probability": float(q[i] - p[i]),
        }

    ref_order = np.argsort(-reference, kind="stable")
    cand_order = np.argsort(-candidate, kind="stable")
    result["largest_absolute_probability_error_token"] = token(np.argmax(np.abs(p - q)))
    result["top_tokens"] = [token(i) for i in dict.fromkeys(
        [*ref_order[:10], *cand_order[:10]])]
    result["top_k"] = {}
    for k in TOP_K:
        ref_ids, cand_ids = ref_order[:k], cand_order[:k]
        overlap = len(set(ref_ids) & set(cand_ids))
        ref_gap = float(reference[ref_order[k-1]] - reference[ref_order[k]])
        cand_gap = float(candidate[cand_order[k-1]] - candidate[cand_order[k]])
        result["top_k"][str(k)] = {
            "reference_ids": ref_ids.tolist(),
            "forthbrain_ids": cand_ids.tolist(),
            "overlap_count": overlap,
            "overlap_fraction": overlap / k,
            "identical_rank_order": bool(np.array_equal(ref_ids, cand_ids)),
            "reference_logit_boundary_margin": ref_gap,
            "forthbrain_logit_boundary_margin": cand_gap,
            "reference_probability_boundary_margin": float(p[ref_order[k-1]] - p[ref_order[k]]),
            "forthbrain_probability_boundary_margin": float(q[cand_order[k-1]] - q[cand_order[k]]),
            "reference_gap_exceeds_logit_delta_span": ref_gap > span,
            "reference_top_k_mass_on_its_own_ids": math.fsum(p[ref_ids]),
            "forthbrain_mass_on_reference_top_k_ids": math.fsum(q[ref_ids]),
            "forthbrain_top_k_mass_on_its_own_ids": math.fsum(q[cand_ids]),
        }
    return result


def controlled_examples():
    # Fixed analytic cases, with no values estimated from either model capture.
    cases = {
        "one_near_zero": ([8, 4, 1e-9], [8, 4, 1e-9 + 1e-6]),
        "one_exact_zero": ([8, 4, 0], [8, 4, 1e-6]),
        "constant_shift": ([2, 1, 0], [1002, 1001, 1000]),
        "close_rank_flip": ([1.001, 1, -5], [1, 1.001, -5]),
        "same_rank_probability_change": ([2, 1, 0], [0.2, 0.1, 0]),
        "hidden_gain": ([1, -2, 3], [2, -4, 6]),
        "hidden_localized_error": (np.ones(4096), np.r_[3.0, np.ones(4095)]),
    }
    outcomes = {}
    for name, (r, c) in cases.items():
        r, c = np.array(r, dtype=np.float64), np.array(c, dtype=np.float64)
        metrics, _ = vector_metrics(c, r, 0.05)
        outcome = {
            **({"reference": r.tolist(), "forthbrain": c.tolist()} if r.size < 10 else
               {"construction": "r = ones(4096); c = r except c[0] = 3"}),
            "max_absolute_error": metrics["max_absolute_error"],
            "frozen_max_relative_error": metrics["frozen_relative_error_percentiles"]["100"],
            "normalized_l2_error": metrics["normalized_l2_error"],
            "cosine_similarity": metrics["cosine_similarity"],
        }
        if not name.startswith("hidden_"):
            outcome["same_argmax"] = bool(np.argmax(r) == np.argmax(c))
            outcome.update(distribution_metrics(log_softmax(r), log_softmax(c)))
        outcomes[name] = outcome

    def close(actual, expected):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError(f"controlled example check failed: {actual} != {expected}")

    close(outcomes["one_near_zero"]["frozen_max_relative_error"], 1000.0)
    near_zero_p = math.exp(1e-9) / (math.exp(8) + math.exp(4) + math.exp(1e-9))
    close(outcomes["one_near_zero"]["total_variation"],
          near_zero_p * (1 - near_zero_p) * math.expm1(1e-6)
          / (1 + near_zero_p * math.expm1(1e-6)))
    if not math.isclose(outcomes["one_near_zero"]["kl_reference_to_forthbrain_nats"],
                        near_zero_p * (1 - near_zero_p) * (1e-6)**2 / 2, rel_tol=1e-5):
        raise ValueError("near-zero example does not reproduce the quadratic KL approximation")
    close(outcomes["one_exact_zero"]["frozen_max_relative_error"], 1e6)
    close(outcomes["constant_shift"]["total_variation"], 0)
    close(outcomes["constant_shift"]["kl_reference_to_forthbrain_nats"], 0)
    close(outcomes["close_rank_flip"]["total_variation"],
          math.expm1(0.001) / (math.exp(0.001) + 1 + math.exp(-6)))
    close(outcomes["hidden_gain"]["normalized_l2_error"], 1)
    close(outcomes["hidden_gain"]["cosine_similarity"], 1)
    close(outcomes["hidden_localized_error"]["normalized_l2_error"], 2 / math.sqrt(4096))
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("reference_dir", type=Path)
    parser.add_argument("independent_reference_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    archive = verify_archives()
    frozen = json.loads((PREVIOUS / "reference-comparison.json").read_text())
    if frozen["gate_e_pass"] is not False:
        raise ValueError("archived failed disposition missing")
    evidence = {
        "token": frozen["token"],
        "position": frozen["position"],
        "pinned_llama_cpp_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "candidate_dir": str(args.candidate_dir),
        "reference_dir": str(args.reference_dir),
        "older_independent_reference_dir": str(args.independent_reference_dir),
        "verified_rows": {},
    }
    metrics = {
        "evidence": evidence,
        "historical_archive_integrity": archive,
        "definitions": {
            "storage_and_arithmetic": "finite little-endian FP32 rows converted to FP64 before arithmetic",
            "normalized_l2": "L2(candidate - reference) / L2(reference)",
            "frozen_relative": "abs(candidate - reference) / max(abs(reference), 1e-12) per element",
            "percentiles": "linear interpolation at (n-1)*p/100 on all sorted values, no exclusions",
            "magnitude_bins": "absolute reference values, (lower, upper]; null is unbounded",
        },
        "frozen_gate_e_pass": False,
        "vectors": {},
        "controlled_examples": controlled_examples(),
    }
    worst = {
        "indexing": "zero-based hidden coordinates and vocabulary token IDs",
        "selection": "descending frozen relative error; equal errors ordered by ascending index",
    }
    manifest = dict(line.split()[::-1] for line in
                    (PREVIOUS / "recovered-single.sha256").read_text().splitlines())
    for name, ref_name in (("hidden", "result_norm.bin"), ("logits", "result_output.bin")):
        row = frozen[name]
        candidate_name = f"tok0-{name}.bin"
        if row["candidate_sha256"] != manifest[candidate_name]:
            raise ValueError(f"archived candidate checksums disagree: {candidate_name}")
        width = row["values_compared"]
        candidate, _ = read_verified(args.candidate_dir / candidate_name, width, row["candidate_sha256"])
        reference, raw = read_verified(args.reference_dir / ref_name, width, row["reference_sha256"])
        _, independent_raw = read_verified(args.independent_reference_dir / ref_name,
                                           width, row["reference_sha256"])
        if raw != independent_raw:
            raise ValueError(f"reference captures differ: {ref_name}")
        evidence["verified_rows"][name] = {
            "candidate_file": candidate_name,
            "candidate_sha256": row["candidate_sha256"],
            "reference_file": ref_name,
            "both_reference_captures_sha256": row["reference_sha256"],
            "reference_captures_byte_identical": True,
            "bytes_per_capture_row": len(raw),
        }
        measured, outliers = vector_metrics(candidate, reference, row["relative_limit"])
        if (measured["frozen_relative_error_percentiles"]["100"] != row["row_rel"]
                or measured["max_absolute_error"] != row["max_abs"]
                or measured["frozen_relative_limit_breaches"] != row["entries_over_relative_limit"]
                or outliers["largest_frozen_relative_errors"][0]["index"]
                != row["worst_relative_entry"]["index"]
                or not math.isclose(measured["cosine_similarity"], row["cosine"],
                                    rel_tol=0, abs_tol=1e-14)):
            raise ValueError(f"frozen comparison did not reproduce: {name}")
        metrics["vectors"][name] = measured
        worst[name] = outliers
        if name == "logits":
            probabilities = probability_comparison(candidate, reference)

    args.output.mkdir(parents=True, exist_ok=True)
    for filename, result in (
        ("metric-analysis.json", metrics),
        ("worst-relative-error-elements.json", worst),
        ("probability-comparison-results.json", probabilities),
    ):
        (args.output / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
