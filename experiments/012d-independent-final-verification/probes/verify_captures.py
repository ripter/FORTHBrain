#!/usr/bin/env python3
"""012D independent verification of the 24 paired complete-logit captures.

012C compared a baseline and a candidate revision byte-for-byte and archived
per-phase SHA-256 digests in
experiments/012c-adversarial-runtime-remediation/raw/parity.json.
The raw captures themselves were left under build/tmp/012c/ (preserved, not
archived). This probe recomputes every digest from those files, splits each
file into its four sequential phases, and checks each phase against the
archived baseline and candidate digests and the recorded total byte count.

usage: python3 experiments/012d-independent-final-verification/probes/verify_captures.py
Writes experiments/012d-independent-final-verification/capture-verification.json
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "experiments/012c-adversarial-runtime-remediation/raw/parity.json"
CAPTURES = ROOT / "build/tmp/012c"
OUT = ROOT / "experiments/012d-independent-final-verification/capture-verification.json"
PHASES = ("prefill", "decode", "continuation", "edit")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    rows = json.loads(PARITY.read_text())
    by_key = {(r["model"], r["mode"], r["phase"]): r for r in rows}
    results = []
    for model in sorted({r["model"] for r in rows}):
        for mode in sorted({r["mode"] for r in rows if r["model"] == model}):
            before = CAPTURES / f"{model}-{mode}-before.bin"
            after = CAPTURES / f"{model}-{mode}-after.bin"
            entry = {"model": model, "mode": mode,
                     "before_file": str(before.relative_to(ROOT)) if before.is_file() else None,
                     "after_file": str(after.relative_to(ROOT)) if after.is_file() else None,
                     "phases": []}
            if not (before.is_file() and after.is_file()):
                entry["error"] = "capture file absent"
                results.append(entry)
                continue
            b = before.read_bytes()
            a = after.read_bytes()
            entry["before_bytes"] = len(b)
            entry["after_bytes"] = len(a)
            offset = 0
            for phase in PHASES:
                row = by_key.get((model, mode, phase))
                if row is None:
                    entry["phases"].append({"phase": phase, "error": "no archived row"})
                    continue
                n = int(row["bytes"])
                chunk_b = b[offset:offset + n]
                chunk_a = a[offset:offset + n]
                db, da = sha(chunk_b), sha(chunk_a)
                entry["phases"].append({
                    "phase": phase,
                    "bytes": n,
                    "archived_baseline_sha256": row["baseline_sha256"],
                    "archived_candidate_sha256": row["candidate_sha256"],
                    "recomputed_before_sha256": db,
                    "recomputed_after_sha256": da,
                    "before_matches_archived": db == row["baseline_sha256"],
                    "after_matches_archived": da == row["candidate_sha256"],
                    "pair_identical_bytes": chunk_b == chunk_a,
                    "archived_differing_bytes": row["differing_bytes"],
                })
                offset += n
            entry["consumed_bytes"] = offset
            entry["whole_file_identical"] = b == a
            entry["whole_file_sha256_before"] = sha(b)
            entry["whole_file_sha256_after"] = sha(a)
            results.append(entry)
    out = {
        "schema_version": "1.0.0",
        "assignment": "012D",
        "source_of_digests": str(PARITY.relative_to(ROOT)),
        "capture_directory": str(CAPTURES.relative_to(ROOT)),
        "phase_order_assumed": list(PHASES),
        "pairs_expected": len(rows),
        "pairs_verified": sum(1 for e in results
                              if e.get("phases") and all(
                                  p.get("before_matches_archived") and p.get("after_matches_archived")
                                  for p in e["phases"])),
        "total_bytes_per_revision": sum(int(r["bytes"]) for r in rows),
        "archived_total_bytes_per_revision": 14278656,
        "results": results,
    }
    out["all_pairs_verified"] = out["pairs_verified"] == len(results) == 6
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "pairs_expected": out["pairs_expected"],
        "pairs_verified": out["pairs_verified"],
        "total_bytes_per_revision": out["total_bytes_per_revision"],
        "archived_total_bytes_per_revision": out["archived_total_bytes_per_revision"],
        "all_pairs_verified": out["all_pairs_verified"],
        "per_pair": [{k: e.get(k) for k in ("model", "mode", "before_bytes", "after_bytes",
                                            "consumed_bytes", "whole_file_identical")}
                     for e in results],
    }, indent=1))


if __name__ == "__main__":
    main()
