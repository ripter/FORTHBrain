#!/usr/bin/env python3
"""012D independent HEAD-epoch complete-logit reproduction.

012C compared `b661e97` with candidate `4415d72`, not with the final evidence
head. Production source changed after `4415d72` (CLI prompt lifetime, cold-load
stack fixes, strict-server stack preservation, accept-loop guard). This probe
re-runs the archived 012C measurement (probes/parity.fs) at HEAD for two
model/mode pairs, splits each capture into its four sequential phases, and
compares every phase digest with the archived *candidate* digests.

usage: python3 experiments/012d-independent-final-verification/probes/head_parity.py
Writes experiments/012d-independent-final-verification/head-parity-reproduction.json
"""
from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / "experiments/012c-adversarial-runtime-remediation/raw/parity.json"
PROBE = ROOT / "experiments/012c-adversarial-runtime-remediation/probes/parity.fs"
TMP = ROOT / "build/tmp/012d"
OUT = ROOT / "experiments/012d-independent-final-verification/head-parity-reproduction.json"
PHASES = ("prefill", "decode", "continuation", "edit")
RUN = runpy.run_path(str(ROOT / "tools/bench-pids.py"))["run_recorded"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    rows = json.loads(PARITY.read_text())
    by_key = {(r["model"], r["mode"], r["phase"]): r for r in rows}
    gf = os.environ.get("FORTHBRAIN_GFORTH") or "gforth-fast"
    results = []
    for model, key, mode in (("smollm2", "FORTHBRAIN_SMOLLM2", "native"),
                             ("qwen08b", "FORTHBRAIN_QWEN35_08B", "native")):
        model_path = os.environ[key]
        capture = TMP / f"head-{model}-{mode}.bin"
        env = dict(os.environ, MODE=mode, MODEL_FILE=model_path,
                   CAPTURE=str(capture), FORTHBRAIN_LIBDIR=str(ROOT / "build"),
                   XDG_CACHE_HOME=str(TMP / "cache"))
        rc, text = RUN([gf, "forthbrain.fs", str(PROBE)], cwd=ROOT, env=env,
                       pid_dir=TMP / "pids", timeout=1800, task=f"012d-head-parity-{model}-{mode}")
        entry = {"model": model, "mode": mode, "exit_status": rc,
                 "state_lines": [ln for ln in text.splitlines() if " used=" in ln],
                 "capture": str(capture.relative_to(ROOT))}
        if rc != 0 or not capture.is_file():
            entry["error"] = text[-1500:].replace(str(Path.home()), "<home>")
            results.append(entry)
            continue
        data = capture.read_bytes()
        offset = 0
        entry["capture_bytes"] = len(data)
        phases = []
        for phase in PHASES:
            row = by_key[(model, mode, phase)]
            n = int(row["bytes"])
            chunk = data[offset:offset + n]
            digest = sha(chunk)
            phases.append({"phase": phase, "bytes": n,
                           "archived_candidate_sha256": row["candidate_sha256"],
                           "archived_baseline_sha256": row["baseline_sha256"],
                           "head_sha256": digest,
                           "head_matches_archived_candidate": digest == row["candidate_sha256"],
                           "head_matches_archived_baseline": digest == row["baseline_sha256"]})
            offset += n
        entry["consumed_bytes"] = offset
        entry["phases"] = phases
        entry["all_phases_match_candidate"] = all(p["head_matches_archived_candidate"] for p in phases)
        results.append(entry)
    out = {
        "schema_version": "1.0.0",
        "assignment": "012D",
        "purpose": "close the candidate-revision gap: 012C's paired evidence compares "
                   "b661e97 with 4415d72, while production source changed again before the "
                   "evidence head",
        "probe": str(PROBE.relative_to(ROOT)),
        "configuration": "same as 012C: fresh process, one worker, batch one, greedy, "
                         "capacity 32, state reuse enabled",
        "results": results,
        "all_verified": all(e.get("all_phases_match_candidate") for e in results),
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for e in results:
        print(e["model"], e["mode"], "exit", e["exit_status"],
              "match_candidate", e.get("all_phases_match_candidate")),
        for p in e.get("phases", []):
            print(f"   {p['phase']:13s} head={p['head_sha256'][:16]} "
                  f"candidate={p['archived_candidate_sha256'][:16]} "
                  f"match={p['head_matches_archived_candidate']}")
        if e.get("error"):
            print("   ERROR:", e["error"][:400])
    print("all_verified:", out["all_verified"])


if __name__ == "__main__":
    sys.exit(main())
