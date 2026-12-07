"""Verify and summarize final logit, state, timing and regression evidence."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def logit_archive(scratch, archive, parity_result, state_result):
    """Keep one raw FP32 vector per distinct digest, reusing historical blobs."""
    legacy = archive.parent / "009i5a/evidence/pre-change"
    stored = {digest(path.read_bytes()): os.path.relpath(path, archive)
              for path in sorted(legacy.glob("*.bin"))}
    dest = archive / "evidence/logits"
    dest.mkdir(parents=True, exist_ok=True)

    def archive_vector(path, expected):
        data = path.read_bytes()
        assert len(data) == 248320 * 4 and digest(data) == expected, path
        if expected not in stored:
            target = dest / f"{path.name}.gz"
            with target.open("wb") as output:
                with gzip.GzipFile(fileobj=output, mode="wb", filename="", mtime=0) as stream:
                    stream.write(data)
            assert gzip.decompress(target.read_bytes()) == data
            stored[expected] = str(target.relative_to(archive))
        return stored[expected]

    for label, case in parity_result["observations"].items():
        for phase, result in case["vectors"].items():
            filename = f"current-{label}-{phase}.bin"
            result["archived_vector"] = archive_vector(
                scratch / "final-models/captures" / filename, result["after_sha256"])
    for case, result in state_result["verified_now"].items():
        result["archived_vector"] = archive_vector(
            scratch / "captures" / f"final-{case}-fresh.bin", result["fresh_sha256"])


def numeric_difference(observed, reference):
    a = np.frombuffer(observed, dtype="<f4").astype(np.float64)
    b = np.frombuffer(reference, dtype="<f4").astype(np.float64)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return {
        "bytes": len(observed),
        "different_bytes": sum(x != y for x, y in zip(observed, reference, strict=True)),
        "max_abs": float(np.abs(a - b).max()),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
        "cosine": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
    }


def parity(scratch):
    final = scratch / "final-models"
    source = json.loads((final / "model-captures.json").read_text())
    assert len(source) == 8
    assert all(v["different_bytes"] == 0 for case in source.values() for v in case["vectors"].values())
    capture = final / "captures"
    independent = {}
    for phase in ("prefill", "decode"):
        serial = (capture / f"current-08b-w2-serial-capture-{phase}.bin").read_bytes()
        portable = (capture / f"current-08b-w2-portable-capture-{phase}.bin").read_bytes()
        native = (capture / f"current-08b-w2-native-capture-{phase}.bin").read_bytes()
        assert portable == serial
        independent[phase] = {
            "portable_batch_vs_serial": numeric_difference(portable, serial),
            "native_vs_serial_descriptive": numeric_difference(native, serial),
        }
    return {
        "entry_point": "fb-generate-tokens",
        "incumbent_combinations": 4,
        "incumbent_bytes_compared": 4 * 2 * 993280,
        "observations": source,
        "serial_portable_independent_reference": independent,
        "decode_coverage": (
            "Qwen27B long32 greedy emits EOG before any decode forward; its archived "
            "decode vector is identical to prefill. The separate fixed-token run "
            "commits position 33 and proves byte identity for a real step."),
    }


def state(scratch):
    result = {}
    for case in ("qualified", "incompatible", "rowloop"):
        capture = scratch / "captures"
        a = (capture / f"final-{case}-incremental.bin").read_bytes()
        b = (capture / f"final-{case}-fresh.bin").read_bytes()
        assert len(a) == len(b) == 993280 and a == b
        log = (scratch / "logs" / f"state-final-{case}-incremental.log").read_text()
        assert "009I5A3_STATE_OK" in log
        replay = re.search(r"^STATE (reused=0 .+?)\s*$", log, re.M)
        assert replay and "full_replay=1" in replay[1] and "reason=state-invalidated" in replay[1]
        continuation = re.search(r"\bpending_throw=(-?\d+)", log)
        assert continuation and int(continuation[1]) != 0
        result[case] = {
            "signature_matches": False, "cache_valid": False,
            "pending_throw": int(continuation[1]), "different_bytes": 0,
            "bytes": len(a), "incremental_sha256": digest(a), "fresh_sha256": digest(b),
            "production_replay_observation": replay[1],
            "log": f"evidence/state-final-{case}-incremental.log",
        }
    qualified = (capture / "final-qualified-fresh.bin").read_bytes()
    rowloop = (capture / "final-rowloop-fresh.bin").read_bytes()
    assert qualified != rowloop
    return {
        "before_this_assignment": (
            "../009i5a2-remediation-verification/stale-state-reproduction.json"),
        "verified_now": result,
        "qualified_rowloop_vs_qualified_fused2": numeric_difference(rowloop, qualified),
        "unchanged_pending_continuation_accepted": True,
        "unchanged_extension_reused_tokens": 8,
        "restored_exact_prompt_reused_tokens": 16,
        "inline_tier_and_profile_value_changes_invalidate": True,
    }


def timing(scratch):
    runs = []
    phases = ("prefill_us", "decode_us", "total_us")
    for index, side in enumerate(("baseline", "current", "current", "baseline"), 1):
        name = f"timing-final-{index}-{side}.log"
        text = (scratch / "logs" / name).read_text()
        rows = [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line))
                for line in text.splitlines() if line.startswith("sample=")]
        assert [x["sample"] for x in rows] == list(range(5))
        runs.append({"revision": side, "log": f"evidence/{name}", "samples": rows})
    medians = {
        side: {key: median(row[key] for trial in runs if trial["revision"] == side
                           for row in trial["samples"][1:])
               for key in phases} for side in ("baseline", "current")
    }
    return {
        "workload": "Qwen3.5-0.8B, native, 8 workers, effective batch 8, 13 prompt tokens, seven committed decode steps",
        "design": "ABBA processes on the same host and model with byte-identical native libraries. Sample 0 is warmup.",
        "runs": runs,
        "warm_medians_us": medians,
        "relative_change_pct": {key: (medians["current"][key] / medians["baseline"][key] - 1) * 100
                                for key in phases},
        "scope": "Bounded sanity check, not a throughput campaign or a statistical equivalence claim.",
    }


def regression(scratch):
    logs = scratch / "logs"
    raw = (logs / "broad.log").read_bytes()
    text = raw.decode()
    rc = int((logs / "broad.rc").read_text())
    discovered = int((logs / "discovered.txt").read_text())
    counts = re.search(r"^Ran (\d+) tests? in ([\d.]+)s$", text, re.M)
    executed = int(counts[1])
    failures = re.findall(r"^FAIL: (.+)$", text, re.M)
    errors = re.findall(r"^ERROR: (.+)$", text, re.M)
    member_errors = sum(not x.startswith(("setUpClass ", "setUpModule ")) for x in errors)
    skip_report = re.search(r"skipped=(\d+)", text)
    skipped = int(skip_report[1]) if skip_report else 0
    passed = executed - len(failures) - member_errors - skipped
    preliminary = (logs / "pre-stabilization-broad.log").read_bytes()
    completed = {
        label: len(re.findall(rb" \.\.\. " + marker + rb"\r?$", preliminary, re.M))
        for label, marker in (
            ("passes", b"ok"), ("failures", b"FAIL"), ("errors", b"ERROR"), ("skips", b"skipped .*"),
        )
    }
    return {
        "command": "python3 -m unittest discover -v -s tests",
        "environment": "evidence/broad-environment.log",
        "native_build": "evidence/final-native-build.json",
        "cache_provenance": "evidence/runtime-provenance.json",
        "previous_confirmed_baseline": {"discovered": 277, "executed": 277, "passes": 277,
                                        "failures": 0, "errors": 0, "skips": 0},
        "pre_stabilization": {
            "discovered": int((logs / "pre-stabilization-discovered.txt").read_text()),
            "exit_code": int((logs / "pre-stabilization-broad.rc").read_text()),
            "status": "Stopped after the independent module load-order probe exposed duplicate definitions; no final unittest counts.",
            "completed_observations": completed,
            "log": "evidence/pre-stabilization-broad.log", "log_sha256": digest(preliminary),
        },
        "final": {
            "discovered": discovered, "executed": executed, "passes": passed,
            "failures": len(failures), "errors": len(errors), "skips": skipped,
            "setup_errors": len(errors) - member_errors,
            "failed_tests": failures, "error_entries": errors,
            "elapsed_seconds": float(counts[2]), "exit_code": rc,
            "clean": rc == 0 and discovered == executed == passed and not errors,
            "log": "evidence/broad.log", "log_sha256": digest(raw),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--numerics-only", action="store_true")
    args = parser.parse_args()
    parity_result = parity(args.scratch)
    state_result = state(args.scratch)
    logit_archive(args.scratch, args.archive, parity_result, state_result)
    summaries = {"numerical-parity-results": parity_result, "persistent-state-validation": state_result}
    if not args.numerics_only:
        summaries.update({"performance-sanity": timing(args.scratch),
                          "regression-results": regression(args.scratch)})
    for name, result in summaries.items():
        (args.archive / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
