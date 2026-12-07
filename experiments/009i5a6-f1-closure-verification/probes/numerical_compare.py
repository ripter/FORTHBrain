"""009I.5A.6 — complete numerical comparisons for the F-1 closure verification.

Compares (a) the assignment-local live captures produced on the current HEAD and
(b) the archived 009I.5A.5 logit vectors, which are stored as gzip-compressed
ASCII hex of the full raw little-endian float32 vector.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "experiments/009i5a5-execution-policy-state-compatibility"
LOGITS = ARCHIVE / "evidence/logits"
LIVE = ROOT / "build/tmp/009i5a6/captures"
VECTOR_BYTES = 248320 * 4

CASES = ("unchanged", "incompatible", "gap-batchcapable", "gap-qualify",
         "gap-forwarder", "forwarded-gemv")


def archived(name: str) -> bytes:
    manifest = json.loads((ARCHIVE / "evidence/logit-manifest.json").read_text())
    entry = manifest["captures"][name]
    path = ROOT / "experiments/009i5a5-execution-policy-state-compatibility" / entry["archived"]
    raw = bytes.fromhex(gzip.decompress(path.read_bytes()).decode("ascii"))
    assert len(raw) == entry["bytes"] == VECTOR_BYTES, name
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"], name
    return raw


def live(name: str) -> bytes:
    raw = (LIVE / name).read_bytes()
    assert len(raw) == VECTOR_BYTES, name
    return raw


def compare(a: bytes, b: bytes) -> dict:
    assert len(a) == len(b) == VECTOR_BYTES
    return {
        "bytes": VECTOR_BYTES,
        "different_bytes": sum(x != y for x, y in zip(a, b, strict=True)),
        "first_sha256": hashlib.sha256(a).hexdigest(),
        "second_sha256": hashlib.sha256(b).hexdigest(),
    }


results: dict = {"live_head": {}, "live_vs_archived": {}, "archived": {}}

# 1. Live, current HEAD: corrected replay must equal independent fresh execution.
for case in CASES:
    inc = live(f"corrected-{case}-incremental.bin")
    fresh = live(f"corrected-{case}-fresh.bin")
    results["live_head"][case] = compare(inc, fresh)

# 2. Live fresh captures against the archived corrected fresh vectors.
for case in CASES:
    mine = live(f"corrected-{case}-fresh.bin")
    theirs = archived(f"state-after-08b-{case}-fresh.bin")
    results["live_vs_archived"][case] = compare(mine, theirs)

# 3. Archived before/after F-1 evidence, including the historical rowloop mixing.
for case in CASES:
    before_inc = archived(f"state-before-08b-{case}-incremental.bin")
    before_fresh = archived(f"state-before-08b-{case}-fresh.bin")
    after_inc = archived(f"state-after-08b-{case}-incremental.bin")
    after_fresh = archived(f"state-after-08b-{case}-fresh.bin")
    results["archived"][case] = {
        "before_incremental_vs_before_fresh": compare(before_inc, before_fresh),
        "after_incremental_vs_after_fresh": compare(after_inc, after_fresh),
        "before_fresh_vs_after_fresh": compare(before_fresh, after_fresh),
    }

# 4. Bounded 27B policy case.
results["archived_27b"] = {
    "gap-batchcapable": {
        "after_incremental_vs_after_fresh": compare(
            archived("state-after-27b-gap-batchcapable-incremental.bin"),
            archived("state-after-27b-gap-batchcapable-fresh.bin")),
    }
}

# 5. Ten incumbent prefill/decode captures, starting snapshot vs corrected.
incumbent = {}
for label in ("08b-w2-native-capture", "08b-w2-native-hook",
              "08b-w2-portable-capture", "08b-w2-serial-capture",
              "27b-long32-native-force-step"):
    incumbent[label] = {
        phase: compare(archived(f"incumbent-before-{label}-{phase}.bin"),
                       archived(f"incumbent-after-{label}-{phase}.bin"))
        for phase in ("prefill", "decode")
    }
results["archived_incumbent"] = incumbent

# 6. Rowloop control: the fresh rowloop GEMV configuration must differ from the
#    fresh incumbent configuration, otherwise the F-1 class would be untestable.
results["rowloop_control"] = {
    "live_fresh_unchanged_vs_live_fresh_forwarded_gemv": compare(
        live("corrected-unchanged-fresh.bin"),
        live("corrected-forwarded-gemv-fresh.bin")),
    "archived_fresh_unchanged_vs_archived_fresh_forwarded_gemv": compare(
        archived("state-after-08b-unchanged-fresh.bin"),
        archived("state-after-08b-forwarded-gemv-fresh.bin")),
}

# 7. Public continuation control under the rowloop GEMV.
results["archived_continuation"] = {
    "continued_incremental_vs_continued_fresh": compare(
        archived("continued-incremental.bin"), archived("continued-fresh.bin")),
}

out = ROOT / "build/tmp/009i5a6/data/numerical-comparisons.json"
out.write_text(json.dumps(results, indent=2) + "\n")

# 8. Every archived logit vector must decompress to its recorded length and digest.
manifest = json.loads((ARCHIVE / "evidence/logit-manifest.json").read_text())["captures"]
manifest_problems = []
for name, entry in manifest.items():
    path = ARCHIVE / entry["archived"]
    if not path.exists():
        manifest_problems.append({"capture": name, "problem": "missing"})
        continue
    raw = bytes.fromhex(gzip.decompress(path.read_bytes()).decode("ascii"))
    if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        manifest_problems.append({"capture": name, "problem": "mismatch"})
results["archived_manifest"] = {
    "entries": len(manifest),
    "problems": manifest_problems,
    "all_verified": not manifest_problems,
}
out.write_text(json.dumps(results, indent=2) + "\n")

checks = {
    "live_all_cases_zero": all(v["different_bytes"] == 0 for v in results["live_head"].values()),
    "live_matches_archived_fresh": all(
        v["different_bytes"] == 0 for v in results["live_vs_archived"].values()),
    "archived_after_all_zero": all(
        v["after_incremental_vs_after_fresh"]["different_bytes"] == 0
        for v in results["archived"].values()),
    "archived_before_fresh_equals_after_fresh": all(
        v["before_fresh_vs_after_fresh"]["different_bytes"] == 0
        for v in results["archived"].values()),
    "archived_27b_zero": all(
        v["after_incremental_vs_after_fresh"]["different_bytes"] == 0
        for v in results["archived_27b"].values()),
    "incumbent_ten_zero": all(
        p["different_bytes"] == 0 for label in incumbent.values() for p in label.values()),
    "rowloop_control_differs": all(
        v["different_bytes"] > 0 for v in results["rowloop_control"].values()),
    "continuation_zero": (
        results["archived_continuation"]["continued_incremental_vs_continued_fresh"]
        ["different_bytes"] == 0),
    "archived_manifest_verified": results["archived_manifest"]["all_verified"],
}
print(json.dumps(checks, indent=2))
print("historical_rowloop_mixing_bytes",
      results["archived"]["forwarded-gemv"]["before_incremental_vs_before_fresh"]
      ["different_bytes"])
raise SystemExit(0 if all(checks.values()) else 1)
