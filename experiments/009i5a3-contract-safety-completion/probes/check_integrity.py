"""Verify raw historical bytes, untracked recovery drafts and the read-only R002 checkout."""

import hashlib
import json
from pathlib import Path
import sys

START = "88b20f33f2fa65d8780525b34970f82ec92d4d1f"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/009i5ar-contract-architecture-review/probes"))
from verify_archives import DRAFTS, R002, R002_HEAD, compare, git  # noqa: E402


def main():
    historical = compare(ROOT, START, "experiments")
    research = compare(R002, R002_HEAD)
    research["actual_head"] = git(R002, "rev-parse", "HEAD").decode().strip()
    research["status"] = git(R002, "status", "--porcelain=v1").decode().splitlines()
    drafts = {
        path: {
            "expected_sha256": expected,
            "observed_sha256": hashlib.sha256((ROOT / path).read_bytes()).hexdigest(),
            "status": git(ROOT, "status", "--porcelain=v1", "--", path).decode().strip(),
        }
        for path, expected in DRAFTS.items()
    }
    preserved = (
        not historical["mismatches"] and not research["mismatches"]
        and research["actual_head"] == R002_HEAD and not research["status"]
        and all(info["observed_sha256"] == info["expected_sha256"]
                and info["status"] == f"?? {path}" for path, info in drafts.items())
    )
    print(json.dumps({
        "starting_archives": historical, "r002_checkout": research,
        "recovery_drafts": drafts, "all_preserved": preserved,
    }, indent=2))
    return not preserved


if __name__ == "__main__":
    raise SystemExit(main())
