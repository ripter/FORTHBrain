"""Read-only byte checks for prior archives, recovery drafts, and the R002 worktree."""

import hashlib
import json
from pathlib import Path
import sys

START = "5649f7424eb9e31dcf14cf6427969964968159b4"
REVIEW = "af1c6c70165a80312356f5cbc7fa217f1ee10c10"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/009i5ar-contract-architecture-review/probes"))
from verify_archives import DRAFTS, R002, R002_HEAD, compare, git  # noqa: E402


def main():
    archives = compare(ROOT, START, "experiments")
    review_archives = compare(ROOT, REVIEW, "experiments")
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
        not any(item["mismatches"] for item in (archives, review_archives, research))
        and research["actual_head"] == R002_HEAD
        and not research["status"]
        and all(info["observed_sha256"] == info["expected_sha256"]
                and info["status"] == f"?? {path}" for path, info in drafts.items())
    )
    print(json.dumps({
        "starting_archives": archives,
        "independent_review_archives": review_archives,
        "r002_checkout": research,
        "recovery_drafts": drafts,
        "all_preserved": preserved,
    }, indent=2))
    return not preserved


if __name__ == "__main__":
    raise SystemExit(main())
