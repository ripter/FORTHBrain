#!/usr/bin/env python3
"""Verify zero byte changes to historical experiment archives for R003.F.4C.1.

Base commit: the last confirmed completed main tip before the interrupted
R003.F.4C session (4d9b35414f345756af0f7fcc6c3ecc94815bf81b). Everything under
experiments/ must be byte-identical to that commit except:
  - experiments/r003f4c-metal-deltanet-conv1d/   (the recovered experiment)
  - experiments/r003f4c1-interrupted-session-recovery/  (this archive)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4c1-interrupted-session-recovery" / "evidence"
BASE_COMMIT = "4d9b35414f345756af0f7fcc6c3ecc94815bf81b"
EXCLUDES = [
    ":(exclude)experiments/r003f4c-metal-deltanet-conv1d/",
    ":(exclude)experiments/r003f4c1-interrupted-session-recovery/",
]


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "diff", "--name-status", BASE_COMMIT, "--", "experiments/",
         *EXCLUDES],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    changed = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    untr = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--",
         "experiments/", *EXCLUDES],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    untracked = [ln for ln in untr.stdout.splitlines() if ln.strip()]
    ok = (len(changed) == 0 and len(untracked) == 0)
    res = {
        "base_commit": BASE_COMMIT,
        "scope": "all of experiments/ except the recovered R003.F.4C experiment "
                 "and this recovery archive",
        "changed_count": len(changed),
        "changed": changed,
        "untracked_count": len(untracked),
        "untracked": untracked,
        "ok": ok,
    }
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={ok} changed={len(changed)} "
          f"untracked={len(untracked)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
