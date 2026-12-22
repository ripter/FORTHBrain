#!/usr/bin/env python3
"""Verify zero byte changes to historical experiment archives vs starting commit."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4b-metal-residual-rmsnorm" / "evidence"
BASE_COMMIT = "c5291795f31617a0e0fc44b17c94a7c52b59dcb0"


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "diff", "--name-status", BASE_COMMIT, "--", "experiments/", ":(exclude)experiments/r003f4b-metal-residual-rmsnorm/"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    changed = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    untr = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", "experiments/", ":(exclude)experiments/r003f4b-metal-residual-rmsnorm/"],
        cwd=str(ROOT), capture_output=True, text=True, check=True,
    )
    untracked = [ln for ln in untr.stdout.splitlines() if ln.strip()]
    ok = (len(changed) == 0 and len(untracked) == 0)
    res = {
        "base_commit": BASE_COMMIT,
        "changed_count": len(changed),
        "changed": changed,
        "untracked_count": len(untracked),
        "untracked": untracked,
        "ok": ok,
    }
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={ok} changed={len(changed)} untracked={len(untracked)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
