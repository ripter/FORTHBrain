#!/usr/bin/env python3
"""R003.G.2C — Verify byte-for-byte preservation of all prior experiment
archives relative to assignment starting commit 8d4abb2."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
BASE_COMMIT = "8d4abb2"
EXCLUDE = "experiments/r003g2c-metal-bf16-projection-optimization/"
ALLOWED_TOP_CHANGES = {
    "forthbrain.fs",
    "tools/cli/cli.fs",
    "tools/server/api.fs",
    "Makefile",
    "tests/test_metal_bf16_projection_r003g2c.py",
}


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, check=True).stdout


def main() -> int:
    base_full = git("rev-parse", BASE_COMMIT).decode().strip()
    files = [ln for ln in git("ls-tree", "-r", "--name-only", base_full, "--", "experiments").decode().splitlines() if ln]
    files = [f for f in files if not f.startswith(EXCLUDE)]
    changed, missing = [], []
    for f in files:
        p = ROOT / f
        if not p.exists():
            missing.append(f)
            continue
        base = git("show", f"{base_full}:{f}")
        cur = p.read_bytes()
        if hashlib.sha256(base).hexdigest() != hashlib.sha256(cur).hexdigest():
            changed.append(f)
    untracked_raw = git("ls-files", "--others", "--exclude-standard", "--", "experiments").decode().splitlines()
    untracked_hist = [f for f in untracked_raw if f and not f.startswith(EXCLUDE)]
    top_diff = [f for f in git("diff", "--name-only", base_full, "--", ".").decode().splitlines()
                if f and not f.startswith("experiments/")]
    untracked_top = [f for f in git("ls-files", "--others", "--exclude-standard", "--", ".").decode().splitlines()
                     if f and not f.startswith("experiments/")]
    unexpected_top = [f for f in (top_diff + untracked_top) if f not in ALLOWED_TOP_CHANGES]
    res = {
        "baseline_commit": base_full,
        "baseline_short": BASE_COMMIT,
        "historical_tracked_files_checked": len(files),
        "changed": changed,
        "missing": missing,
        "untracked_historical": untracked_hist,
        "top_level_changed": sorted(set(top_diff + untracked_top)),
        "allowed_top_level_changes": sorted(ALLOWED_TOP_CHANGES),
        "unexpected_top_level_changes": sorted(set(unexpected_top)),
        "ok": bool(not changed and not missing and not untracked_hist and not unexpected_top),
        "method": "SHA-256 of every baseline-tracked file under experiments/ excluding experiments/r003g2c-metal-bf16-projection-optimization/ against base commit 8d4abb2",
    }
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={res['ok']} checked={len(files)} changed={len(changed)} "
          f"missing={len(missing)} untracked_hist={len(untracked_hist)} "
          f"unexpected_top={len(unexpected_top)}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
