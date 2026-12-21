#!/usr/bin/env python3
"""Verify historical experiment archives and production files are unchanged.

Baseline: starting main commit 91ea5f2838c75f113f7ce31f9a162fd05fb695c1.
Excludes the new R003.F.3A experiment directory from the diff. Also checks
that no untracked/modified historical experiment files exist in the working
tree.
"""
from __future__ import annotations
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
BASE = "91ea5f2838c75f113f7ce31f9a162fd05fb695c1"
EXCL = "experiments/r003f3a-metal-bf16-foundations/"

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout

def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    tree = git("ls-tree", "-r", "--name-only", BASE, "--", "experiments/").splitlines()
    historical = [p for p in tree if p.strip()]
    diff_exp = [ln for ln in git("diff", "--name-status", BASE, "--", "experiments/", ":!" + EXCL).splitlines() if ln.strip()]
    diff_prod = [ln for ln in git("diff", "--name-status", BASE, "--", ".", ":!" + EXCL, ":!build/").splitlines() if ln.strip()]
    status = git("status", "--porcelain", "--untracked-files=all", "--", "experiments/").splitlines()
    historical_status = []
    for ln in status:
        path = ln[3:].strip() if len(ln) > 3 else ""
        if path.startswith(EXCL):
            continue
        historical_status.append(ln)
    out = {
        "assignment": "R003.F.3A",
        "baseline_commit": BASE,
        "historical_experiment_files_checked": len(historical),
        "historical_modified_or_missing": diff_exp,
        "production_tracked_changes": diff_prod,
        "untracked_or_modified_historical_status": historical_status,
        "ok": not diff_exp and not diff_prod and not historical_status,
    }
    (EVID / "archive-integrity.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"ARCHIVE INTEGRITY: {len(historical)} historical files checked vs {BASE[:7]}; "
          f"ok={out['ok']} historical_changes={len(diff_exp)} production_changes={len(diff_prod)}")
    if diff_exp:
        print("\n".join(diff_exp[:20]))
    if diff_prod:
        print("\n".join(diff_prod[:20]))
    if historical_status:
        print("\n".join(historical_status[:20]))
    return 0 if out["ok"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
