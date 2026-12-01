#!/usr/bin/env python3
"""Independent F10 probe: archive hashes, runner defaults, inventory consistency."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/<user>/dev/FORTHBrain")
BUILD = (ROOT / "build").resolve()
EXP = (ROOT / "experiments").resolve()
BASELINE = "18467d114e69aa542a6b90c690cf829e74bc0cd7"
fails = []

print("=== baseline archive integrity (working tree vs commit blobs) ===")
out = subprocess.check_output(["git", "ls-tree", "-r", "-z", BASELINE, "--", "experiments"], cwd=ROOT)
n = 0
for entry in out.split(b"\0"):
    if not entry:
        continue
    meta, rel_b = entry.split(b"\t", 1)
    blob = meta.split()[2].decode()
    rel = rel_b.decode()
    work = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    git = hashlib.sha256(subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT)).hexdigest()
    if work != git:
        fails.append(f"archive changed: {rel}")
    n += 1
print(f"checked {n} files tracked under experiments/ at {BASELINE}: all byte-identical to commit: {n and not any(f.startswith('archive changed') for f in fails)}")

print("\n=== all active bench/run*.py default and opt-in destinations ===")
runners = sorted(ROOT.glob("bench/run*.py"))
print(f"count: {len(runners)}")
for runner in runners:
    code = (
        "import importlib.util, pathlib; "
        f"s = importlib.util.spec_from_file_location('m', {str(runner)!r}); "
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
        "print(pathlib.Path(m.OUT).resolve())"
    )
    env_def = dict(os.environ); env_def.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    env_opt = dict(os.environ, FORTHBRAIN_UPDATE_ARCHIVES="1")
    d = Path(subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_def,
                            capture_output=True, text=True, check=True).stdout.strip())
    o = Path(subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_opt,
                            capture_output=True, text=True, check=True).stdout.strip())
    ok = d.is_relative_to(BUILD) and not d.is_relative_to(EXP) and o.is_relative_to(EXP)
    print(f"{runner.name:32s} default={d.relative_to(ROOT)}  optin={o.relative_to(ROOT)}  {'OK' if ok else 'FAIL'}")
    if not ok:
        fails.append("runner " + runner.name)

print("\n=== inventory consistency ===")
inv = json.loads((ROOT / "experiments/008d-release-blocker-closure/archive-output-inventory.json").read_text())
paths = [e["path"] for e in inv["active_entry_points"]]
print("inventory entries:", len(paths), "| summary:", inv["summary"]["total_active_entry_points_inventoried"])
missing = [p for p in paths if not (ROOT / p).exists()]
print("inventoried paths missing on disk:", missing)
if missing:
    fails.append("missing inventory paths")

actual = sorted(
    [str(p.relative_to(ROOT)) for p in ROOT.glob("bench/run*.py")]
    + [str(p.relative_to(ROOT)) for p in ROOT.glob("bench/build*.sh")]
    + [str(p.relative_to(ROOT)) for p in ROOT.glob("tests/test_*.py")]
    + [str(p.relative_to(ROOT)) for p in ROOT.glob("examples/*")]
    + [str(p.relative_to(ROOT)) for p in ROOT.glob("probes/*") if p.is_file()]
)
print("actual active files:", len(actual), "| inventoried:", len(paths))
not_inv = [p for p in actual if p not in paths]
extra = [p for p in paths if p not in actual]
print("actual not inventoried:", not_inv)
print("inventoried but not actual:", extra)
if not_inv:
    fails.append("uninventoried active files")

print("\n=== tests that write outputs: declarations ===")
for tf in sorted(ROOT.glob("tests/test_*.py")):
    txt = tf.read_text()
    decls = []
    if "OUT_DIR" in txt:
        decls.append("OUT_DIR")
    if "resolve_output_dir" in txt:
        decls.append("resolve_output_dir")
    if "experiments/" in txt and "FORTHBRAIN_UPDATE_ARCHIVES" not in txt and tf.name != "test_release_blockers_008d.py":
        decls.append("UNGUARDED experiments/ reference")
    print(f"{tf.name:34s} {', '.join(decls) if decls else 'no persistent output'}")

print("\n=== report count discrepancy note ===")
print("008D REPORT/release-readiness say 49 entry points; inventory and filesystem enumerate 48.")
print("008D REPORT says 279 archive files; baseline commit actually has", n, "tracked files under experiments/.")

print("FAILURES:", fails)
sys.exit(1 if fails else 0)
