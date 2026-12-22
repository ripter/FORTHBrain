#!/usr/bin/env python3
"""Run and verify R003.F.4B whole-model numerical qualification probes (0.8B & 27B)."""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
PROBE = EXP / "forth" / "numerical-r003f4b-probe.fs"
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

MODELS = [
    ("08b", "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf", "8", "0"),
    ("27b", "/Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf", "10", "1"),
]


def parse_kv(line: str) -> dict:
    out = {}
    for m in re.finditer(r"(\w+)=([^\s]+)", line):
        k, v = m.group(1), m.group(2)
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def run_model(tag: str, path: str, workers: str, is27b: str) -> dict:
    EV.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["NQ_MODEL"] = path
    env["NQ_WORKERS"] = workers
    env["NQ_IS27B"] = is27b
    t0 = time.monotonic()
    proc = subprocess.run(
        [GFORTH, str(PROBE)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.monotonic() - t0
    log_path = EV / f"numerical-validation-{tag}.log"
    log_path.write_text(proc.stdout + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else ""))
    if proc.returncode != 0:
        raise RuntimeError(f"Probe failed for {tag} (rc={proc.returncode}): {proc.stdout[-1200:]}\n{proc.stderr[-1200:]}")

    cases = []
    meta = {"model": tag, "model_path": path, "elapsed_s": round(dt, 2), "cases": cases}
    for line in proc.stdout.splitlines():
        if "NQ_START " in line:
            meta.update(parse_kv(line[line.index("NQ_START "):]))
        elif "CASE name=" in line:
            cases.append(parse_kv(line[line.index("CASE name="):]))
        elif "NQ_LIVE_BUFS_OPEN=" in line:
            meta.update(parse_kv(line[line.index("NQ_LIVE_BUFS_OPEN="):]))
        elif "NQ_LIVE_BUFS_CLOSED=" in line:
            meta.update(parse_kv(line[line.index("NQ_LIVE_BUFS_CLOSED="):]))

    failures = []
    for c in cases:
        if c.get("diffs", -1) != 0:
            failures.append(f"{c.get('name')}: diffs={c.get('diffs')}")
        if c.get("nonfin", 0) != 0:
            failures.append(f"{c.get('name')}: nonfin={c.get('nonfin')}")
        if c.get("tok_diffs", 0) != 0:
            failures.append(f"{c.get('name')}: tok_diffs={c.get('tok_diffs')}")
        if c.get("name") == "overflow_recovery" and c.get("caught", 0) != 1:
            failures.append("overflow_recovery: overflow not caught")
    if meta.get("NQ_LIVE_BUFS_CLOSED", -1) != 0 or meta.get("NQ_LIVE_GRPS_CLOSED", -1) != 0:
        failures.append(f"leak on close: bufs={meta.get('NQ_LIVE_BUFS_CLOSED')} grps={meta.get('NQ_LIVE_GRPS_CLOSED')}")
    if meta.get("NQ_DEPTH", -1) != 0 or meta.get("NQ_FDEPTH", -1) != 0:
        failures.append(f"stack imbalance: depth={meta.get('NQ_DEPTH')} fdepth={meta.get('NQ_FDEPTH')}")
    meta["all_pass"] = (len(failures) == 0 and len(cases) > 0)
    meta["failures"] = failures

    out_json = EV / f"numerical-validation-{tag}.json"
    out_json.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[{tag}] cases={len(cases)} elapsed={dt:.1f}s all_pass={meta['all_pass']} failures={failures}")
    return meta


def main() -> int:
    targets = sys.argv[1:] or ["08b", "27b"]
    ok = True
    for tag, path, workers, is27b in MODELS:
        if tag in targets:
            res = run_model(tag, path, workers, is27b)
            ok = ok and res["all_pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
