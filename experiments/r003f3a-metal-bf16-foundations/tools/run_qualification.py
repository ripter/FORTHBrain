#!/usr/bin/env python3
"""Run the R003.F.3A bounded BF16 qualification harness and archive raw output."""
from __future__ import annotations
import hashlib, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
BUILD = ROOT / "build/tmp/r003f3a"
LIBDIR = BUILD / "lib"

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    Build = BUILD
    Build.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-C", str(EXP), "metal-build"], check=True, cwd=ROOT)
    gforth = os.environ.get("GFORTH", "gforth-fast")
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(BUILD),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_R003F3A_LIBDIR": str(LIBDIR),
    })
    cmd = [gforth, str(EXP / "forth/qualify-bf16.fs")]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    raw = p.stdout + p.stderr
    (EVID / "qualification-raw.log").write_text(raw)
    meta = {
        "command": cmd,
        "exit_code": p.returncode,
        "gforth": gforth,
        "kernels_sha256": sha256(EXP / "metal/bf16-ref-kernels.metal"),
        "module_sha256": sha256(EXP / "forth/metal-bf16-ref.fs"),
        "harness_sha256": sha256(EXP / "forth/qualify-bf16.fs"),
        "bridge_sha256": sha256(EXP / "metal/bridge.m"),
    }
    import json
    (EVID / "qualification-run-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    if p.returncode != 0:
        print(raw[-4000:])
        print(f"QUALIFICATION FAILED rc={p.returncode}", file=sys.stderr)
        return p.returncode
    r = subprocess.run([sys.executable, str(EXP / "tools/analyze_qualification.py")], cwd=ROOT)
    return r.returncode

if __name__ == "__main__":
    raise SystemExit(main())
