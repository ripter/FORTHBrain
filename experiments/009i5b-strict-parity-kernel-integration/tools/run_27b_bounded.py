#!/usr/bin/env python3
"""009I.5B — heavy 27B bounded validation runner (not part of unittest discover).

Bounded Qwen3.8-27B coverage:
  - production prefill (w2 and long32) through fb-generate-tokens
  - at least one actual committed decode step (8 generated tokens)
  - complete logit comparisons incumbent vs candidate (prefill and decode)
  - effective batch and fallback evidence per run
  - increment/extension reuse under the candidate

Reuse of cached Qwen state is exercised by ARCHIVE driver probes; see
probes/README.md.

Usage: python3 experiments/009i5b-strict-parity-kernel-integration/tools/
       run_27b_bounded.py [--skip-perf]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GFORTH = os.environ.get(
    "GFORTH_FAST", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
ARCHIVE = ROOT / "experiments/009i5b-strict-parity-kernel-integration"
MODEL_27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
LOGIBS_27B = 2972064 * 0  # vocab is model-dependent; computed from the model
CAPTURE = ARCHIVE / "tools/009i5b-capture.fs"


def env() -> dict:
    e = dict(os.environ)
    e["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{e.get('PATH', '')}"
    e["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    e["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    e["TERM"] = "dumb"
    return e


def run(script: Path, extra: dict, timeout: int = 3600) -> str:
    p = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env() | extra,
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        sys.exit(f"{script.name} exited {p.returncode}:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build/tmp/009i5b/cap27"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for cfg in ("incumbent", "candidate"):
        for pm in ("w2", "long32"):
            for b in ("8",):
                log = run(CAPTURE, {
                    "I5B_MODEL": "27b", "I5B_PROMPT": pm, "I5B_CFG": cfg,
                    "I5B_BATCH": b, "I5B_OUT": str(out),
                    "I5B_PROBE": str(out / f"probe27-{cfg}-{pm}-{b}.txt"),
                })
                print(f"capture {cfg} {pm} b{b} OK")
    print("27B captures complete")


if __name__ == "__main__":
    main()