#!/usr/bin/env python3
"""R003.G.2B — assemble the production shader read-only from the archived
R003.G.2A merged production shader plus the new R003.G.2B strict Q8_0 kernels.

The archived R003.G.2A shader is never modified. `--check` verifies the
checked-in merged shader is byte-identical to a fresh assembly.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2b-metal-q8-projection-optimization"
BASE = ROOT / "experiments/r003g2a-metal-parallel-vsum/metal/kernels.metal"
NEW = EXP / "metal/r003g2b-q8-kernels.metal"
OUT = EXP / "metal/kernels.metal"


def build() -> str:
    return (BASE.read_text()
            + "\n// === R003.G.2B STRICT Q8_0 PROJECTION OPTIMIZATION CANDIDATES ===\n"
            + NEW.read_text())


def main() -> int:
    text = build()
    digest = hashlib.sha256(text.encode()).hexdigest()
    if "--check" in sys.argv:
        if not OUT.exists():
            print(f"MISSING {OUT}")
            return 1
        if OUT.read_text() != text:
            print(f"STALE {OUT}")
            return 1
        print(f"OK {OUT} ({len(text)} bytes) sha256={digest}")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} bytes) sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
