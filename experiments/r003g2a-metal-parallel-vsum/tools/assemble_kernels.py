#!/usr/bin/env python3
"""R003.G.2A — assemble the production shader read-only from archived
R003.F.4D production kernels plus the new output-parallel strict vsum kernel.

The archived R003.F.4D shader is never modified. `--check` verifies the
checked-in merged shader is byte-identical to a fresh assembly.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003g2a-metal-parallel-vsum"
BASE = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"
NEW = EXP / "metal/r003g2a-vsum-kernels.metal"
OUT = EXP / "metal/kernels.metal"


def build() -> str:
    return (BASE.read_text()
            + "\n// === R003.G.2A OUTPUT-PARALLEL STRICT VSUM ===\n"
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
