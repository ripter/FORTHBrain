#!/usr/bin/env python3
"""Assemble the R003.F.4D shader from the archived R003.F.4C.3 combined source
plus the new full-attention/KV kernels (read-only on prior archives)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/r003f4c3-metal-deltanet-integration/metal/kernels.metal"
DATA = ROOT / "experiments/r003f4d-metal-full-attention/metal/r003f4d-exp-data.metal"
NEW = ROOT / "experiments/r003f4d-metal-full-attention/metal/r003f4d-kernels.metal"
OUT = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"


def build():
    base = BASE.read_text()
    data = DATA.read_text()
    new = NEW.read_text()
    return base + "\n\n" + data + "\n\n" + new


def main():
    text = build()
    if "--check" in sys.argv:
        if not OUT.exists():
            print(f"MISSING {OUT}")
            return 1
        if OUT.read_text() != text:
            print(f"STALE {OUT}")
            return 1
        print(f"OK {OUT} ({len(text)} bytes)")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
