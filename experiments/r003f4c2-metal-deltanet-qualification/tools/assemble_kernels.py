#!/usr/bin/env python3
"""R003.F.4C.2 — assemble the merged strict Metal shader.

merged = R003.F.4B kernels (unmodified archive) + R003.F.4C tables
         + R003.F.4C.2 kernels (this assignment's corrected copy)

Run with --check to verify the committed merged file matches a fresh
assembly (the reproduction self-test used by the qualification suite).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
R4B = ROOT / "experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal"
TABLES = EXP / "metal/r003f4c-tables.metal"
KERNELS = EXP / "metal/r003f4c2-kernels.metal"
OUT = EXP / "metal/kernels.metal"


def assemble() -> str:
    return (R4B.read_text()
            + "\n// === R003.F.4C TABLES ===\n"
            + TABLES.read_text()
            + "\n// === R003.F.4C.2 KERNELS ===\n"
            + KERNELS.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = assemble()
    digest = hashlib.sha256(text.encode()).hexdigest()
    if a.check:
        cur = OUT.read_text() if OUT.exists() else ""
        print(f"merged_current={'yes' if OUT.exists() else 'no'} "
              f"matches={cur == text} sha256={digest} bytes={len(text)}")
        return 0 if cur == text else 1
    OUT.write_text(text)
    print(f"wrote {OUT} bytes={len(text)} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
