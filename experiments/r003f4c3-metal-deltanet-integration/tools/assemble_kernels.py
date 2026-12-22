#!/usr/bin/env python3
"""R003.F.4C.3 — assemble the strict Metal shader for this experiment.

merged = r003f4b base kernels (copy in this experiment; q8/bf16 + corrected
         RMSNorm Stage-1 guard) + R003.F.4C tables + R003.F.4C.3 linear-
         attention kernels (corrected DeltaNet guard + corrected head RMSNorm).

Run with --check to verify metal/kernels.metal matches a fresh assembly.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
BASE = EXP / "metal/r003f4b-base-kernels.metal"
TABLES = EXP / "metal/r003f4c-tables.metal"
KERNELS = EXP / "metal/r003f4c3-kernels.metal"
PROBE = EXP / "metal/probe_ftz.metal"
OUT = EXP / "metal/kernels.metal"


def assemble() -> str:
    return (BASE.read_text()
            + "\n// === R003.F.4C TABLES ===\n"
            + TABLES.read_text()
            + "\n// === R003.F.4C.3 KERNELS ===\n"
            + KERNELS.read_text()
            + "\n// === R003.F.4C.3 DEVICE ARITHMETIC PROBE ===\n"
            + PROBE.read_text())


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
