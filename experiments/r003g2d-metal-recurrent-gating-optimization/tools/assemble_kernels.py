#!/usr/bin/env python3
"""R003.G.2D — assemble the merged production shader from the archived
R003.G.2C production shader plus the generated TS tables and the R003.G.2D
strict recurrent-gating candidate kernels. Archived sources are read-only;
`--check` verifies the checked-in merged shader matches a fresh assembly."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
BASE = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization/metal/kernels.metal"
TABLES = EXP / "metal/r003g2d-tables.metal"
LOGDATA = EXP / "metal/r003g2d-log-data.metal"
KERNELS = EXP / "metal/r003g2d-gate-kernels.metal"
OUT = EXP / "metal/kernels.metal"


def build() -> str:
    base = BASE.read_text()
    # Retain the archived exact gate/decay kernel under a non-production name
    # for negative-control history; production binds the corrected exact kernel
    # appended below (fixes the archived SdDD split/cancellation and libm-exp
    # rounding defects found in this assignment).
    old = "kernel void ssm_gate_decay_f32_exact("
    if base.count(old) != 1:
        raise RuntimeError("archived gate/decay kernel anchor missing")
    base = base.replace(old, "kernel void ssm_gate_decay_f32_exact_archived(", 1)
    old2 = "kernel void ssm_decay_from_g_exact("
    if base.count(old2) != 1:
        raise RuntimeError("archived decay-from-g kernel anchor missing")
    base = base.replace(old2, "kernel void ssm_decay_from_g_exact_archived(", 1)
    old3 = "kernel void ssm_sigmoid_f32_exact("
    if base.count(old3) != 1:
        raise RuntimeError("archived sigmoid kernel anchor missing")
    base = base.replace(old3, "kernel void ssm_sigmoid_f32_exact_archived(", 1)
    return (base
            + "\n// === R003.G.2D STRICT RECURRENT GATING/DECAY OPTIMIZATION ===\n"
            + TABLES.read_text()
            + "\n"
            + LOGDATA.read_text()
            + "\n"
            + KERNELS.read_text())


def main() -> int:
    text = build()
    digest = hashlib.sha256(text.encode()).hexdigest()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"STALE {OUT}")
            return 1
        print(f"OK {OUT} ({len(text)} bytes) sha256={digest}")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT} ({len(text)} bytes) sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
