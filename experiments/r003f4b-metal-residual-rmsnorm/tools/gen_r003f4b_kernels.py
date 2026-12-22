#!/usr/bin/env python3
"""Build experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal
by combining R003.F.4A's unmodified kernels.metal with R003.F.4B's new
residual and RMSNorm kernels."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "experiments/r003f4a-metal-execution-graph/metal/kernels.metal"
ADD = ROOT / "experiments/r003f4b-metal-residual-rmsnorm/metal/r003f4b-kernels.metal"
OUT = ROOT / "experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal"

OUT.write_text(BASE.read_text() + "\n" + ADD.read_text())
print(f"Generated {OUT} ({OUT.stat().st_size} bytes)")
