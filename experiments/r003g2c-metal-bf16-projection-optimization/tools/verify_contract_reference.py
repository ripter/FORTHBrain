#!/usr/bin/env python3
"""R003.G.2C Milestone 2 — independent binary64 reference vs CPU incumbent.

Checks that the independent Python/NumPy model of the incumbent `TIER-FUSED2`
contract (`bf16_harness.pyref_*`: exact products, eight scalar lanes
k == l mod 8, tree ((l0+l2)+(l4+l6)) + ((l1+l3)+(l5+l7)), trailing-odd-row
tail rule, scalar tail, final RNE to binary32) reproduces the production
Forth-authored ARM64 kernel (`r002_bf16_f2_pw_ldnp`, `gemm_bf16_f32_forth_neon`)
bit-for-bit on finite inputs, including odd M, odd K, K < 16 and tails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tools"))
import bf16_harness as H  # noqa: E402


def main() -> int:
    cpu = H.CpuReference()
    rng = np.random.default_rng(1234)
    cases = []
    total = 0
    bad = 0
    for M in (1, 2, 3, 7, 8, 9, 16, 31):
        for K in (8, 12, 15, 16, 17, 23, 24, 31, 32, 33, 40, 63, 64, 80, 127, 128, 257):
            for B in (1, 4):
                w = ((rng.integers(0x3800, 0x4100, size=M * K, dtype=np.uint32) ^
                      (rng.integers(0, 2, size=M * K, dtype=np.uint32) << 15)) & 0xffff).astype(np.uint16)
                W = w.reshape(M, K)
                X = (rng.standard_normal((B, K)).astype(np.float32) * np.float32(0.5))
                ref = cpu.run(W, X)
                py = H.py_ref(W, X)
                d = H.diff_words(ref, py)
                total += 1
                bad += int(d["bit_diffs"] != 0)
                cases.append({"M": M, "K": K, "B": B, **d})
    # Semantics probes: exact zero sum sign, single-term exactness, order sensitivity.
    probes = {}
    W = np.zeros((2, 16), dtype=np.uint16)
    X = np.zeros((1, 16), dtype=np.float32)
    X[0, ::2] = np.float32(1.0)
    W[0, 1] = np.float32(-0.0).view(np.uint32).astype(np.uint16) >> 16
    probes["signed_zero_row"] = H.diff_words(cpu.run(W, X), H.py_ref(W, X))
    # Order-sensitive cancellation fixture (K=16): two associations differ.
    W = np.full((2, 16), 0x3f80, dtype=np.uint16)       # w = 1.0
    X = np.zeros((1, 16), dtype=np.float32)
    xb = [0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
          0x33800000, 0x33800000, 0x3f800000, 0x3f800000,
          0x3f000000, 0x3f800000, 0x3f800000, 0x3f800000,
          0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]
    X[0] = np.array(xb, dtype=np.uint32).view(np.float32)
    exact = float(np.sum(X[0].astype(np.float64)))
    probes["order_fixture"] = {
        "cpu": [int(v) for v in cpu.run(W, X).view(np.uint32).ravel()],
        "py": [int(v) for v in H.py_ref(W, X).view(np.uint32).ravel()],
        "exact_sum_f32_bits": int(np.float32(exact).view(np.uint32)),
        "naive_sequential_f32_bits": int(np.float32(np.float32(
            sum(np.float32(v) for v in X[0]))).view(np.uint32)),
    }
    doc = {"cases": total, "cases_with_bit_differences": bad, "rows": cases, "probes": probes}
    out = EXP / "evidence/contract-reference-check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"cases={total} with_differences={bad} probes={probes}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
