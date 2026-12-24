#!/usr/bin/env python3
"""R003.G.2D — reproduce the host-libm non-correct-rounding measurements and
the DD sigmoid error bound used in CERTIFICATION-ANALYSIS.md.

Outputs `evidence/numerical-bounds.json`. Deterministic seeds; host = tested
Apple M3 Max macOS arm64 libsystem_m. Two checks:

1. CPU-only: compare `math.exp`/`math.log` (host libm) to 100-digit Decimal
   correctly-rounded binary64 values over deterministic f32 inputs.
2. GPU: compile the production merged shader plus a qualification-only probe
   kernel (same `dd_exp_fast`/`dd_add`/`dd_div` path as sigmoid) and measure
   the max relative error of the DD pair `hi+lo` against 100-digit Decimal
   sigmoid over 5,000 f32 inputs with |x| in [1e-12, 36].
"""
from __future__ import annotations

import array
import json
import math
import random
import struct
import sys
from decimal import Decimal, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g2d"
sys.path.insert(0, str(ROOT / "experiments/r003g1-metal-performance-characterization/tools"))

DD_PROBE = r'''
kernel void r2d_sigmoid_dd_probe(device const uint *raw_bits [[buffer(0)]],
                                 device uint *hi_bits  [[buffer(1)]],
                                 device uint *lo_bits  [[buffer(2)]],
                                 constant ExecElemParams &p [[buffer(3)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    float x = as_type<float>(raw_bits[idx]);
    DdPair e = dd_exp_fast(-x);
    DdPair den = dd_add(e, {1.0f, 0.0f});
    DdPair s = dd_div({1.0f, 0.0f}, den);
    hi_bits[idx] = as_type<uint>(s.hi);
    lo_bits[idx] = as_type<uint>(s.lo);
}
'''


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def order_index(bits: int) -> int:
    """Monotonic IEEE binary64 index in ULP units."""
    if bits >> 63:
        return -(bits & 0x7FFFFFFFFFFFFFFF)
    return bits


def ulp_distance(a: float, b: float) -> int:
    ba = struct.unpack("<Q", struct.pack("<d", a))[0]
    bb = struct.unpack("<Q", struct.pack("<d", b))[0]
    return abs(order_index(ba) - order_index(bb))


def frac_ulp_error(got: float, exact_dec: Decimal, exact_float: float) -> float:
    ulp = math.ulp(exact_float)
    return float(abs(Decimal.from_float(got) - exact_dec)) / ulp


def measure_libm():
    rng = random.Random(20261224)
    with localcontext() as ctx:
        ctx.prec = 100
        # 19,000 random f32 exp inputs spanning finite normal range.
        exp_n = 19000
        exp_vals = [f32(rng.uniform(-80.0, 80.0)) for _ in range(2 * exp_n)]
        exp_vals = [v for v in exp_vals if v != 0.0][:exp_n]
        exp_mismatch = 0
        exp_max = 0
        exp_max_frac = 0.0
        exp_examples = []
        for x in exp_vals:
            got = math.exp(x)
            exact_dec = Decimal(x).exp()
            exact = float(exact_dec)
            d = ulp_distance(got, exact)
            frac = frac_ulp_error(got, exact_dec, exact)
            if frac > exp_max_frac:
                exp_max_frac = frac
            if d:
                exp_mismatch += 1
                if d > exp_max:
                    exp_max = d
                if len(exp_examples) < 5 and d == 1:
                    exp_examples.append({
                        "x_f32": x, "x_bits": f"0x{f32_bits(x):08x}",
                        "libm_bits": f"0x{struct.unpack('<Q', struct.pack('<d', got))[0]:016x}",
                        "exact_bits": f"0x{struct.unpack('<Q', struct.pack('<d', exact))[0]:016x}"})
        # 12,820 random positive normal f32 log inputs.
        log_n = 12820
        log_vals = []
        while len(log_vals) < log_n:
            e = rng.uniform(-100.0, 100.0)
            v = f32(2.0 ** e * rng.uniform(1.0, 2.0))
            if math.isfinite(v) and v > 0.0 and f32_bits(v) not in (0, 0x7F800000):
                log_vals.append(v)
        log_mismatch = 0
        log_max = 0
        log_max_frac = 0.0
        log_examples = []
        for x in log_vals:
            got = math.log(x)
            exact_dec = Decimal(x).ln()
            exact = float(exact_dec)
            d = ulp_distance(got, exact)
            frac = frac_ulp_error(got, exact_dec, exact)
            if frac > log_max_frac:
                log_max_frac = frac
            if d:
                log_mismatch += 1
                if d > log_max:
                    log_max = d
                if len(log_examples) < 5 and d == 1:
                    log_examples.append({
                        "x_f32": x, "x_bits": f"0x{f32_bits(x):08x}",
                        "libm_bits": f"0x{struct.unpack('<Q', struct.pack('<d', got))[0]:016x}",
                        "exact_bits": f"0x{struct.unpack('<Q', struct.pack('<d', exact))[0]:016x}"})
    return {
        "exp": {"samples": len(exp_vals), "seed": 20261224,
                "distribution": "uniform f32 in [-80, 80]",
                "mismatch_count": exp_mismatch,
                "mismatch_pct": 100.0 * exp_mismatch / len(exp_vals),
                "max_ulp_error_integer": exp_max,
                "max_ulp_error_fractional": exp_max_frac,
                "examples": exp_examples},
        "log": {"samples": len(log_vals), "seed": 20261224,
                "distribution": "positive normal f32 spanning 2^[-100,100]",
                "mismatch_count": log_mismatch,
                "mismatch_pct": 100.0 * log_mismatch / len(log_vals),
                "max_ulp_error_integer": log_max,
                "max_ulp_error_fractional": log_max_frac,
                "examples": log_examples},
    }


def measure_dd_sigmoid():
    from metal_ctypes import MetalContext, pack_u32s
    shader_path = TMP / "r003g2d-dd-probe-shader.metal"
    shader_path.parent.mkdir(parents=True, exist_ok=True)
    shader_path.write_text((EXP / "metal/kernels.metal").read_text() + "\n" + DD_PROBE)
    ctx = MetalContext()
    lib = ctx.library_from_file(shader_path)
    pipe = ctx.pipeline(lib, "r2d_sigmoid_dd_probe")
    rng = random.Random(20261224)
    n = 5000
    vals = []
    while len(vals) < n:
        if rng.random() < 0.5:
            v = rng.uniform(1.0e-12, 36.0) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            v = rng.gauss(0.0, 5.0)
            if not (1.0e-12 <= abs(v) <= 36.0):
                continue
        vb = f32(v)
        if 1.0e-12 <= abs(vb) <= 36.0:
            vals.append(vb)
    raw = array.array("I", [f32_bits(v) for v in vals]).tobytes()
    inp = ctx.buffer(n * 4, raw)
    hi = ctx.buffer(n * 4)
    lo = ctx.buffer(n * 4)
    grid = ((n + 127) // 128 * 128, 1, 1)
    ctx.dispatch(pipe, [(inp.handle, 0), (hi.handle, 0), (lo.handle, 0)],
                 pack_u32s(n, 0, 0, 0), grid, (128, 1, 1))
    hb = array.array("I"); hb.frombytes(hi.read(n * 4))
    lb = array.array("I"); lb.frombytes(lo.read(n * 4))
    max_rel = 0.0
    worst = None
    with localcontext() as ctxdec:
        ctxdec.prec = 100
        for i, v in enumerate(vals):
            h = bits_f32(hb[i]); l = bits_f32(lb[i])
            dd = Decimal(h) + Decimal(l)
            xd = Decimal(v)
            exact = Decimal(1) / (Decimal(1) + (-xd).exp())
            rel = abs(dd - exact) / exact
            relf = float(rel)
            if relf > max_rel:
                max_rel = relf
                worst = {"x_f32": v, "x_bits": f"0x{f32_bits(v):08x}",
                         "dd_rel_error": relf}
    return {"samples": n, "seed": 20261224,
            "domain": "|x| in [1e-12, 36] f32 (uniform mix + gaussian 0,5)",
            "dd_max_relative_error": max_rel, "worst": worst}


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    libm = measure_libm()
    dd = measure_dd_sigmoid()
    doc = {"description": "R003.G.2D numerical bound verification (host libm non-correct rounding; DD sigmoid error)",
           "host_libm": libm, "dd_sigmoid": dd}
    out = EV / "numerical-bounds.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", out)
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
