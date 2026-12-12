#!/usr/bin/env python3
"""Independent IEEE-754 binary64 reference verification for 009I.6 elementwise
and normalization operations against captured native ARM64 output buffers."""
import json
import math
import struct
import sys
from pathlib import Path


def f32_to_f64(u32: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def f64_to_f32_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def read_f32_u32(path: Path) -> list[int]:
    data = path.read_bytes()
    return [struct.unpack_from("<I", data, i)[0] for i in range(0, len(data), 4)]


def ref_rmsnorm(xs: list[int], ws: list[int], eps: float) -> list[int]:
    n = len(xs)
    if n == 0:
        return []
    acc = 0.0
    for u in xs:
        v = f32_to_f64(u)
        acc += v * v
    inv_rms = 1.0 / math.sqrt(acc / float(n) + eps)
    return [f64_to_f32_u32((f32_to_f64(x) * inv_rms) * f32_to_f64(w)) for x, w in zip(xs, ws)]


def ref_silu_mul(gs: list[int], us: list[int]) -> list[int]:
    out = []
    for gu, uu in zip(gs, us):
        g = f32_to_f64(gu)
        u = f32_to_f64(uu)
        try:
            eg = math.exp(-g)
        except OverflowError:
            eg = math.inf
        if math.isinf(g) and g < 0 and math.isinf(eg):
            sig_g = math.nan
        else:
            sig_g = g / (eg + 1.0)
        out.append(f64_to_f32_u32(sig_g * u))
    return out


def ref_sigmoid_mul(xs: list[int], gs: list[int]) -> list[int]:
    out = []
    for xu, gu in zip(xs, gs):
        x = f32_to_f64(xu)
        g = f32_to_f64(gu)
        try:
            eg = math.exp(-g)
        except OverflowError:
            eg = math.inf
        sig = 1.0 / (eg + 1.0)
        out.append(f64_to_f32_u32(x * sig))
    return out


def ref_vec_add(as_: list[int], bs: list[int]) -> list[int]:
    return [f64_to_f32_u32(f32_to_f64(a) + f32_to_f64(b)) for a, b in zip(as_, bs)]


def compare_u32(got: list[int], exp: list[int]) -> tuple[int, list[dict]]:
    diffs = []
    for idx, (g, e) in enumerate(zip(got, exp)):
        if g != e:
            # Allow IEEE quiet NaN payload differences only if both are NaN
            gf = f32_to_f64(g)
            ef = f32_to_f64(e)
            if math.isnan(gf) and math.isnan(ef) and g == e:
                continue
            diffs.append({"index": idx, "got": f"0x{g:08x}", "exp": f"0x{e:08x}"})
    return len(diffs), diffs[:5]


def main() -> int:
    fixture_dir = Path(sys.argv[1])
    results = []
    total_fail = 0
    for op, fn in [
        ("rmsnorm", lambda d: ref_rmsnorm(read_f32_u32(d / "x.bin"), read_f32_u32(d / "w.bin"), 1e-6)),
        ("silu_mul", lambda d: ref_silu_mul(read_f32_u32(d / "a.bin"), read_f32_u32(d / "b.bin"))),
        ("sigmoid_mul", lambda d: ref_sigmoid_mul(read_f32_u32(d / "a.bin"), read_f32_u32(d / "b.bin"))),
        ("vec_add", lambda d: ref_vec_add(read_f32_u32(d / "a.bin"), read_f32_u32(d / "b.bin"))),
    ]:
        d = fixture_dir / op
        got = read_f32_u32(d / "out_native.bin")
        exp = fn(d)
        ndiff, sample = compare_u32(got, exp)
        if ndiff != 0:
            total_fail += 1
        results.append({"op": op, "elements": len(got), "u32_mismatches": ndiff, "sample": sample})
        print(f"PY_REF op={op} elements={len(got)} mismatches={ndiff}")
    out_json = fixture_dir / "python_ref_results.json"
    out_json.write_text(json.dumps({"total_fail": total_fail, "ops": results}, indent=2))
    return 1 if total_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
