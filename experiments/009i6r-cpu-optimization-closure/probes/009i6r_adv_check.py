#!/usr/bin/env python3
"""009I.6.R — independent adversarial differential check of the 009I.6 native
elementwise and normalization kernels.

This script is written for the independent verification assignment. It does not
reuse the 009I.6 fixtures or reference script: it generates its own adversarial
binary32 inputs (including values and lengths outside the 009I.6 sweep), runs the
Forth-authored ARM64 kernels through `009i6r-adv-runner.fs` (serial and pooled
variants, several worker counts), and compares every output element against a
reference written here with Python binary64 arithmetic and the platform libm
`exp` (the same `_exp` symbol the kernels call).

Comparison rule: exact uint32 bit equality, except that where the reference is
NaN the kernel output is required only to be NaN (payload propagation is checked
separately by the portable-vs-native probes, not here).
"""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
RUNNER = ROOT / "experiments/009i6r-cpu-optimization-closure/probes/009i6r-adv-runner.fs"
OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/tmp/009i6r/data/adv"

OPS = {0: "rmsnorm", 1: "silu_mul", 2: "sigmoid_mul", 3: "vec_add"}
SPECIAL = [
    0x00000000, 0x80000000,            # +0, -0
    0x00000001, 0x80000001,            # +-min subnormal
    0x007FFFFF, 0x807FFFFF,            # +-max subnormal
    0x00800000, 0x80800000,            # +-min normal
    0x3F800000, 0xBF800000,            # +-1
    0x42B17218, 0xC2B17218,            # +-88.7
    0x42C80000, 0xC2C80000,            # +-100
    0x44317218, 0xC4317218,            # +-709.78
    0x44318000, 0xC4318000,            # +-710
    0x60AD78EC, 0xE0AD78EC,            # +-1e20
    0x7149F2CA, 0xF149F2CA,            # +-1e30
    0x7F7FFFFF, 0xFF7FFFFF,            # +-max finite
    0x7F800000, 0xFF800000,            # +-Inf
    0x7FC00001,                        # quiet NaN (payload 1)
    0x7F800001, 0xFF800001,            # signaling NaN
]


def u32_to_f64(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u))[0]


def f64_to_u32(v: float) -> int:
    with np.errstate(over="ignore", invalid="ignore"):
        return int(np.float32(v).view(np.uint32))


def is_nan_u32(u: int) -> bool:
    return (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0


def ieee_div(x: float, y: float) -> float:
    """IEEE-754 division for the cases where Python raises instead of returning
    +-Inf / NaN (x / 0 with x != 0, and 0 / 0)."""
    try:
        return x / y
    except ZeroDivisionError:
        if x == 0.0 or math.isnan(x):
            return math.nan
        return math.copysign(math.inf, x) * math.copysign(1.0, y)


def ref_rmsnorm(a: list[int], b: list[int], eps: float) -> list[int]:
    n = len(a)
    acc = 0.0
    for u in a:
        v = u32_to_f64(u)
        acc += v * v
    inv = ieee_div(1.0, math.sqrt(acc / float(n) + eps))
    return [f64_to_u32((u32_to_f64(x) * inv) * u32_to_f64(w)) for x, w in zip(a, b)]


def ref_silu_mul(a: list[int], b: list[int]) -> list[int]:
    out = []
    for gu, uu in zip(a, b):
        g = u32_to_f64(gu)
        u = u32_to_f64(uu)
        try:
            e = math.exp(-g)
        except OverflowError:
            e = math.inf
        out.append(f64_to_u32((g / (e + 1.0)) * u))
    return out


def ref_sigmoid_mul(a: list[int], b: list[int]) -> list[int]:
    out = []
    for xu, gu in zip(a, b):
        x = u32_to_f64(xu)
        g = u32_to_f64(gu)
        try:
            e = math.exp(-g)
        except OverflowError:
            e = math.inf
        out.append(f64_to_u32(x * (1.0 / (e + 1.0))))
    return out


def ref_vec_add(a: list[int], b: list[int]) -> list[int]:
    return [f64_to_u32(u32_to_f64(x) + u32_to_f64(y)) for x, y in zip(a, b)]


REFS = {0: None, 1: ref_silu_mul, 2: ref_sigmoid_mul, 3: ref_vec_add}


def rng_bits(seed: int, n: int, lo: float, hi: float) -> list[int]:
    r = np.random.default_rng(seed)
    vals = r.uniform(lo, hi, size=n).astype(np.float32)
    return [int(v) for v in vals.view(np.uint32)]


def special_mix(seed: int, n: int) -> list[int]:
    r = np.random.default_rng(seed)
    return [int(r.choice(SPECIAL)) for _ in range(n)]


def build_cases() -> list[dict]:
    cases: list[dict] = []

    def add(op: int, n: int, a: list[int], b: list[int], eps: float = 1e-6, tag: str = ""):
        assert len(a) == n and len(b) == n
        cases.append({"op": op, "n": n, "eps": eps, "a": a, "b": b, "tag": tag})

    # --- RMSNorm: lengths around the 4-wide / 8-wide loop boundaries -----------
    for n in [1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65,
              127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4096, 5120, 5121]:
        add(0, n, rng_bits(1000 + n, n, -32.0, 32.0), rng_bits(2000 + n, n, -2.0, 2.0),
            1e-6, f"rms.uniform.n{n}")
    # order-sensitive left-to-right accumulation: one large square then many small ones
    for n in [8, 16, 17, 64, 65]:
        a = [f64_to_u32(1e10)] + [f64_to_u32(1e5)] * (n - 1)
        add(0, n, a, [f64_to_u32(1.0)] * n, 1e-6, f"rms.order.n{n}")
        a2 = [f64_to_u32(1e5)] * (n - 1) + [f64_to_u32(1e10)]
        add(0, n, a2, [f64_to_u32(1.0)] * n, 1e-6, f"rms.order_rev.n{n}")
    # binary64 accumulation requirement (1e20^2 overflows binary32)
    add(0, 16, [f64_to_u32(1e20)] * 16, [f64_to_u32(1.0)] * 16, 1e-6, "rms.1e20")
    add(0, 300, [f64_to_u32(3.4028235e38)] * 300, [f64_to_u32(1.0)] * 300, 1e-5, "rms.maxfinite")
    add(0, 64, [0x00000001] * 64, [f64_to_u32(1.0)] * 64, 1e-6, "rms.subnormal")
    add(0, 64, [0x00000000] * 64, [f64_to_u32(1.0)] * 64, 0.0, "rms.zero_eps0")
    add(0, 64, [0x00000000] * 64, [f64_to_u32(1.0)] * 64, 1e-6, "rms.zero_eps1e-6")
    add(0, 37, special_mix(77, 37), rng_bits(78, 37, -1.0, 1.0), 1e-6, "rms.special")
    add(0, 5121, rng_bits(79, 5121, -1e-3, 1e-3), rng_bits(80, 5121, -1.0, 1.0), 1e-12, "rms.tiny.eps1e-12")

    # --- SiLU / sigmoid: ELEM-EXP-POOL-MIN (2048) boundary and tails ----------
    for op in (1, 2):
        for n in [1, 7, 8, 9, 15, 16, 17, 2047, 2048, 2049, 2050, 4095, 4096, 4097, 6144, 17408]:
            add(op, n, rng_bits(3000 + op * 100 + n, n, -6.0, 6.0), rng_bits(4000 + op * 100 + n, n, -3.0, 3.0),
                1e-6, f"{OPS[op]}.uniform.n{n}")
        add(op, 64, special_mix(500 + op, 64), rng_bits(600 + op, 64, -2.0, 2.0), 1e-6, f"{OPS[op]}.special")
        add(op, 64, rng_bits(700 + op, 64, -2.0, 2.0), special_mix(800 + op, 64), 1e-6, f"{OPS[op]}.special_b")
        add(op, 2048, special_mix(900 + op, 2048), rng_bits(950 + op, 2048, -2.0, 2.0), 1e-6, f"{OPS[op]}.special.pool")
        # values straddling the libm exp overflow threshold in binary64
        edge = [f64_to_u32(v) for v in (-709.0, -709.7, -709.78, -709.79, -710.0, -88.7, -88.72, -88.73,
                                         88.7, 100.0, 1e-30, -1e-30)]
        add(op, len(edge), edge, [f64_to_u32(1.25)] * len(edge), 1e-6, f"{OPS[op]}.exp_edge")

    # --- vec-add: ELEM-ADD-POOL-MIN (16384) boundary, tails, signed zeros -----
    for n in [1, 7, 8, 9, 15, 16, 17, 1024, 16383, 16384, 16385, 40960]:
        add(3, n, rng_bits(7000 + n, n, -1e3, 1e3), rng_bits(8000 + n, n, -1e3, 1e3), 1e-6, f"vecadd.uniform.n{n}")
    add(3, 32, special_mix(9100, 32), special_mix(9200, 32), 1e-6, "vecadd.special")
    add(3, 8, [0x80000000] * 8, [0x00000000] * 8, 1e-6, "vecadd.negzero_plus_poszero")
    add(3, 8, [0x80000000] * 8, [0x80000000] * 8, 1e-6, "vecadd.negzero_plus_negzero")
    add(3, 8, [0x7F7FFFFF] * 8, [0x7F7FFFFF] * 8, 1e-6, "vecadd.overflow")
    add(3, 16385, [f64_to_u32(1e30)] * 16385, [f64_to_u32(1e-30)] * 16385, 1e-6, "vecadd.wide_exponent.pool")
    return cases


def write_cases(cases: list[dict], path: Path) -> None:
    with open(path, "wb") as f:
        for c in cases:
            f.write(struct.pack("<IId", c["op"], c["n"], c["eps"]))
            f.write(np.array(c["a"], dtype=np.uint32).tobytes())
            f.write(np.array(c["b"], dtype=np.uint32).tobytes())


def run_forth(inp: Path, out: Path, nw: int) -> str:
    env = os.environ.copy()
    env.update({
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "XDG_CACHE_HOME": str(ROOT / "build/tmp/009i6r/gforth-cache"),
        "OPENBLAS_NUM_THREADS": "1",
        "TERM": "xterm-256color",
        "FB_ADV_IN": str(inp),
        "FB_ADV_OUT": str(out),
        "FB_ADV_NW": str(nw),
    })
    res = subprocess.run([GFORTH, str(RUNNER)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0 or "ADV_RUN_DONE" not in res.stdout:
        raise RuntimeError(f"runner failed nw={nw} rc={res.returncode}\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")
    return res.stdout


def read_outputs(path: Path) -> list[tuple[int, int, list[int], list[int]]]:
    data = path.read_bytes()
    off = 0
    recs = []
    while off < len(data):
        op, n = struct.unpack_from("<II", data, off)
        off += 8
        s = np.frombuffer(data, dtype=np.uint32, count=n, offset=off).tolist()
        off += 4 * n
        p = np.frombuffer(data, dtype=np.uint32, count=n, offset=off).tolist()
        off += 4 * n
        recs.append((op, n, s, p))
    return recs


def compare(got: list[int], exp: list[int]) -> tuple[int, list[dict]]:
    bad = 0
    samples = []
    for i, (g, e) in enumerate(zip(got, exp)):
        if g == e:
            continue
        if is_nan_u32(e) and is_nan_u32(g):
            continue
        bad += 1
        if len(samples) < 4:
            samples.append({"index": i, "got": f"0x{g:08x}", "exp": f"0x{e:08x}"})
    return bad, samples


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = build_cases()
    inp = OUT_DIR / "cases.bin"
    write_cases(cases, inp)
    refs = []
    for c in cases:
        if c["op"] == 0:
            refs.append(ref_rmsnorm(c["a"], c["b"], c["eps"]))
        else:
            refs.append(REFS[c["op"]](c["a"], c["b"]))
    summary = {"cases": len(cases), "elements": sum(c["n"] for c in cases), "runs": []}
    total_bad = 0
    for nw in (1, 4, 8, 10):
        out = OUT_DIR / f"out_nw{nw}.bin"
        log = run_forth(inp, out, nw)
        guard_bad = sum(int(ln.split("guard_bad=")[1]) for ln in log.splitlines() if ln.startswith("ADV_CASE"))
        recs = read_outputs(out)
        assert len(recs) == len(cases), (len(recs), len(cases))
        mism_serial = mism_pool = 0
        details = []
        for c, ref, (op, n, s, p) in zip(cases, refs, recs):
            assert op == c["op"] and n == c["n"]
            bs, ss = compare(s, ref)
            bp, sp = compare(p, ref)
            mism_serial += bs
            mism_pool += bp
            if bs or bp:
                details.append({"tag": c["tag"], "op": OPS[op], "n": n, "serial_bad": bs, "pool_bad": bp,
                                "serial_sample": ss, "pool_sample": sp})
        total_bad += mism_serial + mism_pool + guard_bad
        summary["runs"].append({"workers": nw, "serial_mismatches": mism_serial, "pooled_mismatches": mism_pool,
                                "guard_bad": guard_bad, "details": details[:10]})
        print(f"ADV_CHECK nw={nw} cases={len(cases)} elements={summary['elements']} "
              f"serial_mismatches={mism_serial} pooled_mismatches={mism_pool} guard_bad={guard_bad}")
        for d in details[:10]:
            print("  MISMATCH", json.dumps(d))
    summary["total_failures"] = total_bad
    (OUT_DIR / "adv_results.json").write_text(json.dumps(summary, indent=1))
    print(f"ADV_SUMMARY total_failures={total_bad} status={'PASS' if total_bad == 0 else 'FAIL'}")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
