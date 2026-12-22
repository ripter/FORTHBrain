#!/usr/bin/env python3
"""R003.F.4C.3 — strict RMSNorm (full-row and head-wise) fixture generator/runner.

Fixture layout matches forth/qualify-rmsnorm-fixture.fs:
  header: magic u32 0x334e4d52, rows u32, cols u32, flags u32, eps f64 bits,
          pad u64 0  (32 bytes)
  body:   x[rows*cols] u32, w[cols] u32
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ASG = ROOT / "build/tmp/r003f4c3"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MAGIC = 0x334E4D52
F32_EPS = 1e-6
EPS_BITS_F32 = 0x358637BD


def u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def f32_to_u32(f: float) -> int:
    return struct.unpack("<I", struct.pack("<f", f))[0]


def widen_f32_eps(f: float = F32_EPS) -> int:
    # eps is an f32 model constant widened exactly to binary64
    f32_bits = struct.pack("<f", f)
    f32 = struct.unpack("<f", f32_bits)[0]
    return struct.unpack("<Q", struct.pack("<d", f32))[0]


def write_fixture(path: Path, rows: int, cols: int, x: list[int], w: list[int],
                  eps_bits: int) -> None:
    assert len(x) == rows * cols and len(w) == cols
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<IIIIQQ", MAGIC, rows, cols, 0, eps_bits, 0))
        f.write(struct.pack(f"<{len(x)}I", *[v & 0xFFFFFFFF for v in x]))
        f.write(struct.pack(f"<{len(w)}I", *[v & 0xFFFFFFFF for v in w]))


def read_results(path: Path) -> dict:
    data = path.read_bytes()
    magic, rows, cols, flags, eps_bits, pad = struct.unpack_from("<IIIIQQ", data, 0)
    assert magic == MAGIC, hex(magic)
    n = rows * cols
    off = 32
    gpu = struct.unpack_from(f"<{n}I", data, off); off += n * 4
    cpu = struct.unpack_from(f"<{n}I", data, off); off += n * 4
    neon = struct.unpack_from(f"<{n}I", data, off); off += n * 4
    return {"rows": rows, "cols": cols, "eps_bits": eps_bits,
            "gpu": gpu, "cpu": cpu, "neon": neon}


def cpu_rmsnorm_row(xb: list[int], wb: list[int], eps_bits: int) -> list[int]:
    """Independent Python model of rms-norm-f32 (binary64 L->R, f32 y)."""
    n = len(xb)
    s = 0.0
    for u in xb:
        v = u32_to_f32(u)
        s = s + (v * v)
    eps = struct.unpack("<d", struct.pack("<Q", eps_bits))[0]
    inv = 1.0 / math.sqrt(s / n + eps)
    out = []
    for u, wu in zip(xb, wb):
        v = u32_to_f32(u)
        wv = u32_to_f32(wu)
        r = (v * inv) * wv
        out.append(f32_to_u32(r))
    return out


def gen_fixture(a) -> None:
    kind = a.kind
    rows = a.rows
    cols = a.cols
    rng = random.Random(a.seed)
    if getattr(a, "eps_bits", None):
        eps_bits = int(a.eps_bits, 0)
    else:
        eps_bits = widen_f32_eps(a.eps if a.eps is not None else F32_EPS)

    def rand_f32_norm(lo_exp=-6, hi_exp=6):
        return f32_to_u32((rng.random() * 2 - 1) * (2.0 ** rng.randint(lo_exp, hi_exp)))

    if kind == "random":
        x = [rand_f32_norm() for _ in range(rows * cols)]
        w = [f32_to_u32(rng.uniform(0.5, 1.5) * (1 if rng.random() < 0.5 else -1)) for _ in range(cols)]
    elif kind == "edge":
        # deterministic edge rows, cols as given
        def row_from(vals):
            r = vals + [0] * cols
            return [f32_to_u32(v) if isinstance(v, float) else v for v in r[:cols]]
        special = []
        special.append(row_from([0.0] * cols))
        special.append(row_from([-0.0] * cols))
        special.append(row_from([0x00000001] * cols))
        special.append(row_from([0x7F7FFFFF] * cols))
        r = row_from([0.0] * cols); r[3] = 0x7F800000; special.append(r)
        r = row_from([0.0] * cols); r[7] = 0x7FC00001; special.append(r)
        r = row_from([0.0] * cols); r[11] = 0x7F800000; r[12] = 0.0; special.append(r)
        special.append(row_from([1.0 if i % 2 == 0 else -1.0 for i in range(cols)]))
        special.append(row_from([(i % 7) * 1e-3 for i in range(cols)]))
        special.append(row_from([2.0 ** rng.randint(-20, 20) for _ in range(cols)]))
        special.append(row_from([2.0 ** (-47) if i == 0 else 2.0 ** (47) for i in range(cols)]))
        special.append(row_from([2.0 ** 47 if i == 0 else 2.0 ** (-47) for i in range(cols)]))
        x = []
        for i in range(rows):
            if i < len(special):
                x.extend(special[i])
            else:
                x.extend(rand_f32_norm() for _ in range(cols))
        w = []
        for i in range(cols):
            if i == 1:
                w.append(f32_to_u32(0.0))
            elif i == 2:
                w.append(0x80000000)
            elif i == 3:
                w.append(0x00000001)
            elif i == 4:
                w.append(0x7F800000)
            elif i == 5:
                w.append(0x7FC00001)
            else:
                w.append(rand_f32_norm())
    elif kind == "adversarial_wide":
        x = []
        for r in range(rows):
            row = []
            for c in range(cols):
                if c == 0:
                    row.append(f32_to_u32(2.0 ** rng.randint(20, 46)))
                elif c == 1:
                    row.append(f32_to_u32(2.0 ** rng.randint(-47, -40)))
                elif c % 3 == 0:
                    row.append(0x00000000)
                else:
                    row.append(rand_f32_norm(-30, 30))
            x.extend(row)
        w = [f32_to_u32(2.0 ** rng.randint(-20, 5)) for _ in range(cols)]
    elif kind == "ftz_boundary":
        # Target Stage-1 guard at he=25: p = inv_rms*x*w in [2^-102, 2^-101),
        # where the FMA residual and t.lo*w are subnormal/flushable.
        # One large element sets inv_rms; one tiny element gets scaled by w[1].
        x = []
        wm = rng.randrange(1 << 23)
        for r in range(rows):
            big_exp = rng.choice([43, 44, 45])
            big_bits = ((127 + big_exp) << 23) | rng.randrange(1 << 23)
            tiny_exp = rng.choice([-47, -46])
            tiny_bits = ((127 + tiny_exp) << 23) | rng.randrange(1 << 23)
            row = [0] * cols
            row[0] = big_bits
            row[1] = tiny_bits
            x.extend(row)
        w = [0] * cols
        w[0] = f32_to_u32(1.0)
        w_exp = int(a.wexp) if a.wexp is not None else -15
        if a.wmant:
            wm = int(a.wmant, 0)
        w[1] = ((127 + w_exp) << 23) | (wm & 0x7FFFFF)
        for c in range(2, cols):
            w[c] = 0
    elif kind == "nan_payload":
        payloads = [0x7FC00001, 0x7FC00000, 0xFFC00001, 0x7F800001, 0xFF800001,
                    0x7FFFFFFF, 0xFFFFFFFF]
        x = []
        for r in range(rows):
            row = [0] * cols
            for c in range(min(cols, 16)):
                v = rng.choice(payloads + [0x7F800000, 0xFF800000, 0x00000000,
                                           0x80000000, 0x00000001, 0x807FFFFF,
                                           f32_to_u32(1.0), f32_to_u32(-2.5)])
                row[c] = v
            row[(r % cols)] = payloads[r % len(payloads)]
            x.extend(row)
        w = []
        for c in range(cols):
            if c < 8:
                w.append(payloads[c % len(payloads)])
            elif c % 5 == 0:
                w.append(0x7F800000)
            elif c % 7 == 0:
                w.append(0x00000000)
            elif c % 11 == 0:
                w.append(0x00000001)
            else:
                w.append(f32_to_u32(1.0))
    elif kind == "square_ftz":
        # x near the old lower gate 2^-47..2^-46: x^2 ~ 2^-94 and the exact
        # two_prod residual can be subnormal (< 2^-126) and flushed.
        x = []
        for r in range(rows):
            row = [0] * cols
            for c in range(cols):
                if c % 2 == 0:
                    exp = rng.choice([-47, -46, -45])
                    mant = rng.choice([0x000001, 0x000003, 0x000101, 0x400001,
                                       0x7FFFFF, rng.randrange(1 << 23)])
                    row[c] = ((127 + exp) << 23) | (mant & 0x7FFFFF)
                else:
                    row[c] = f32_to_u32(1.0)
            x.extend(row)
        w = [f32_to_u32(1.0 + (rng.random() - 0.5) * 0.1) for _ in range(cols)]
    elif kind == "rounding_boundary":
        x = []
        for r in range(rows):
            row = []
            for c in range(cols):
                e = rng.randint(-12, 12)
                m = rng.choice([0, 1, 2, 0x7FFFFF, 0x400000, rng.randrange(1 << 23)])
                sign = rng.choice([0, 0x80000000])
                row.append(sign | ((127 + e) << 23) | (m & 0x7FFFFF))
            x.extend(row)
        w = []
        for c in range(cols):
            e = rng.randint(-8, 8)
            m = rng.choice([0, 1, 2, 0x7FFFFF, 0x400000, rng.randrange(1 << 23)])
            sign = rng.choice([0, 0x80000000])
            w.append(sign | ((127 + e) << 23) | (m & 0x7FFFFF))
    elif kind == "ftz_grid":
        # deterministic search grid around the predicted FTZ-sensitive bin.
        # rows = combinations of big/tiny mantissa probes; w fixed per call.
        x = []
        big_m = [0, 1, 0x100, 0x101, 0x400000, 0x7FFFFF]
        for r in range(rows):
            big_exp = 40 + (r % 7)
            tiny_exp = -47 + ((r // 7) % 4)
            bm = big_m[(r // 28) % len(big_m)]
            tm = (r * 2654435761) & 0x7FFFFF
            big = struct.unpack("<f", struct.pack("<I", ((127 + big_exp) << 23) | bm))[0]
            tiny = struct.unpack("<f", struct.pack("<I", ((127 + tiny_exp) << 23) | tm))[0]
            row = [0] * cols
            row[0] = f32_to_u32(big)
            row[1] = f32_to_u32(tiny)
            x.extend(row)
        w = [0] * cols
        w[0] = f32_to_u32(1.0)
        wm = int(a.wmant, 0) if a.wmant else 0
        w_exp = int(a.wexp) if a.wexp is not None else -15
        w[1] = ((127 + w_exp) << 23) | (wm & 0x7FFFFF)
        for c in range(2, cols):
            w[c] = 0
    else:
        raise SystemExit(f"unknown kind {kind}")

    x = [v & 0xFFFFFFFF if isinstance(v, int) else f32_to_u32(v) for v in x]
    w = [v & 0xFFFFFFFF if isinstance(v, int) else f32_to_u32(v) for v in w]
    write_fixture(Path(a.out), rows, cols, x, w, eps_bits)
    print(f"wrote {a.out} kind={kind} rows={rows} cols={cols} eps_bits=0x{eps_bits:016x}")


def run_fixture(a) -> None:
    ASG.mkdir(parents=True, exist_ok=True)
    (ASG / "pids").mkdir(parents=True, exist_ok=True)
    res = Path(a.results) if a.results else ASG / "rmsnorm-results.bin"
    env = os.environ.copy()
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/cache")
    env["TMPDIR"] = str(ASG)
    env["R4C3_FIXTURE"] = str(Path(a.fixture).resolve())
    env["R4C3_RESULTS"] = str(res.resolve())
    env["R4C3_PIPELINE"] = a.pipeline
    if a.shader:
        env["R4C3_SHADER"] = str(Path(a.shader).resolve())
    if a.debug_layer:
        env["MTL_DEBUG_LAYER"] = "1"
    else:
        env.pop("MTL_DEBUG_LAYER", None)
    proc = subprocess.run(
        [GFORTH, str(EXP / "forth/qualify-rmsnorm-fixture.fs")],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
        timeout=a.timeout, check=False)
    out = proc.stdout + (("\n--- STDERR ---\n" + proc.stderr) if proc.stderr else "")
    if a.log:
        Path(a.log).write_text(out)
    print(out.rstrip())
    rc = proc.returncode
    if rc == 0 and res.exists():
        r = read_results(res)
        rows, cols = r["rows"], r["cols"]
        n = rows * cols
        strict_diff = sum(1 for x, y in zip(r["gpu"], r["cpu"]) if x != y)
        first = next((i for i, (x, y) in enumerate(zip(r["gpu"], r["cpu"])) if x != y), -1)
        # independent Python reference check against the harness's CPU reference
        py_diffs = 0
        for row in range(rows):
            xr = list(struct.unpack_from(f"<{cols}I", Path(a.fixture).read_bytes(),
                                         32 + row * cols * 4))
            woff = 32 + rows * cols * 4
            wr = list(struct.unpack_from(f"<{cols}I", Path(a.fixture).read_bytes(), woff))
            ref = cpu_rmsnorm_row(xr, wr, r["eps_bits"])
            for c in range(cols):
                got = r["cpu"][row * cols + c]
                if got != ref[c] and not (math.isnan(u32_to_f32(got)) and math.isnan(u32_to_f32(ref[c]))):
                    py_diffs += 1
        print(f"PARSE rows={rows} cols={cols} gpu_cpu_strict_diffs={strict_diff} "
              f"first_diff={first} python_cpu_diffs={py_diffs}")
        if a.json:
            Path(a.json).write_text(json.dumps({
                "rows": rows, "cols": cols, "eps_bits": r["eps_bits"],
                "gpu_cpu_strict_diffs": strict_diff, "first_diff": first,
                "python_cpu_diffs": py_diffs,
            }, indent=2) + "\n")
    return 0 if rc == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--kind", default="random")
    g.add_argument("--rows", type=int, default=48)
    g.add_argument("--cols", type=int, default=128)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--eps", type=float, default=None)
    g.add_argument("--eps-bits", default=None)
    g.add_argument("--wmant", default=None)
    g.add_argument("--wexp", type=int, default=None)
    g.add_argument("--out", required=True)
    g.set_defaults(func=gen_fixture)
    r = sub.add_parser("run")
    r.add_argument("--fixture", required=True)
    r.add_argument("--results", default=None)
    r.add_argument("--pipeline", default="rmsnorm_f32_exact")
    r.add_argument("--shader", default=None)
    r.add_argument("--log", default=None)
    r.add_argument("--json", default=None)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--debug-layer", action="store_true", default=False)
    r.set_defaults(func=run_fixture)
    a = ap.parse_args()
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
