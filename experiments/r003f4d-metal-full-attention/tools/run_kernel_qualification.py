#!/usr/bin/env python3
"""R003.F.4D strict attention kernel qualification.

Generates deterministic adversarial + random fixtures, compares GPU kernels
against an independent native-CPU C reference (same IEEE contracts), exercises
certification/negative controls, and writes structured evidence + raw logs.
"""
import csv
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r003f4d-metal-full-attention"
TMP = ROOT / "build/tmp/r003f4d"
EV = EXP / "evidence"
LOG = EV / "kernel-logs"
F32_H = EXP / "forth/qualify-f32-ops.fs"
ATTN_H = EXP / "forth/qualify-attn-kernels.fs"
REF_C = EXP / "tools/attn_ref.c"
REF_BIN = TMP / "attn_ref"
GFORTH = os.environ.get("GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


def ensure_dirs():
    TMP.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)


def build_ref():
    subprocess.run(
        ["clang", "-O1", "-ffp-contract=off", "-o", str(REF_BIN), str(REF_C), "-lm"],
        check=True,
    )


def run_cmd(cmd, env=None, timeout=300):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p, time.time() - t0


def gpu_op(harness, op, data, name, timeout=300):
    fx = TMP / f"fx-{name}.bin"
    out = TMP / f"out-{name}.bin"
    fx.write_bytes(data)
    if out.exists():
        out.unlink()
    env = os.environ.copy()
    env.update(
        {
            "TMPDIR": str(TMP),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "R4D_OP": op,
            "R4D_IN": str(fx),
            "R4D_OUT": str(out),
            "R4D_SHADER": str(EXP / "metal/kernels.metal"),
        }
    )
    p, dt = run_cmd([GFORTH, str(harness)], env=env, timeout=timeout)
    (LOG / f"{name}.log").write_text(p.stdout + p.stderr)
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"GPU op {name} failed rc={p.returncode}: {p.stderr[-1000:]}")
    return fx.read_bytes(), out.read_bytes(), dt


def ref_op(mode, fixture, name):
    fx = TMP / f"fx-{name}.bin"
    out = TMP / f"ref-{name}.bin"
    fx.write_bytes(fixture)
    if out.exists():
        out.unlink()
    p, _ = run_cmd([str(REF_BIN), mode, str(fx), str(out)])
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"ref op {name} failed: {p.stderr}")
    return out.read_bytes()


def pack_f32_fixture(n, arrays):
    return struct.pack("<II", n, 0) + b"".join(
        struct.pack("<%dI" % len(a), *a) for a in arrays
    )


def pack_f64_fixture(n, arrays):
    return struct.pack("<II", n, 0) + b"".join(
        struct.pack("<%dQ" % len(a), *a) for a in arrays
    )


def f2b32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def b32f(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def d2b(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def b2d(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def cmp_words(a, b, width):
    if len(a) != len(b):
        return {"length_mismatch": [len(a), len(b)], "diffs": None}
    n = len(a) // width
    fmt = "<%d%s" % (n, "I" if width == 4 else "Q")
    ua = struct.unpack(fmt, a)
    ub = struct.unpack(fmt, b)
    diffs = [(i, hex(ua[i]), hex(ub[i])) for i in range(n) if ua[i] != ub[i]]
    return {"elements": n, "diffs": len(diffs), "first": diffs[:8]}


def f32_special_values():
    return [
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF,
        0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000,
        0x3F800001, 0xBF800001, 0x40000000, 0xC0000000, 0x7F7FFFFF,
        0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FA00001,
        0xFFC00001, 0x7F800001,
    ]


def rand_f32_normal(rng, emin=60, emax=190):
    sign = rng.getrandbits(1) << 31
    e = rng.randint(emin, emax) << 23
    return sign | e | rng.getrandbits(23)


def gen_f32_fixture(n=20000, seed=4401):
    rng = random.Random(seed)
    A, B, C = [], [], []
    specials = f32_special_values()
    for i in range(len(specials)):
        A.append(specials[i])
        B.append(specials[(i * 3) % len(specials)])
        C.append(specials[(i * 5) % len(specials)])
    while len(A) < n:
        mode = rng.randrange(10)
        if mode == 0:
            a, b, c = rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)
        elif mode == 1:
            # subnormal operands
            a = (rng.getrandbits(1) << 31) | rng.randrange(1, 1 << 23)
            b = (rng.getrandbits(1) << 31) | rng.randrange(1, 1 << 23)
            c = (rng.getrandbits(1) << 31) | rng.randrange(1, 1 << 23)
        elif mode == 2:
            # cancellation near a*b + c = 0 (double rounded)
            a, b = rand_f32_normal(rng, 110, 150), rand_f32_normal(rng, 110, 150)
            fa, fb = b32f(a), b32f(b)
            c = f2b32(-(fa * fb))
        elif mode == 3:
            # subnormal result of product
            a = rand_f32_normal(rng, 20, 110)
            b = rand_f32_normal(rng, 20, 110)
            c = 0x00000000
        elif mode == 4:
            # exact sum/difference boundaries
            a = rand_f32_normal(rng, 100, 155)
            b = a
            c = (a ^ 0x80000000) if rng.getrandbits(1) else rng.choice(specials)
        else:
            a = rand_f32_normal(rng)
            b = rand_f32_normal(rng, 80, 170)
            c = rand_f32_normal(rng, 80, 170)
        A.append(a); B.append(b); C.append(c)
    return pack_f32_fixture(n, [A, B, C])


def gen_f64_fixture(n=12000, seed=4402):
    rng = random.Random(seed)
    A, B, C = [], [], []
    specials = [
        0, 1 << 63, 1, (1 << 63) | 1, 0x000FFFFFFFFFFFFF,
        0x0010000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,
        0x3FF0000000000000, 0xBFF0000000000000, 0x7FF0000000000000,
        0xFFF0000000000000, 0x7FF8000000000000, 0x7FF0000000000001,
    ]
    for i in range(len(specials)):
        A.append(specials[i])
        B.append(specials[(i * 3) % len(specials)])
        C.append(specials[(i * 5) % len(specials)])
    while len(A) < n:
        mode = rng.randrange(10)
        if mode == 0:
            a, b, c = rng.getrandbits(64), rng.getrandbits(64), rng.getrandbits(64)
        elif mode == 1:
            # subnormal doubles
            a = (rng.getrandbits(1) << 63) | rng.randrange(1, 1 << 52)
            b = (rng.getrandbits(1) << 63) | rng.randrange(1, 1 << 52)
            c = (rng.getrandbits(1) << 63) | rng.randrange(1, 1 << 52)
        elif mode == 2:
            # cancellation: c = -a*b (rounded double)
            a = d2b(rng.uniform(-1e10, 1e10))
            b = d2b(rng.uniform(-1e10, 1e10))
            try:
                c = d2b(-(b2d(a) * b2d(b)))
            except Exception:
                c = 0
        elif mode == 3:
            # subnormal result product
            a = (rng.getrandbits(1) << 63) | (rng.randint(300, 700) << 52) | rng.getrandbits(52)
            b = (rng.getrandbits(1) << 63) | (rng.randint(300, 700) << 52) | rng.getrandbits(52)
            c = 0
        else:
            a = d2b(rng.uniform(-750, 720))
            b = d2b(rng.uniform(-1e3, 1e3))
            c = d2b(rng.uniform(-1e6, 1e6))
        A.append(a); B.append(b); C.append(c)
    return pack_f64_fixture(n, [A, B, C])


def gen_exp_fixture(n=5000, seed=4403):
    rng = random.Random(seed)
    xs = [
        0.0, -0.0, 1.0, -1.0, 709.0, -745.0, -746.0, 0.5, -0.5,
        -228.1379336486798, 709.782712893384, 709.8, -745.25, -745.3,
        -800.0, float("inf"), float("-inf"), float("nan"),
        math.nextafter(0.0, 1.0), -math.nextafter(0.0, 1.0),
        math.nextafter(709.782712893384, 0.0),
        math.nextafter(-745.1332191019412, -math.inf),
    ]
    while len(xs) < n:
        r = rng.random()
        if r < 0.5:
            xs.append(rng.uniform(-760, 720))
        elif r < 0.8:
            xs.append(rng.uniform(-80, 0))
        else:
            b = rng.getrandbits(64)
            x = b2d(b)
            if math.isfinite(x) and abs(x) < 800:
                xs.append(x)
    return pack_f64_fixture(len(xs), [[d2b(x) for x in xs]])


def gen_gate_fixture(n=5000, seed=4404):
    rng = random.Random(seed)
    specials = f32_special_values()
    A, G = [], []
    for i in range(len(specials)):
        A.append(specials[i])
        G.append(specials[(i * 3) % len(specials)])
    while len(A) < n:
        a = rand_f32_normal(rng, 60, 180) if rng.random() < 0.8 else rng.getrandbits(32)
        if rng.random() < 0.5:
            g = rand_f32_normal(rng, 100, 145)
        else:
            g = rng.getrandbits(32)
        A.append(a); G.append(g)
    return pack_f32_fixture(n, [A, G])


def hdr64(fields):
    b = bytearray(64)
    for i, v in enumerate(fields):
        struct.pack_into("<I", b, i * 4, v & 0xFFFFFFFF)
    return bytes(b)


def gen_scores_fixture(B, maxv, nh, nkv, hd, slot0, seed, special=True):
    rng = random.Random(seed)
    qdim = nh * hd
    kvdim = nkv * hd
    stride = maxv
    scale_bits = 0x3D800000  # 0.0625f == 1/sqrt(256)
    fields = [B, maxv, nh, nkv, hd, qdim, kvdim, scale_bits, slot0, stride, 0, 0,
              0, 0, 0, 0]
    Q = [rand_f32_normal(rng, 90, 160) for _ in range(B * qdim)]
    KV = [rand_f32_normal(rng, 90, 160) for _ in range(stride * kvdim)]
    if special:
        # subnormal / zero / extreme / negative rows
        specials = f32_special_values()
        for b in range(min(B, 2)):
            for hh in range(min(nh, 2)):
                for j in range(hd):
                    Q[(b * qdim + hh * hd + j) % len(Q)] = specials[
                        (j + b * 3 + hh * 5) % len(specials)
                    ]
        for i in range(min(stride, 4)):
            for j in range(hd):
                KV[(i * kvdim + j) % len(KV)] = specials[(j * 7 + i) % len(specials)]
    return hdr64(fields) + struct.pack("<%dI" % len(Q), *Q) + struct.pack(
        "<%dI" % len(KV), *KV
    )


def gen_softmax_fixture(B, nh, slot0, stride, seed, special=False):
    rng = random.Random(seed)
    rows = B * nh
    scores = [0] * (rows * stride)
    for row in range(rows):
        b = row // nh
        nvalid = slot0 + b + 1
        mode = row % 8
        if special:
            specials = f32_special_values()
            for i in range(nvalid):
                scores[row * stride + i] = specials[(i * 5 + row) % len(specials)]
            continue
        if mode == 0:
            # all negative, distinct
            vals = [-float(i + 1) * (0.5 + 0.1 * (row % 5)) for i in range(nvalid)]
        elif mode == 1:
            # max ties and near-equal
            v = 10.0 + row
            vals = [v] * nvalid
            if nvalid > 1:
                vals[1] = struct.unpack("<f", struct.pack("<f", v))[0]
        elif mode == 2:
            # broad dynamic range (exp underflow / subnormal to zero)
            vals = [(-200.0 if i == 0 else -rng.uniform(0, 90)) for i in range(nvalid)]
        elif mode == 3:
            # near-equal cancellation around f32 precision
            base = 16.0
            vals = [base - i * 1.0e-6 for i in range(nvalid)]
        elif mode == 4:
            # signed zeros / subnormal scores
            vals = [0.0 if i % 3 else -0.0 for i in range(nvalid)]
            if nvalid > 1:
                vals[-1] = 1.0e-44
        elif mode == 5:
            # large magnitude
            vals = [rng.uniform(-3.0e38, 3.0e38) for _ in range(nvalid)]
        else:
            vals = [rng.uniform(-30, 30) for _ in range(nvalid)]
        for i in range(nvalid):
            v = vals[i]
            try:
                bits = f2b32(v)
            except OverflowError:
                bits = 0x7F7FFFFF
            # avoid NaN/Inf in normal fixture except intentional subnormals
            e = (bits >> 23) & 0xFF
            if e == 0xFF:
                bits = 0x7F7FFFFF
            scores[row * stride + i] = bits
    fields = [B, nh, slot0, stride, 0, 0] + [0] * 10
    return hdr64(fields) + struct.pack("<%dI" % len(scores), *scores)


def gen_rmshead_fixture(rows, cols, xs, ys, seed, special=True):
    rng = random.Random(seed)
    eps32 = b32f(f2b32(1.0e-6))
    epsbits = d2b(float(eps32))
    fields = [rows, cols, xs, ys, epsbits & 0xFFFFFFFF, epsbits >> 32, 0, 0] + [0] * 8
    X = [rand_f32_normal(rng, 95, 160) for _ in range(rows * xs)]
    W = [rand_f32_normal(rng, 110, 150) for _ in range(cols)]
    if special:
        specials = f32_special_values()
        for r in range(min(rows, 2)):
            for c in range(min(cols, 12)):
                X[r * xs + c] = specials[(r * 7 + c) % len(specials)]
        for c in range(min(cols, 8)):
            W[c] = specials[(c * 3) % len(specials)]
    # pad columns beyond cols with poison values (must not be read/written)
    for r in range(rows):
        for c in range(cols, xs):
            X[r * xs + c] = 0xDEADBEEF
    return hdr64(fields) + struct.pack("<%dI" % len(X), *X) + struct.pack(
        "<%dI" % len(W), *W
    )


def gen_rope_fixture(B, heads, hd, nrot, hs, pos0, seed, special=True):
    rng = random.Random(seed)
    npairs = nrot // 2
    cap = pos0 + B
    base = 10000000.0
    fields = [B, heads, hd, nrot, hs, npairs, pos0, 0, cap] + [0] * 7
    vec = [rand_f32_normal(rng, 95, 160) for _ in range(B * heads * hs)]
    if special:
        specials = f32_special_values()
        for i in range(min(len(vec), 24)):
            vec[i] = specials[i % len(specials)]
    table = []
    for pos in range(cap):
        for kk in range(npairs):
            theta = pos * (base ** ((-2.0 * kk) / nrot))
            table.append(d2b(math.sin(theta)))
            table.append(d2b(math.cos(theta)))
    # table starts at pos 0; only pos0..pos0+B-1 accessed, but fixture contains all cap
    return (
        hdr64(fields)
        + struct.pack("<%dI" % len(vec), *vec)
        + struct.pack("<%dQ" % len(table), *table)
    )


def gen_vsum_fixture(B, nh, nkv, hd, slot0, group_hd=64, seed=4409, special=True):
    rng = random.Random(seed)
    qdim = nh * hd
    kvdim = nkv * hd
    stride = slot0 + B
    groups = (hd + group_hd - 1) // group_hd
    fields = [B, nh, nkv, hd, qdim, kvdim, stride, slot0, groups, 0, 0, 0,
              0, 0, 0, 0]
    probs = [0] * (B * nh * stride)
    for row in range(B * nh):
        b = row // nh
        nvalid = slot0 + b + 1
        mode = row % 4
        for i in range(nvalid):
            if mode == 1:
                p = 0.0
            elif mode == 2 and i == nvalid - 1:
                p = 1.0e-44  # subnormal f32
            else:
                p = rng.random()
            probs[row * stride + i] = f2b32(p)
        for i in range(nvalid, stride):
            probs[row * stride + i] = 0xDEADBEEF
    kvv = [rand_f32_normal(rng, 95, 160) for _ in range(stride * kvdim)]
    if special:
        specials = f32_special_values()
        for i in range(min(len(kvv), 32)):
            kvv[i] = specials[(i * 3) % len(specials)]
    return hdr64(fields) + struct.pack("<%dI" % len(probs), *probs) + struct.pack(
        "<%dI" % len(kvv), *kvv
    )


_LIBS = {}

def _lib(name):
    import ctypes
    if name not in _LIBS:
        _LIBS[name] = ctypes.CDLL(str(ROOT / "build" / name))
    return _LIBS[name]


def ref_native_gate(data):
    import ctypes
    n = struct.unpack_from("<I", data, 0)[0]
    A = struct.unpack_from("<%dI" % n, data, 8)
    G = struct.unpack_from("<%dI" % n, data, 8 + 4 * n)
    AA = (ctypes.c_uint32 * n)(*A)
    GG = (ctypes.c_uint32 * n)(*G)
    OO = (ctypes.c_uint32 * n)()
    fn = _lib("libforth_elementwise.dylib").sigmoid_mul_f32_forth_neon
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn(ctypes.addressof(AA), ctypes.addressof(GG), ctypes.addressof(OO), n)
    return struct.pack("<%dI" % n, *OO)


def ref_native_scores(data):
    import ctypes
    B, maxv, nh, nkv, hd, qdim, kvdim, scale_bits, slot0, stride = struct.unpack_from(
        "<10I", data, 0
    )
    Q = struct.unpack_from("<%dI" % (B * qdim), data, 64)
    KV = struct.unpack_from("<%dI" % (stride * kvdim), data, 64 + 4 * B * qdim)
    QA = (ctypes.c_uint32 * len(Q))(*Q)
    KA = (ctypes.c_uint32 * len(KV))(*KV)
    out = [0] * (B * nh * stride)
    fn = _lib("libforth_attn_cached.dylib").attn_scores_1h_forth_neon
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float]
    scale = b32f(scale_bits)
    bq = ctypes.addressof(QA)
    bk = ctypes.addressof(KA)
    for b in range(B):
        for h in range(nh):
            nv = slot0 + b + 1
            hkv = h // (nh // nkv)
            row = (b * nh + h) * stride
            qoff = (b * qdim + h * hd) * 4
            koff = (hkv * hd) * 4
            tmp = (ctypes.c_uint32 * maxv)()
            fn(bq + qoff, bk + koff, ctypes.addressof(tmp), nv, kvdim * 4, hd, scale)
            for i in range(min(nv, maxv)):
                out[row + i] = tmp[i]
    return struct.pack("<%dI" % len(out), *out)


def ref_native_vsum(data):
    import ctypes
    B, nh, nkv, hd, qdim, kvdim, stride, slot0, groups = struct.unpack_from("<9I", data, 0)
    P = struct.unpack_from("<%dI" % (B * nh * stride), data, 64)
    KV = struct.unpack_from("<%dI" % (stride * kvdim), data, 64 + 4 * B * nh * stride)
    PA = (ctypes.c_uint32 * len(P))(*P)
    KA = (ctypes.c_uint32 * len(KV))(*KV)
    out = [0] * (B * qdim)
    fn = _lib("libforth_attn_cached.dylib").attn_vsum_1h_forth_neon
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    bp = ctypes.addressof(PA)
    bk = ctypes.addressof(KA)
    for b in range(B):
        for h in range(nh):
            nv = slot0 + b + 1
            hkv = h // (nh // nkv)
            rowidx = b * nh + h
            tmp = (ctypes.c_uint32 * hd)()
            fn(bp + rowidx * stride * 4, bk + hkv * hd * 4, ctypes.addressof(tmp), nv,
               kvdim * 4, hd)
            base = b * qdim + h * hd
            for d in range(hd):
                out[base + d] = tmp[d]
    return struct.pack("<%dI" % len(out), *out)


def ref_native_rmshead(data):
    import ctypes
    rows, cols, xs, ys, elo, ehi = struct.unpack_from("<6I", data, 0)
    epsbits = (ehi << 32) | elo
    eps = b2d(epsbits)
    X = struct.unpack_from("<%dI" % (rows * xs), data, 64)
    W = struct.unpack_from("<%dI" % cols, data, 64 + 4 * rows * xs)
    XA = (ctypes.c_uint32 * len(X))(*X)
    WA = (ctypes.c_uint32 * len(W))(*W)
    out = [0] * (rows * ys)
    fn = _lib("libforth_elementwise.dylib").rms_norm_f32_forth_neon
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_size_t, ctypes.c_double]
    bx = ctypes.addressof(XA)
    bw = ctypes.addressof(WA)
    for r in range(rows):
        tmp = (ctypes.c_uint32 * cols)()
        fn(bx + r * xs * 4, bw, ctypes.addressof(tmp), cols, eps)
        base = r * ys
        for c in range(cols):
            out[base + c] = tmp[c]
    return struct.pack("<%dI" % len(out), *out)


def ref_gforth_softmax(data, name):
    fx = TMP / f"fxs-{name}.bin"
    out = TMP / f"refs-{name}.bin"
    fx.write_bytes(data)
    if out.exists():
        out.unlink()
    env = os.environ.copy()
    env.update(
        {
            "TMPDIR": str(TMP),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
            "R4D_IN": str(fx),
            "R4D_OUT": str(out),
        }
    )
    p, _ = run_cmd([GFORTH, str(EXP / "forth/softmax-gforth-ref.fs")], env=env)
    (LOG / f"gforth-softmax-{name}.log").write_text(p.stdout + p.stderr)
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"gforth softmax ref failed: {p.stderr[-500:]}")
    return out.read_bytes()



def main():
    ensure_dirs()
    build_ref()
    results = {}
    t_all = time.time()

    def run_pair(name, harness, gpu_op_name, ref_mode, data, width, ref_fn=None, ref_label=None):
        gpu_fx, gpu_out, dt = gpu_op(harness, gpu_op_name, data, name)
        if ref_fn is not None:
            ref_out = ref_fn(data)
            rlabel = ref_label or "native-cpu"
        else:
            ref_out = ref_op(ref_mode, data, name)
            rlabel = "c-reference"
        c = cmp_words(gpu_out, ref_out, width)
        c.update(
            {
                "gpu_us": round(dt * 1e6, 1),
                "reference": rlabel,
                "fixture_sha256": hashlib.sha256(data).hexdigest(),
                "expected_sha256": hashlib.sha256(ref_out).hexdigest(),
                "actual_sha256": hashlib.sha256(gpu_out).hexdigest(),
            }
        )
        results[name] = c
        print(f"{name}: elements={c.get('elements')} diffs={c['diffs']} t={dt:.1f}s", flush=True)
        return c, gpu_out, ref_out

    # ---- strict f32 ops ----
    f32fix = gen_f32_fixture(20000)
    for opname, refmode in [("fma", "f32fma"), ("add", "f32add"), ("mul", "f32mul")]:
        # fma uses 3 arrays; add/mul use 2; build matching fixture from same generator
        if opname == "fma":
            data = f32fix
        else:
            rng = random.Random(4410 if opname == "add" else 4411)
            N = 12000
            sp = f32_special_values()
            A = [sp[i % len(sp)] for i in range(min(N, len(sp)))]
            B = [sp[(i * 3) % len(sp)] for i in range(len(A))]
            while len(A) < N:
                if rng.random() < 0.5:
                    A.append(rand_f32_normal(rng, 20, 220))
                    B.append(rand_f32_normal(rng, 20, 220))
                else:
                    A.append(rng.getrandbits(32))
                    B.append(rng.getrandbits(32))
            data = pack_f32_fixture(N, [A, B])
            if opname == "add":
                data = pack_f32_fixture(N, [A, B, [0] * N])  # harness reads 2 only
        run_pair(f"f32-{opname}", F32_H, opname, refmode, data, 4)

    # negative control: GPU hardware fmaf (DAZ/FTZ) vs exact CPU reference
    c, hw_out, ref_out = run_pair("f32-fma-hw-negative-control", F32_H, "fma_hw", "f32fma", f32fix, 4)
    results["f32-fma-hw-negative-control"]["expected_nonzero_diffs"] = True
    # Document the guarded normal-domain fast path: hardware fma agrees with
    # the exact integer path when all three operands and the exact result are
    # finite normal binary32 values. Any exceptional value uses the exact path.
    n_f = struct.unpack_from("<I", f32fix, 0)[0]
    A = struct.unpack_from("<%dI" % n_f, f32fix, 8)
    B = struct.unpack_from("<%dI" % n_f, f32fix, 8 + 4 * n_f)
    C = struct.unpack_from("<%dI" % n_f, f32fix, 8 + 8 * n_f)
    E = struct.unpack_from("<%dI" % n_f, ref_out)
    H = struct.unpack_from("<%dI" % n_f, hw_out)
    def _norm(x):
        e = (x >> 23) & 0xFF
        return 1 <= e <= 254
    normal_cases = 0
    normal_diffs = 0
    for a, b, c, e, h in zip(A, B, C, E, H):
        if _norm(a) and _norm(b) and _norm(c) and _norm(e):
            normal_cases += 1
            if e != h:
                normal_diffs += 1
    results["f32-fma-normal-domain"] = {
        "cases": normal_cases,
        "hw_vs_exact_diffs": normal_diffs,
        "definition": "all three inputs normal binary32 and exact result normal binary32; unguarded GPU fma vs exact path",
        "diffs": normal_diffs,
    }

    # ---- strict binary64 ops ----
    b64fix = gen_f64_fixture(12000)
    for opname, refmode in [("badd", "b64add"), ("bmul", "b64mul"), ("bfma", "b64fma")]:
        if opname == "bfma":
            data = b64fix
        else:
            rng = random.Random(4412 if opname == "badd" else 4413)
            N = 8000
            sp = [0, 1 << 63, 1, (1 << 63) | 1, 0x0010000000000000,
                  0x7FEFFFFFFFFFFFFF, 0x3FF0000000000000, 0x7FF8000000000000,
                  0x7FF0000000000000]
            A = [sp[i % len(sp)] for i in range(min(N, len(sp)))]
            B = [sp[(i * 3) % len(sp)] for i in range(len(A))]
            while len(A) < N:
                A.append(d2b(rng.uniform(-1e12, 1e12)))
                B.append(d2b(rng.uniform(-1e12, 1e12)))
            data = pack_f64_fixture(N, [A, B, [0] * N])
        run_pair(f"b64-{opname}", F32_H, opname, refmode, data, 8)

    # ---- exact libm exp + negative control (archived sd_exp_exact_hi) ----
    expfix = gen_exp_fixture(5000)
    run_pair("exp", F32_H, "exp", "exp", expfix, 8)
    run_pair("exp-archived-negative-control", F32_H, "expold", "exp", expfix, 8)
    results["exp-archived-negative-control"]["expected_nonzero_diffs"] = True

    # ---- gate ----
    gatefix = gen_gate_fixture(5000)
    run_pair("gate", F32_H, "gate", "gate", gatefix, 4, ref_fn=ref_native_gate, ref_label="native-cpu-sigmoid-mul")

    # ---- attention kernels ----
    # scores configs
    s1 = gen_scores_fixture(1, 17, 8, 2, 256, 0, 4420)
    run_pair("scores-08b-b1", ATTN_H, "scores", "scores", s1, 4, ref_fn=ref_native_scores, ref_label="native-cpu-attn-scores")
    s2 = gen_scores_fixture(4, 40, 24, 4, 256, 3, 4421)
    run_pair("scores-27b-b4-partial", ATTN_H, "scores", "scores", s2, 4, ref_fn=ref_native_scores, ref_label="native-cpu-attn-scores")

    # softmax configs (finite adversarial + exceptional values)
    sm1 = gen_softmax_fixture(4, 8, 5, 12, 4430, special=False)
    _, smg, smr = run_pair("softmax-finite", ATTN_H, "softmax", "softmax", sm1, 4, ref_fn=lambda d: ref_gforth_softmax(d, "softmax-finite"), ref_label="gforth-softmax-f32")
    sm2 = gen_softmax_fixture(3, 4, 1, 8, 4431, special=True)
    run_pair("softmax-exceptional", ATTN_H, "softmax", "softmax", sm2, 4, ref_fn=lambda d: ref_gforth_softmax(d, "softmax-exceptional"), ref_label="gforth-softmax-f32")

    # negative control: f32-accumulated softmax candidate on finite fixture
    # (recompute approximate probabilities in Python)
    B, nh, slot0, stride = struct.unpack_from("<4I", sm1, 0)
    scores = struct.unpack_from("<%dI" % (B * nh * stride), sm1, 64)
    neg_prob = bytearray()
    rows = B * nh
    # Parse reference softmax output layout: max(rows*4), exp(rows*stride*8), probs(rows*stride*4)
    ref_max_len = rows * 4
    ref_exp_len = rows * stride * 8
    ref_probs = smr[ref_max_len + ref_exp_len :]
    approx_probs = [0] * (rows * stride)
    for row in range(rows):
        b = row // nh
        nvalid = slot0 + b + 1
        src = [b32f(scores[row * stride + i]) for i in range(nvalid)]
        m = src[0]
        for v in src[1:]:
            m = v if (m < v) else m
        terms = []
        total = 0.0
        for v in src:
            e = b32f(f2b32(math.exp(float(v) - float(m))))
            terms.append(e)
            total = b32f(f2b32(total + e))
        inv = b32f(f2b32(1.0 / total))
        for i, e in enumerate(terms):
            approx_probs[row * stride + i] = f2b32(e * inv)
    approx_bytes = struct.pack("<%dI" % len(approx_probs), *approx_probs)
    diffs = sum(
        1
        for i in range(len(approx_probs))
        if struct.unpack_from("<I", ref_probs, i * 4)[0] != approx_probs[i]
    )
    results["softmax-f32-accum-negative-control"] = {
        "elements": len(approx_probs),
        "diffs": diffs,
        "expected_nonzero_diffs": True,
    }
    print(f"softmax-f32-accum-negative-control: diffs={diffs}", flush=True)

    # head RMSNorm stride configs
    r1 = gen_rmshead_fixture(8, 256, 512, 256, 4440, special=True)
    run_pair("rmshead-hd256", ATTN_H, "rmshead", "rmshead", r1, 4, ref_fn=ref_native_rmshead, ref_label="native-cpu-rmsnorm")
    r2 = gen_rmshead_fixture(5, 17, 25, 19, 4441, special=True)
    run_pair("rmshead-odd", ATTN_H, "rmshead", "rmshead", r2, 4, ref_fn=ref_native_rmshead, ref_label="native-cpu-rmsnorm")

    # RoPE configs
    ro1 = gen_rope_fixture(4, 8, 256, 64, 256, 0, 4450, special=True)
    run_pair("rope-pos0-b4", ATTN_H, "rope", "rope", ro1, 4)
    ro2 = gen_rope_fixture(2, 4, 256, 64, 256, 1024, 4451, special=True)
    run_pair("rope-pos1024-b2", ATTN_H, "rope", "rope", ro2, 4)

    # Vsum configs
    v1 = gen_vsum_fixture(4, 8, 2, 256, 5, 64, 4460, special=True)
    run_pair("vsum-08b-b4", ATTN_H, "vsum", "vsum", v1, 4, ref_fn=ref_native_vsum, ref_label="native-cpu-attn-vsum")
    v2 = gen_vsum_fixture(2, 24, 4, 256, 7, 64, 4461, special=True)
    run_pair("vsum-27b-b2", ATTN_H, "vsum", "vsum", v2, 4, ref_fn=ref_native_vsum, ref_label="native-cpu-attn-vsum")

    # Save key adversarial fixture bytes for permanent evidence
    adv = EV / "adversarial"
    adv.mkdir(parents=True, exist_ok=True)
    (adv / "exp-counterexample-input.bin").write_bytes(
        struct.pack("<II", 1, 0) + struct.pack("<Q", d2b(-228.1379336486798))
    )
    # tiny f32 subnormal negative-control fixture
    tiny = pack_f32_fixture(
        8,
        [
            [0x00000001, 0x00800000, 0x007FFFFF, 0x3F800000, 0x00000001, 0x00800000, 0x807FFFFF, 0x7F7FFFFF],
            [0x3F800000, 0x00000001, 0x3F800000, 0x00000001, 0x00000001, 0x3F800000, 0x3F800000, 0x00000001],
            [0, 0, 0x80000000, 0xBF800000, 0x80000000, 0, 0, 0xFF7FFFFF],
        ],
    )
    (adv / "f32-subnormal-negative-fixture.bin").write_bytes(tiny)

    summary = {
        "tool": "run_kernel_qualification.py",
        "date": time.strftime("%Y-%m-%d"),
        "gforth": GFORTH,
        "elapsed_s": round(time.time() - t_all, 2),
        "results": results,
    }
    (EV / "kernel-qualification.json").write_text(json.dumps(summary, indent=2) + "\n")
    bad = [k for k, v in results.items()
           if "negative-control" not in k and v.get("diffs") not in (0, None)]
    neg_bad = [k for k, v in results.items()
               if "negative-control" in k and not (isinstance(v.get("diffs"), int) and v["diffs"] > 0)]
    print("RESULT", "PASS" if not bad and not neg_bad else f"FAIL:{bad + neg_bad}")
    print("expected negative control diffs:",
          {k: v["diffs"] for k, v in results.items() if "negative-control" in k})
    return 0 if not bad and not neg_bad else 1


if __name__ == "__main__":
    sys.exit(main())
