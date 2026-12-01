#!/usr/bin/env python3
"""Independent F03 probe: Q8_1 boundary/tiny/ordinary cases, portable vs native vs GGML."""
import ctypes as ct
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path("/Users/<user>/dev/FORTHBrain")
BUILD = ROOT / "build"

fb_q = ct.CDLL(str(BUILD / "libforth_quantize.dylib"))
fb_q41 = ct.CDLL(str(BUILD / "libforth_q4_1.dylib"))
ggml = ct.CDLL(str(BUILD / "libggml_opt_driver.dylib"))
q_nat = fb_q.quantize_f32_q8_1_forth_neon
q_nat.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]; q_nat.restype = ct.c_int
dot_nat = fb_q41.dot_q4_1_q8_1_forth_neon
dot_nat.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]; dot_nat.restype = ct.c_float
q_gg = ggml.ggml_quant_q8_1
q_gg.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]; q_gg.restype = None
dot_gg = ggml.ggml_dot_q4_1_q8_1_one
dot_gg.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]; dot_gg.restype = ct.c_float

def f32_from_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]

lo = f32_from_bits(0x02FE0003)
hi = f32_from_bits(0x02FE0004)
d_lo = np.float32(lo) / np.float32(127.0)
d_hi = np.float32(hi) / np.float32(127.0)
with np.errstate(over="ignore", divide="ignore"):
    inv_lo = np.float32(1.0) / d_lo
    inv_hi = np.float32(1.0) / d_hi
print("threshold 0x02fe0003:", repr(lo), "d=", repr(d_lo), "1/d=", repr(inv_lo))
print("threshold 0x02fe0004:", repr(hi), "d=", repr(d_hi), "1/d=", repr(inv_hi))
assert math.isinf(float(inv_lo)) and math.isfinite(float(inv_hi))

rng = np.random.default_rng(20261201)
cases = [
    ("overflow_2048", np.full(32, 2048.0, np.float32), 3, "reject", False),
    ("overflow_neg2048", np.full(32, -2048.0, np.float32), 3, "reject", False),
    ("nan", np.array([np.nan] + [1.0]*31, np.float32), 1, "reject", False),
    ("posinf", np.array([np.inf] + [1.0]*31, np.float32), 1, "reject", False),
    ("neginf", np.array([-np.inf] + [1.0]*31, np.float32), 1, "reject", False),
    ("d_overflow", np.array([8.4e6, -8.4e6] + [0.0]*30, np.float32), 2, "reject", False),
    ("zero_pos", np.zeros(32, np.float32), 0, "ggml", True),
    ("zero_neg", np.full(32, -0.0, np.float32), 0, "ggml", True),
    ("tiny_pos_1e-37", np.full(32, 1e-37, np.float32), 0, "zero", True),
    ("tiny_neg_1e-37", np.full(32, -1e-37, np.float32), 0, "zero", True),
    ("tiny_mixed_zero", np.array([1e-37]*8 + [-1e-37]*8 + [0.0]*16, np.float32), 0, "zero", True),
    ("threshold_max_inf", np.full(32, lo, np.float32), 0, "zero", True),
    ("threshold_min_fin", np.full(32, hi, np.float32), 0, "ggml", False),
    ("ordinary_pos_1", np.full(32, 1.0, np.float32), 0, "ggml", False),
    ("ordinary_neg_1", np.full(32, -1.0, np.float32), 0, "ggml", False),
    ("ordinary_mixed", rng.normal(0, 2, 32).astype(np.float32), 0, "ggml", False),
    ("ordinary_k1536", rng.normal(0, 1.5, 1536).astype(np.float32), 0, "ggml", False),
]

# Q4_1 weight block for downstream dot checks
def pack_w(d, m, qs):
    nib = bytes(((qs[i+16] & 0xF) << 4) | (qs[i] & 0xF) for i in range(16))
    return struct.pack("<ee", d, m) + nib

w = np.frombuffer(pack_w(1.25, -0.75, [i % 16 for i in range(32)]), np.uint8)

# Gforth portable+native output capture
def gforth_portable(cases):
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        lines = [f"include {ROOT/'src/model-forward.fs'}",
                 ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;"]
        for i, (name, arr, rc, mode, _) in enumerate(cases):
            p = td / f"i{i}.bin"; arr.tofile(p); nb = len(arr)//32
            lines += [f"{arr.nbytes} allocate throw constant x{i}",
                      f"{nb*36} allocate throw constant q{i}",
                      f"{nb*36} allocate throw constant n{i}",
                      f's" {p}" r/o open-file throw value fd{i} x{i} {arr.nbytes} fd{i} read-file throw drop fd{i} close-file throw',
                      f'x{i} q{i} {len(arr)} quantize-f32>q8_1-scalar-checked',
                      f'x{i} n{i} {len(arr)} quantize-f32>q8_1-forth-neon-checked',
                      f'." R{i}=" 0 .r ." ," 0 .r cr']
            if rc == 0:
                lines.append(f'q{i} {nb*36} s" {td/f"o{i}.bin"}" sv')
                lines.append(f'n{i} {nb*36} s" {td/f"on{i}.bin"}" sv')
        lines.append("bye")
        sp = td / "p.fs"; sp.write_text("\n".join(lines)+"\n")
        pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env)
        if pr.returncode != 0:
            print("GFORTH STDOUT:\n", pr.stdout)
            print("GFORTH STDERR:\n", pr.stderr)
            print("SCRIPT:\n", sp.read_text())
            raise SystemExit(2)
        rcs = {}
        for ln in pr.stdout.splitlines():
            if ln.startswith("R"):
                k, v = ln.split("=")[0][1:], ln.split("=")[1]
                rcs[int(k)] = tuple(int(x) for x in v.split(","))
        outs = {i: (td/f"o{i}.bin").read_bytes() for i, c in enumerate(cases) if c[2] == 0}
        nouts = {i: (td/f"on{i}.bin").read_bytes() for i, c in enumerate(cases) if c[2] == 0}
        return rcs, outs, nouts

rcs, pouts, nouts = gforth_portable(cases)
fail = []
for i, (name, arr, exp_rc, mode, expect_zero) in enumerate(cases):
    nb = len(arr)//32
    outn = np.full(nb*36, 0xA5, np.uint8)
    rcn = q_nat(arr.ctypes.data, outn.ctypes.data, len(arr))
    outg = np.empty(nb*36, np.uint8)
    q_gg(arr.ctypes.data, outg.ctypes.data, len(arr))
    ok = rcn == exp_rc and rcs[i] == (exp_rc, exp_rc)
    detail = {"case": name, "native_rc": rcn, "gforth_rc": list(rcs[i]),
              "status_match": ok}
    if exp_rc == 0:
        p = pouts[i]
        n = nouts[i]
        detail["portable_eq_native"] = p == n == outn.tobytes()
        detail["bytes_match_ggml"] = outn.tobytes() == outg.tobytes()
        detail["bytes_hex_first36"] = outn.tobytes()[:36].hex()
        detail["ggml_hex_first36"] = outg.tobytes()[:36].hex()
        if expect_zero:
            detail["canonical_zero"] = outn.tobytes() == bytes(nb*36)
        if nb == 1:
            d_forth = float(dot_nat(w.ctypes.data, outn.ctypes.data, 32))
            d_ggml = float(dot_gg(w.ctypes.data, outg.ctypes.data, 32))
            detail["dot_forth"] = d_forth; detail["dot_ggml"] = d_ggml
            detail["dot_equal"] = abs(d_forth - d_ggml) <= max(1e-5, abs(d_ggml)*1e-5)
            if expect_zero:
                detail["dot_zero"] = d_forth == 0.0 and d_ggml == 0.0
        if mode == "ggml" and not detail["bytes_match_ggml"]:
            ok = False; detail["FAIL"] = "expected GGML byte equality"
        if mode == "zero" and not detail["canonical_zero"]:
            ok = False; detail["FAIL"] = "expected canonical zero"
        if not detail["portable_eq_native"]:
            ok = False; detail["FAIL"] = "portable != native"
    detail["ok"] = ok
    if not ok:
        fail.append(name)
    print(json.dumps(detail, sort_keys=True))

print("FAILURES:", fail)
sys.exit(1 if fail else 0)
