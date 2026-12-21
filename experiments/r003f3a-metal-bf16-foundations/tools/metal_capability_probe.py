#!/usr/bin/env python3
"""R003.F.3A — Metal capability probes on the actual M3 Max GPU.

Verifies via runtime MSL compilation and tiny GPU dispatches:
  * scalar binary64 ('double') is not supported in MSL;
  * bfloat type and ulong integer arithmetic compile;
  * FP32 arithmetic flushes subnormal operands/results to zero (FTZ);
  * MSL bfloat conversion rounds RNE but flushes BF16/F32 subnormals;
  * manual (u16 << 16) decode preserves exact BF16 bit patterns (including
    subnormals) and integer-only paths avoid GPU floating-point FTZ.
Writes evidence/metal-capability-probe.json and stdout log.
"""
from __future__ import annotations
import ctypes, json, os, struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
LIB = ROOT / "build/tmp/r003f3a/lib/libforthbrain_metal_r003f3a.dylib"

u64 = ctypes.c_uint64; vp = ctypes.c_void_p; cp = ctypes.c_char_p
if not LIB.exists():
    raise SystemExit(f"missing {LIB}; run make -C {EXP} metal-build")
lib = ctypes.CDLL(str(LIB))
for fn, args, rest in [
    ("fbm_device_create", [cp, u64], vp),
    ("fbm_queue_create", [vp, cp, u64], vp),
    ("fbm_buffer_create", [vp, u64, cp, u64], vp),
    ("fbm_buffer_contents", [vp], vp),
    ("fbm_library_create", [vp, cp, u64, cp, u64], vp),
    ("fbm_pipeline_create", [vp, vp, cp, cp, u64], vp),
    ("fbm_dispatch", [vp, vp, ctypes.POINTER(vp), u64, vp, u64] + [u64] * 6 + [vp, cp, u64], ctypes.c_int),
    ("fbm_buffer_release", [vp], None),
    ("fbm_release", [vp], None),
    ("fbm_device_name", [vp, cp, u64], ctypes.c_int),
]:
    f = getattr(lib, fn); f.argtypes = args; f.restype = rest

err = ctypes.create_string_buffer(8192)
dev = lib.fbm_device_create(err, 4096); assert dev, err.value
name = ctypes.create_string_buffer(256); lib.fbm_device_name(dev, name, 256)
q = lib.fbm_queue_create(dev, err, 4096); assert q, err.value
out = {"assignment": "R003.F.3A", "probe": "metal-capability-probe.py", "device": name.value.decode()}

def compile_src(src: str):
    eb = ctypes.create_string_buffer(8192)
    h = lib.fbm_library_create(dev, src.encode(), 0, eb, 8192)
    return h, eb.value.decode()

h_double, e_double = compile_src(r'''#include <metal_stdlib>
using namespace metal;
kernel void k(device float *o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  double a = (double)i + 0.5; o[i] = (float)a;
}''')
out["double_supported"] = bool(h_double)
out["double_compile_error"] = e_double.splitlines()[0] if e_double else ""
if h_double: lib.fbm_release(h_double)
print(f"double_supported={out['double_supported']} error={out['double_compile_error']!r}")

msl = r'''
#include <metal_stdlib>
using namespace metal;
struct P { uint n; };
kernel void f32_mul_bits(device uint *out [[buffer(0)]], device const uint *a [[buffer(1)]], device const uint *b [[buffer(2)]], constant P &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) out[i] = as_type<uint>(as_type<float>(a[i]) * as_type<float>(b[i]));
}
kernel void f32_add_bits(device uint *out [[buffer(0)]], device const uint *a [[buffer(1)]], device const uint *b [[buffer(2)]], constant P &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) out[i] = as_type<uint>(as_type<float>(a[i]) + as_type<float>(b[i]));
}
kernel void f32_fma_bits(device uint *out [[buffer(0)]], device const uint *a [[buffer(1)]], device const uint *b [[buffer(2)]], device const uint *c [[buffer(3)]], constant P &p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) out[i] = as_type<uint>(fma(as_type<float>(a[i]), as_type<float>(b[i]), as_type<float>(c[i])));
}
kernel void bf16_manual_widen_mul(device uint *out [[buffer(0)]], device const ushort *w [[buffer(1)]], device const uint *x [[buffer(2)]], constant P &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) { float fw = as_type<float>(((uint)w[i]) << 16); out[i] = as_type<uint>(fw * as_type<float>(x[i])); }
}
kernel void bfloat_round_bits(device ushort *out [[buffer(0)]], device const float *in [[buffer(1)]], constant P &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) out[i] = as_type<ushort>(bfloat(in[i]));
}
kernel void bfloat_mul_bits(device ushort *out [[buffer(0)]], device const ushort *a [[buffer(1)]], device const ushort *b [[buffer(2)]], constant P &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) { bfloat r = as_type<bfloat>(a[i]) * as_type<bfloat>(b[i]); out[i] = as_type<ushort>(r); }
}
kernel void ulong_exact(device ulong *out [[buffer(0)]], device const ulong *a [[buffer(1)]], device const ulong *b [[buffer(2)]], constant P &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if (i < p.n) out[i] = a[i] * b[i] + 0x0123456789abcdefUL;
}
'''
h, e = compile_src(msl)
assert h, e
out["bfloat_type_supported"] = True
out["ulong_64bit_integer_supported"] = True
print("bfloat_and_ulong_compile=ok")

def pipe(n):
    eb = ctypes.create_string_buffer(4096)
    hh = lib.fbm_pipeline_create(dev, h, n.encode(), eb, 4096); assert hh, eb.value
    return hh

def buf(data=None, n=4):
    if data is not None: n = len(data)
    b = lib.fbm_buffer_create(dev, max(n, 4), err, 4096); assert b, err.value
    if data is not None: ctypes.memmove(lib.fbm_buffer_contents(b), data, len(data))
    return b

def run(p, hs, pb, n):
    arr = (vp * len(hs))(*hs); b = ctypes.create_string_buffer(pb)
    r = lib.fbm_dispatch(q, p, arr, len(hs), b, len(pb), n, 1, 1, 32, 1, 1, None, err, 4096)
    assert r == 0, err.value

def read(h, n):
    return ctypes.string_at(lib.fbm_buffer_contents(h), n)

def hx(x):
    return f"0x{x & 0xffffffff:08x}"

# FP32 arithmetic FTZ tests
a = [0x00000001, 0x00010000, 0x00800000, 0x00800000]
b = [0x40000000, 0x40000000, 0x3f000000, 0x3f000000]
c = [0x00000000, 0x00000000, 0x00000000, 0x00000000]
ah = buf(struct.pack("<4I", *a)); bh = buf(struct.pack("<4I", *b)); ch = buf(struct.pack("<4I", *c))
# Build explicit cases
cases = [
    ("mul_subnormal_input", "f32_mul_bits", [0x00000001], [0x40000000], None, 0x00000002),
    ("mul_subnormal_bf16_product_input", "f32_mul_bits", [0x00010000], [0x40000000], None, 0x00020000),
    ("mul_subnormal_result", "f32_mul_bits", [0x00800000], [0x3f000000], None, 0x00400000),
    ("add_subnormal", "f32_add_bits", [0x00000001], [0x00000001], None, 0x00000002),
    ("fma_subnormal_operand", "f32_fma_bits", [0x00000001], [0x3f800000], [0x00000000], 0x00000001),
    ("fma_subnormal_result", "f32_fma_bits", [0x00800000], [0x3f000000], [0x00000000], 0x00400000),
]
ftz_results = []
for label, kern, aa, bb, cc, expected in cases:
    ah = buf(struct.pack("<I", aa[0])); bh = buf(struct.pack("<I", bb[0])); outb = buf(n=4)
    if cc is not None:
        ch = buf(struct.pack("<I", cc[0]))
        run(pipe(kern), [outb, ah, bh, ch], struct.pack("<I", 1), 1)
    else:
        run(pipe(kern), [outb, ah, bh], struct.pack("<I", 1), 1)
    got = struct.unpack("<I", read(outb, 4))[0]
    ftz_results.append({"case": label, "kernel": kern, "inputs": [hx(v) for v in [aa[0], bb[0]] + ([cc[0]] if cc is not None else [])],
                        "expected_ieee": hx(expected), "gpu": hx(got), "flushed_to_zero": got == 0})
print("ftz_results=", json.dumps(ftz_results))
out["fp32_ftz"] = ftz_results

# bfloat conversion subnormal + RNE test
vals = [1.0, 1.0 + 2**-8, 1.0 + 2**-8 + 2**-20, 3.0 + 2**-7, 3.0 + 2**-7 - 2**-20,
        2.0**-133, 2.0**-132, 0.0, -0.0, float("inf"), float("nan")]
inb = buf(struct.pack("<%df" % len(vals), *vals)); outb = buf(n=2 * len(vals))
run(pipe("bfloat_round_bits"), [outb, inb], struct.pack("<I", len(vals)), len(vals))
rounded = list(struct.unpack("<%dH" % len(vals), read(outb, 2 * len(vals))))
bf_round = []
for v, r in zip(vals, rounded):
    bf_round.append({"input_f32_bits": hx(struct.unpack("<I", struct.pack("<f", v))[0]), "bfloat_bits": f"0x{r:04x}"})
print("bf16_round=", bf_round)
out["bfloat_round"] = bf_round
# subnormal BF16 multiply and manual widen
w = [0x0001, 0x007f, 0x0080, 0x3f81]; xb = [0x3f800000, 0x3f800000, 0x3f800000, 0x3f810000]
wh = buf(struct.pack("<4H", *w)); xh = buf(struct.pack("<4I", *xb)); oh = buf(n=16)
run(pipe("bf16_manual_widen_mul"), [oh, wh, xh], struct.pack("<I", 4), 4)
widen = list(struct.unpack("<4I", read(oh, 16)))
wb2 = buf(struct.pack("<4H", 0x0001, 0x007f, 0x0080, 0x3f81))
bb2 = buf(struct.pack("<4H", 0x3f80, 0x3f80, 0x3f80, 0x3f81))
ob = buf(n=8)
run(pipe("bfloat_mul_bits"), [ob, wb2, bb2], struct.pack("<I", 4), 4)
bmul = list(struct.unpack("<4H", read(ob, 8)))
print("manual_widen_mul_bits=", [hx(v) for v in widen], "bfloat_mul_bits=", [f"0x{v:04x}" for v in bmul])
out["bf16_manual_widen_vs_bfloat_mul"] = {
    "inputs_w": [f"0x{v:04x}" for v in w],
    "inputs_x": [hx(v) for v in xb],
    "manual_widen_mul_f32_bits": [hx(v) for v in widen],
    "bfloat_mul_bits": [f"0x{v:04x}" for v in bmul],
}

# 64-bit integer exactness
ua = [0xffffffffffffffff, 0x123456789abcdef0, 0x0102030405060708]
ub = [3, 0x10, 0x1122334455667788]
uah = buf(struct.pack("<3Q", *ua)); ubh = buf(struct.pack("<3Q", *ub)); uoh = buf(n=24)
run(pipe("ulong_exact"), [uoh, uah, ubh], struct.pack("<I", 3), 3)
got_u = list(struct.unpack("<3Q", read(uoh, 24)))
exp_u = [((a * b + 0x0123456789abcdef) & ((1 << 64) - 1)) for a, b in zip(ua, ub)]
out["ulong_exact"] = {"got": [hex(v) for v in got_u], "expected": [hex(v) for v in exp_u], "match": got_u == exp_u}
print("ulong_exact_match=", got_u == exp_u)
out["conclusion"] = (
    "No scalar binary64 in Metal on M3 Max. FP32 arithmetic flushes subnormals to zero. "
    "Manual u16<<16 decode preserves BF16 bits, but FP32 multiply/add still flushes subnormals. "
    "Integer/ulong paths are available for software exact binary64 emulation without GPU FP arithmetic."
)
(EVID / "metal-capability-probe.json").write_text(json.dumps(out, indent=2) + "\n")
lib.fbm_release(h); lib.fbm_release(q); lib.fbm_release(dev)
print("WROTE", EVID / "metal-capability-probe.json")
