#!/usr/bin/env python3
"""R003.G.2A Milestone 2 — strict numerical qualification of the
production-quality output-parallel attention V accumulation kernel.

Compares:
  - optimized GPU kernel r4d_attn_vsum_f32_exact_perdim (new production source)
  - strict Metal incumbent r4d_attn_vsum_f32_exact
  - actual native CPU attention vsum attn_vsum_1h_forth_neon
  - independent C host reference (tools/vsum_cpu_ref.c)

Coverage: real 27B/0.8B shapes; context lengths 1,2,31,32,33,55,166,547,
1352 and longer; batched causal prefill (full/partial chunks); sequential
decode; head-dimension tails/partial workgroups; GQA mappings; nontrivial
strides/offsets; poisoned unwritten cache/padding; output/prefix canaries;
zero/sparse/concentrated probabilities; cancellation; large/small finite;
signed zeros; subnormals; Inf/NaN payloads; repeatability; isolation; and
deliberate negative controls.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g2a"
sys.path.insert(0, str(EXP / "tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402
import host_conditions  # noqa: E402

PROD_SHADER = EXP / "metal/kernels.metal"
NEG_SHADER = EXP / "metal/r003g2a-negative-controls.metal"
C_REF_SRC = EXP / "tools/vsum_cpu_ref.c"
C_REF_LIB = TMP / "libvsum_cpu_ref.dylib"
NATIVE_LIB = ROOT / "build/libforth_attn_cached.dylib"
GUARD_BYTES = 256
GUARD_BYTE = 0x5A
OUT_POISON_BYTE = 0xA5
POISON_WORD = 0x7FC0BEEF  # quiet NaN used beyond populated/valid regions

SPECIAL_F32 = [
    0x00000000, 0x80000000,             # +0, -0
    0x00000001, 0x80000001,             # smallest +/- subnormal
    0x007FFFFF, 0x807FFFFF,             # largest +/- subnormal
    0x00800000, 0x80800000,             # smallest +/- normal
    0x3F800000, 0xBF800000,             # +/- 1
    0x3F800001, 0xBF800001,
    0x40000000, 0xC0000000,
    0x7F7FFFFF, 0xFF7FFFFF,             # max finite
    0x7F800000, 0xFF800000,             # +inf, -inf
    0x7FC00000, 0xFFC00000,             # qNaN +/- canonical
    0x7FC00001, 0xFFC12345,             # qNaN payloads
    0x7FA00001, 0xFFA00002,             # signaling NaN payloads
    0x7F800001,                         # signaling NaN min payload
]
SPECIAL_FINITE = [
    0x00000000, 0x80000000, 0x00000001, 0x80000001,
    0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
    0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
    0x78000000, 0xF8000000, 0x0F000000, 0x8F000000,
]


def f2b(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_to_np(words: list[int]) -> np.ndarray:
    return np.asarray(words, dtype=np.uint32)


def words_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype=np.uint32).tobytes()


def read_words(buf, off: int, n: int) -> np.ndarray:
    return np.frombuffer(buf.read(n * 4, off), dtype=np.uint32).copy()


def changed_bytes(a: bytes, b: bytes) -> int:
    if a == b:
        return 0
    if len(a) != len(b):
        return max(len(a), len(b))
    aa = np.frombuffer(a, dtype=np.uint8)
    bb = np.frombuffer(b, dtype=np.uint8)
    return int(np.count_nonzero(aa != bb))


def bit_stats(ref: np.ndarray, alt: np.ndarray) -> dict:
    ref = np.ascontiguousarray(ref, dtype=np.uint32)
    alt = np.ascontiguousarray(alt, dtype=np.uint32)
    diffs = np.flatnonzero(ref != alt)
    return {
        "elements": int(ref.size),
        "diffs": int(diffs.size),
        "first_indices": [int(x) for x in diffs[:8]],
        "ref_nonfinite": int(np.count_nonzero((ref & 0x7F800000) == 0x7F800000)),
        "alt_nonfinite": int(np.count_nonzero((alt & 0x7F800000) == 0x7F800000)),
    }


def build_c_ref():
    TMP.mkdir(parents=True, exist_ok=True)
    args = ["clang", "-O1", "-ffp-contract=off", "-fno-fast-math",
            "-dynamiclib", "-o", str(C_REF_LIB), str(C_REF_SRC)]
    subprocess.run(args, check=True, cwd=ROOT)
    lib = ctypes.CDLL(str(C_REF_LIB))
    fn = lib.vsum_cpu_ref
    fn.restype = None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                   ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                   ctypes.c_uint32, ctypes.c_uint32]
    return fn


def c_ref_vsum(fn, probs: np.ndarray, v: np.ndarray, B: int, nh: int, nkv: int,
               hd: int) -> np.ndarray:
    qdim, kvdim = nh * hd, nkv * hd
    stride = probs.shape[1]
    probs = np.ascontiguousarray(probs, dtype=np.uint32)
    v = np.ascontiguousarray(v, dtype=np.uint32)
    out = np.zeros(B * qdim, dtype=np.uint32)
    slot0 = 0  # overwritten by caller via closure/fixture param; see ref_vsum_bundle
    raise RuntimeError("unused")


def native_vsum(probs: np.ndarray, v: np.ndarray, B: int, nh: int, nkv: int,
                hd: int, slot0: int) -> np.ndarray:
    if not NATIVE_LIB.exists():
        raise RuntimeError(f"missing native CPU library {NATIVE_LIB}")
    lib = ctypes.CDLL(str(NATIVE_LIB))
    fn = lib.attn_vsum_1h_forth_neon
    fn.restype = None
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
    probs = np.ascontiguousarray(probs, dtype=np.uint32)
    v = np.ascontiguousarray(v, dtype=np.uint32)
    stride = probs.shape[1]
    kvdim = nkv * hd
    qdim = nh * hd
    out = np.zeros(B * qdim, dtype=np.uint32)
    bp = probs.ctypes.data
    bk = v.ctypes.data
    tmp = np.zeros(hd, dtype=np.uint32)
    grp = nh // nkv
    for b in range(B):
        nvalid = slot0 + b + 1
        for h in range(nh):
            hkv = h // grp
            rowidx = b * nh + h
            fn(bp + rowidx * stride * 4, bk + hkv * hd * 4,
               tmp.ctypes.data, nvalid, kvdim * 4, hd)
            base = b * qdim + h * hd
            out[base:base + hd] = tmp
    return out


def make_data(B: int, nh: int, nkv: int, hd: int, slot0: int, stride: int,
              cap: int, seed: int, kind: str):
    qdim, kvdim = nh * hd, nkv * hd
    rows = B * nh
    rng = np.random.default_rng(seed)
    maxvalid = slot0 + B
    probs = np.full((rows, stride), POISON_WORD, dtype=np.uint32)
    v = np.full((cap, kvdim), POISON_WORD, dtype=np.uint32)
    # Normal-range V for all populated positions.
    vf = (rng.standard_normal((maxvalid, kvdim)) * 0.7).astype(np.float32)
    # Add deterministic outliers.
    mask = rng.random((maxvalid, kvdim)) < 0.02
    vf[mask] *= np.float32(3.5)
    v[:maxvalid] = vf.view(np.uint32)
    if kind in ("mixed", "special"):
        # inject finite specials at position 0 dims
        for i, bits in enumerate(SPECIAL_FINITE):
            for dpos in range(i, kvdim, len(SPECIAL_FINITE)):
                v[0, dpos] = bits
        if maxvalid > 1:
            for i, bits in enumerate(SPECIAL_FINITE):
                dpos = (i * 7 + 3) % kvdim
                v[maxvalid - 1, dpos] = bits
    modes = 12
    for row in range(rows):
        b = row // nh
        nvalid = slot0 + b + 1
        mode = row % modes
        dst = probs[row, :nvalid]
        if kind == "dense":
            mode = 0
        if kind == "special" and (mode in (0, 4, 6, 8) or nvalid <= 2):
            # special probability patterns, including payload-exact NaNs
            specials = SPECIAL_F32
            for i in range(nvalid):
                dst[i] = specials[(row * 7 + i * 3) % len(specials)]
            continue
        if mode == 0:
            x = np.abs(rng.standard_normal(nvalid)).astype(np.float32)
            s = float(np.sum(x, dtype=np.float64))
            if s > 0:
                x = (x / np.float32(s)).astype(np.float32)
            dst[:] = x.view(np.uint32)
        elif mode == 1:
            dst[:] = 0
        elif mode == 2:
            dst[:] = np.where(np.arange(nvalid) % 2 == 0, np.uint32(0), np.uint32(0x80000000))
        elif mode == 3:
            dst[:] = 0
            dst[nvalid - 1] = f2b(1.0)
        elif mode == 4:
            dst[:] = 0
            dst[0] = f2b(1.0)
        elif mode == 5:
            pat = [0x00000001, 0x007FFFFF, 0x00800000, 0x00400000,
                   0x3F000000, 0x00000000, 0x80000001]
            for i in range(nvalid):
                dst[i] = pat[i % len(pat)]
        elif mode == 6:
            # alternating large/small positive weights: stresses order
            pat = [1.0, 1e-8, 0.5, 1e-7, 0.25, 1e-6]
            for i in range(nvalid):
                dst[i] = f2b(pat[i % len(pat)])
        elif mode == 7:
            dst[:] = f2b(1.0)
        elif mode == 8:
            x = (rng.random(nvalid) * 1e-7).astype(np.float32)
            dst[:] = x.view(np.uint32)
        elif mode == 9:
            dst[:] = 0
            dst[nvalid // 2] = f2b(1.0)
        elif mode == 10:
            dst[:] = 0
            dst[0] = f2b(1.0)
            if nvalid > 1:
                dst[nvalid - 1] = f2b(1.0)
        else:
            dst[:] = f2b(1.0)
    if kind == "special":
        # Also put specials into V at causal-boundary positions and dims.
        for j in range(min(maxvalid, 9)):
            for i, bits in enumerate(SPECIAL_F32):
                dpos = (i * 5 + j * 11) % kvdim
                v[j, dpos] = bits
        if maxvalid >= 33:
            for i, bits in enumerate(SPECIAL_F32):
                v[32, (i * 13) % kvdim] = bits
    return probs, v


class Harness:
    def __init__(self):
        self.ctx = MetalContext()
        self.lib = self.ctx.library(PROD_SHADER.read_text() + "\n\n" + NEG_SHADER.read_text())
        self.pipes: dict[str, int] = {}
        self.c_ref = build_c_ref()
        self.c_ref_fn = self.c_ref

    def pipe(self, name: str) -> int:
        if name not in self.pipes:
            self.pipes[name] = self.ctx.pipeline(self.lib, name)
        return self.pipes[name]

    def make_guarded_words(self, words: np.ndarray, prefix_extra: int = 0):
        data = words_bytes(words.reshape(-1))
        prefix = bytes([GUARD_BYTE]) * (GUARD_BYTES + prefix_extra)
        suffix = bytes([GUARD_BYTE]) * GUARD_BYTES
        buf = self.ctx.buffer(len(prefix) + len(data) + len(suffix),
                              prefix + data + suffix)
        return buf, GUARD_BYTES + prefix_extra, len(data), prefix, suffix

    def make_guarded_output(self, nwords: int, prefix_extra: int = 0):
        data_bytes = nwords * 4
        prefix = bytes([GUARD_BYTE]) * (GUARD_BYTES + prefix_extra)
        suffix = bytes([GUARD_BYTE]) * GUARD_BYTES
        buf = self.ctx.buffer(len(prefix) + data_bytes + len(suffix),
                              prefix + bytes([OUT_POISON_BYTE]) * data_bytes + suffix)
        return buf, GUARD_BYTES + prefix_extra, data_bytes

    def guard_check(self, buf, off: int, data_bytes: int, prefix_len: int,
                    prefix0: bytes, suffix0: bytes) -> int:
        pre = buf.read(prefix_len, 0)
        suf = buf.read(len(suffix0), off + data_bytes)
        return changed_bytes(pre, prefix0) + changed_bytes(suf, suffix0)

    def params(self, B, nh, nkv, hd, qdim, kvdim, stride, slot0, groups):
        return pack_u32s(B, nh, nkv, hd, qdim, kvdim, stride, slot0, groups, 0, 0, 0)

    def dispatch(self, kernel: str, probs_buf, poff, v_buf, voff, out_buf, ooff,
                 params: bytes, B, nh, nkv, hd, groups: int, geometry: str):
        if geometry == "optimized":
            grid, threads = (hd, B * nh, 1), (32, 1, 1)
        elif geometry == "incumbent":
            grid, threads = (groups, B * nh, 1), (32, 1, 1)
        else:
            raise KeyError(geometry)
        self.ctx.dispatch(self.pipe(kernel),
                          [(probs_buf.handle, poff), (v_buf.handle, voff),
                           (out_buf.handle, ooff)],
                          params, grid, threads)


def ref_bundle(h: Harness, probs: np.ndarray, v: np.ndarray, B: int, nh: int,
               nkv: int, hd: int, slot0: int):
    qdim, kvdim = nh * hd, nkv * hd
    n = B * qdim
    out_c = np.zeros(n, dtype=np.uint32)
    probs_c = np.ascontiguousarray(probs, dtype=np.uint32)
    v_c = np.ascontiguousarray(v, dtype=np.uint32)
    h.c_ref_fn(out_c.ctypes.data, probs_c.ctypes.data, v_c.ctypes.data,
               B, nh, nkv, hd, qdim, kvdim, probs.shape[1], slot0)
    out_n = native_vsum(probs, v, B, nh, nkv, hd, slot0)
    return out_c, out_n


def run_case(h: Harness, name: str, category: str, B: int, nh: int, nkv: int,
             hd: int, slot0: int, stride: int, cap: int, seed: int,
             kind: str = "mixed", v_prefix_extra: int = 0,
             check_repeat: bool = True, do_refs: bool = True) -> dict:
    qdim, kvdim = nh * hd, nkv * hd
    groups = (hd + 63) // 64
    probs, v = make_data(B, nh, nkv, hd, slot0, stride, cap, seed, kind)
    pbuf, poff, pbytes, ppre, psuf = h.make_guarded_words(probs)
    vbuf, voff, vbytes, vpre, vsuf = h.make_guarded_words(v, v_prefix_extra)
    inc_buf, inc_off, obytes = h.make_guarded_output(B * qdim)
    opt_buf, opt_off, _ = h.make_guarded_output(B * qdim)
    # Snapshot full input regions for immutability checks.
    p_before = pbuf.read(len(ppre) + pbytes + len(psuf), 0)
    v_before = vbuf.read(len(vpre) + vbytes + len(vsuf), 0)
    params = h.params(B, nh, nkv, hd, qdim, kvdim, stride, slot0, groups)
    h.dispatch("r4d_attn_vsum_f32_exact", pbuf, poff, vbuf, voff,
               inc_buf, inc_off, params, B, nh, nkv, hd, groups, "incumbent")
    h.dispatch("r4d_attn_vsum_f32_exact_perdim", pbuf, poff, vbuf, voff,
               opt_buf, opt_off, params, B, nh, nkv, hd, groups, "optimized")
    inc = read_words(inc_buf, inc_off, B * qdim)
    opt = read_words(opt_buf, opt_off, B * qdim)
    record: dict[str, Any] = {
        "name": name, "category": category, "kind": kind,
        "shape": {"B": B, "nh": nh, "nkv": nkv, "hd": hd, "qdim": qdim,
                  "kvdim": kvdim, "slot0": slot0, "L_max": slot0 + B,
                  "prob_stride": stride, "kv_cap": cap, "groups": groups},
        "geometry": {"incumbent_grid": [groups, B * nh, 1],
                     "optimized_grid": [hd, B * nh, 1],
                     "threads": [32, 1, 1],
                     "incumbent_threads_total": groups * B * nh,
                     "optimized_threads_total": hd * B * nh},
        "diffs_opt_vs_incumbent": bit_stats(inc, opt),
        "guards": {},
    }
    if do_refs:
        out_c, out_n = ref_bundle(h, probs, v, B, nh, nkv, hd, slot0)
        record["diffs_opt_vs_native_cpu"] = bit_stats(out_n, opt)
        record["diffs_opt_vs_c_ref"] = bit_stats(out_c, opt)
        record["diffs_inc_vs_native_cpu"] = bit_stats(out_n, inc)
        record["diffs_inc_vs_c_ref"] = bit_stats(out_c, inc)
        record["reference_nonfinite_counts"] = {
            "c_ref": int(np.count_nonzero((out_c & 0x7F800000) == 0x7F800000)),
            "native_cpu": int(np.count_nonzero((out_n & 0x7F800000) == 0x7F800000)),
        }
    guards = record["guards"]
    guards["incumbent_output_guard_bytes_changed"] = h.guard_check(
        inc_buf, inc_off, obytes, GUARD_BYTES, bytes([GUARD_BYTE]) * GUARD_BYTES,
        bytes([GUARD_BYTE]) * GUARD_BYTES)
    guards["optimized_output_guard_bytes_changed"] = h.guard_check(
        opt_buf, opt_off, obytes, GUARD_BYTES, bytes([GUARD_BYTE]) * GUARD_BYTES,
        bytes([GUARD_BYTE]) * GUARD_BYTES)
    p_after = pbuf.read(len(ppre) + pbytes + len(psuf), 0)
    v_after = vbuf.read(len(vpre) + vbytes + len(vsuf), 0)
    guards["probs_input_bytes_changed"] = changed_bytes(p_before, p_after)
    guards["v_input_bytes_changed"] = changed_bytes(v_before, v_after)
    record["guards"]["total_guard_violations"] = sum(guards.values())
    if check_repeat:
        # Overwrite optimized output with poison and repeat; repeat incumbent too.
        opt_buf.fill(OUT_POISON_BYTE, opt_off, obytes)
        h.dispatch("r4d_attn_vsum_f32_exact_perdim", pbuf, poff, vbuf, voff,
                   opt_buf, opt_off, params, B, nh, nkv, hd, groups, "optimized")
        opt2 = read_words(opt_buf, opt_off, B * qdim)
        inc_buf.fill(OUT_POISON_BYTE, inc_off, obytes)
        h.dispatch("r4d_attn_vsum_f32_exact", pbuf, poff, vbuf, voff,
                   inc_buf, inc_off, params, B, nh, nkv, hd, groups, "incumbent")
        inc2 = read_words(inc_buf, inc_off, B * qdim)
        record["repeatability"] = {
            "optimized_identical": bit_stats(opt, opt2)["diffs"] == 0,
            "incumbent_identical": bit_stats(inc, inc2)["diffs"] == 0,
        }
    # Release buffers for this case to keep GPU memory bounded.
    for b in (pbuf, vbuf, inc_buf, opt_buf):
        h.ctx.lib.fbm_buffer_release(ctypes.c_void_p(b.handle))
        if b in h.ctx._buffers:
            h.ctx._buffers.remove(b)
    return record


def run_negative_controls(h: Harness) -> dict:
    cases = []
    # Wrong indexing / wrong GQA / changed order / corrupt output / guard write
    specs = [
        ("neg_wrong_index", "neg_vsum_wrong_index", dict(
            B=1, nh=24, nkv=4, hd=256, slot0=32, stride=64, cap=64, seed=701,
            kind="dense"), "diffs_opt_vs_incumbent"),
        ("neg_changed_order", "neg_vsum_changed_order", dict(
            B=1, nh=4, nkv=2, hd=256, slot0=54, stride=64, cap=64, seed=702,
            kind="dense"), "vs_incumbent"),
        ("neg_wrong_gqa", "neg_vsum_wrong_gqa", dict(
            B=1, nh=4, nkv=2, hd=64, slot0=31, stride=64, cap=64, seed=703,
            kind="dense"), "vs_incumbent"),
        ("neg_wrong_causal", "neg_vsum_wrong_causal", dict(
            B=4, nh=4, nkv=2, hd=64, slot0=31, stride=64, cap=64, seed=704,
            kind="dense"), "vs_incumbent"),
        ("neg_corrupt_output", "neg_vsum_corrupt_output", dict(
            B=1, nh=4, nkv=2, hd=64, slot0=31, stride=64, cap=64, seed=705,
            kind="dense"), "vs_incumbent"),
        ("neg_guard_write", "neg_vsum_guard_write", dict(
            B=1, nh=4, nkv=2, hd=64, slot0=31, stride=64, cap=64, seed=706,
            kind="dense"), "guard"),
    ]
    for cname, kernel, sp, detection in specs:
        qdim = sp["nh"] * sp["hd"]
        kvdim = sp["nkv"] * sp["hd"]
        groups = (sp["hd"] + 63) // 64
        probs, v = make_data(sp["B"], sp["nh"], sp["nkv"], sp["hd"],
                             sp["slot0"], sp["stride"], sp["cap"], sp["seed"],
                             sp["kind"])
        pbuf, poff, pbytes, ppre, psuf = h.make_guarded_words(probs)
        vbuf, voff, vbytes, vpre, vsuf = h.make_guarded_words(v)
        ref_buf, ref_off, obytes = h.make_guarded_output(sp["B"] * qdim)
        neg_buf, neg_off, _ = h.make_guarded_output(sp["B"] * qdim)
        params = h.params(sp["B"], sp["nh"], sp["nkv"], sp["hd"], qdim, kvdim,
                          sp["stride"], sp["slot0"], groups)
        h.dispatch("r4d_attn_vsum_f32_exact", pbuf, poff, vbuf, voff,
                   ref_buf, ref_off, params, sp["B"], sp["nh"], sp["nkv"],
                   sp["hd"], groups, "incumbent")
        h.dispatch(kernel, pbuf, poff, vbuf, voff, neg_buf, neg_off, params,
                   sp["B"], sp["nh"], sp["nkv"], sp["hd"], groups, "optimized")
        refw = read_words(ref_buf, ref_off, sp["B"] * qdim)
        negw = read_words(neg_buf, neg_off, sp["B"] * qdim)
        guard = h.guard_check(neg_buf, neg_off, obytes, GUARD_BYTES,
                              bytes([GUARD_BYTE]) * GUARD_BYTES,
                              bytes([GUARD_BYTE]) * GUARD_BYTES)
        st = bit_stats(refw, negw)
        detected = st["diffs"] > 0 if detection != "guard" else guard > 0
        cases.append({
            "name": cname, "kernel": kernel, "shape": sp,
            "diffs_vs_incumbent": st,
            "output_guard_bytes_changed": guard,
            "expected_detection": detection,
            "detected": bool(detected),
        })
        for b in (pbuf, vbuf, ref_buf, neg_buf):
            h.ctx.lib.fbm_buffer_release(ctypes.c_void_p(b.handle))
            if b in h.ctx._buffers:
                h.ctx._buffers.remove(b)
    return {"cases": cases, "all_detected": all(c["detected"] for c in cases)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "vsum-qualification.json"))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    ctx_h = Harness()
    cases: list[dict] = []

    # Quick mode still covers every category in a bounded subset.
    L_list_27b = [1, 2, 31, 32, 33, 55, 166, 547, 1352, 2048, 3071]
    L_list_08b = [1, 2, 31, 32, 33, 55, 166, 547, 1352, 2048, 3071]
    if args.quick:
        L_list_27b = [1, 33, 547]
        L_list_08b = [1, 32, 166]

    # A. Real shapes / context lengths (B=1, production prob stride=4096).
    for model, nh, nkv, ls in [
        ("27b", 24, 4, L_list_27b),
        ("08b", 8, 2, L_list_08b),
    ]:
        for L in ls:
            cases.append(run_case(
                ctx_h, f"{model}_decode_L{L}", "real_shape_contexts",
                B=1, nh=nh, nkv=nkv, hd=256, slot0=L - 1,
                stride=4096, cap=4096, seed=1000 + L + nh, kind="mixed",
                check_repeat=True, do_refs=True))
            print(f"CASE {cases[-1]['name']} diffs="
                  f"{cases[-1]['diffs_opt_vs_incumbent']['diffs']} "
                  f"native={cases[-1]['diffs_opt_vs_native_cpu']['diffs']} "
                  f"c={cases[-1]['diffs_opt_vs_c_ref']['diffs']} "
                  f"guards={cases[-1]['guards']['total_guard_violations']}",
                  flush=True)
    # explicit special-domain fixtures at real shapes
    for model, nh, nkv in [("27b", 24, 4), ("08b", 8, 2)]:
        cases.append(run_case(
            ctx_h, f"{model}_special_L55", "exceptional_values",
            B=2, nh=nh, nkv=nkv, hd=256, slot0=53, stride=4096, cap=4096,
            seed=2000 + nh, kind="special", check_repeat=True, do_refs=True))
        print(f"CASE {cases[-1]['name']} inc={cases[-1]['diffs_opt_vs_incumbent']['diffs']} "
              f"native={cases[-1]['diffs_opt_vs_native_cpu']['diffs']} "
              f"c={cases[-1]['diffs_opt_vs_c_ref']['diffs']}", flush=True)

    # B. Batched causal prefill / partial final batches / causal boundaries.
    batch_specs = [
        ("27b", 24, 4, 32, 0, 128),
        ("27b", 24, 4, 32, 32, 128),
        ("27b", 24, 4, 32, 30, 128),
        ("27b", 24, 4, 32, 31, 128),
        ("27b", 24, 4, 9, 47, 128),
        ("27b", 24, 4, 7, 55, 128),
        ("27b", 24, 4, 17, 166, 256),
        ("27b", 24, 4, 31, 132, 256),
        ("08b", 8, 2, 32, 0, 128),
        ("08b", 8, 2, 32, 32, 128),
        ("08b", 8, 2, 7, 55, 128),
        ("08b", 8, 2, 32, 132, 256),
    ]
    if args.quick:
        batch_specs = [batch_specs[0], batch_specs[3], batch_specs[5],
                       batch_specs[8], batch_specs[10]]
    for i, (model, nh, nkv, B, slot0, cap) in enumerate(batch_specs):
        cases.append(run_case(
            ctx_h, f"{model}_batch_B{B}_slot{slot0}", "batched_causal",
            B=B, nh=nh, nkv=nkv, hd=256, slot0=slot0, stride=cap, cap=cap,
            seed=3000 + i, kind="mixed", check_repeat=(i % 2 == 0), do_refs=True))
        c = cases[-1]
        print(f"CASE {c['name']} diffs={c['diffs_opt_vs_incumbent']['diffs']} "
              f"native={c['diffs_opt_vs_native_cpu']['diffs']} "
              f"c={c['diffs_opt_vs_c_ref']['diffs']}", flush=True)

    # C. Sequential decode recurrence: B=1 at each density position 0..39 plus
    # selected boundary positions, with growing populated KV prefix.
    seq_steps = list(range(1, 41)) + [54, 55, 56, 165, 166, 167]
    if args.quick:
        seq_steps = [1, 2, 3, 31, 32, 33, 55]
    seq_inc_diffs = 0
    seq_all_diffs = 0
    seq_guards = 0
    seq_detail = []
    for L in seq_steps:
        rec = run_case(
            ctx_h, f"seq_L{L}", "sequential_decode",
            B=1, nh=8, nkv=2, hd=256, slot0=L - 1, stride=192, cap=192,
            seed=4000 + L, kind="mixed", check_repeat=False, do_refs=True)
        d_inc = rec["diffs_opt_vs_incumbent"]["diffs"]
        d_nat = rec["diffs_opt_vs_native_cpu"]["diffs"]
        d_c = rec["diffs_opt_vs_c_ref"]["diffs"]
        seq_inc_diffs += d_inc
        seq_all_diffs += d_inc + d_nat + d_c + \
            rec["diffs_inc_vs_native_cpu"]["diffs"] + rec["diffs_inc_vs_c_ref"]["diffs"]
        g = rec["guards"]["total_guard_violations"]
        seq_guards += g
        seq_detail.append({"L": L, "diffs": d_inc + d_nat + d_c, "guards": g})
    cases.append({"name": "sequential_decode_steps", "category": "sequential_decode",
                  "steps": seq_detail, "total_diffs": seq_all_diffs,
                  "diffs_opt_vs_incumbent": {"diffs": seq_inc_diffs},
                  "guards": {"total_guard_violations": seq_guards}})
    print(f"CASE sequential_decode_steps total_diffs={seq_all_diffs} guards={seq_guards}",
          flush=True)

    # D. Head dimension tails / partial workgroups and GQA mappings.
    tail_dims = [1, 2, 3, 7, 15, 31, 32, 33, 47, 63, 64, 65, 95, 127, 128,
                 129, 255, 256, 257, 384, 511]
    if args.quick:
        tail_dims = [1, 3, 31, 32, 33, 63, 64, 65, 127, 256, 257]
    for i, hd in enumerate(tail_dims):
        cases.append(run_case(
            ctx_h, f"tail_hd{hd}", "head_dims_tails",
            B=2, nh=4, nkv=2, hd=hd, slot0=30, stride=64, cap=64,
            seed=5000 + i, kind="mixed", check_repeat=(i < 12), do_refs=True))
        c = cases[-1]
        if c["diffs_opt_vs_incumbent"]["diffs"] or \
           c["diffs_opt_vs_native_cpu"]["diffs"] or \
           c["diffs_opt_vs_c_ref"]["diffs"]:
            print(f"CASE {c['name']} DIFF inc={c['diffs_opt_vs_incumbent']['diffs']} "
                  f"native={c['diffs_opt_vs_native_cpu']['diffs']} "
                  f"c={c['diffs_opt_vs_c_ref']['diffs']}", flush=True)
    print(f"CASE tail_dims_count={len(tail_dims)} all_zero="
          f"{all(c['diffs_opt_vs_incumbent']['diffs'] == 0 and c['diffs_opt_vs_native_cpu']['diffs'] == 0 and c['diffs_opt_vs_c_ref']['diffs'] == 0 for c in cases if c['category'] == 'head_dims_tails')}",
          flush=True)

    gqa_specs = [(1, 1), (3, 1), (4, 2), (6, 2), (8, 2), (12, 4), (16, 4),
                 (24, 4), (24, 8), (5, 1)]
    for i, (nh, nkv) in enumerate(gqa_specs):
        cases.append(run_case(
            ctx_h, f"gqa_nh{nh}_nkv{nkv}", "gqa_mappings",
            B=3, nh=nh, nkv=nkv, hd=65 if i % 2 else 256, slot0=32,
            stride=64, cap=64, seed=6000 + i, kind="mixed",
            check_repeat=False, do_refs=True))
        c = cases[-1]
        if c["diffs_opt_vs_incumbent"]["diffs"] or c["diffs_opt_vs_native_cpu"]["diffs"]:
            print(f"CASE {c['name']} DIFF inc={c['diffs_opt_vs_incumbent']['diffs']} "
                  f"native={c['diffs_opt_vs_native_cpu']['diffs']}", flush=True)
    print(f"CASE gqa_mappings all_zero="
          f"{all(c['diffs_opt_vs_incumbent']['diffs'] == 0 and c['diffs_opt_vs_native_cpu']['diffs'] == 0 for c in cases if c['category'] == 'gqa_mappings')}",
          flush=True)

    # E. Nontrivial probability stride, layer-offset V slice, two-context isolation.
    cases.append(run_case(
        ctx_h, "stride_173_cap_128", "strides_offsets",
        B=2, nh=4, nkv=2, hd=128, slot0=30, stride=173, cap=128, seed=7001,
        kind="mixed", check_repeat=True, do_refs=True))
    cases.append(run_case(
        ctx_h, "v_layer_offset_64KiB_prefix", "strides_offsets",
        B=1, nh=24, nkv=4, hd=256, slot0=165, stride=512, cap=512, seed=7002,
        kind="mixed", v_prefix_extra=65536, check_repeat=True, do_refs=True))
    # Two-context isolation: run two independent datasets interleaved.
    iso_cases = []
    for tag, seed in (("A", 7101), ("B", 7102)):
        rec = run_case(
            ctx_h, f"isolation_{tag}", "context_isolation",
            B=2, nh=4, nkv=2, hd=64, slot0=17, stride=64, cap=64, seed=seed,
            kind="mixed", check_repeat=False, do_refs=True)
        iso_cases.append(rec)
    cases.extend(iso_cases)
    print(f"CASE strides_offsets+isolation all_zero="
          f"{all(c['diffs_opt_vs_incumbent']['diffs'] == 0 and c['diffs_opt_vs_native_cpu']['diffs'] == 0 and c.get('guards',{}).get('total_guard_violations',0) == 0 for c in cases if c['category'] in ('strides_offsets','context_isolation'))}",
          flush=True)

    neg = run_negative_controls(ctx_h)
    print(f"NEGATIVE_CONTROLS all_detected={neg['all_detected']}", flush=True)
    for c in neg["cases"]:
        print(f"  {c['name']}: diffs={c['diffs_vs_incumbent']['diffs']} "
              f"guard={c['output_guard_bytes_changed']} detected={c['detected']}", flush=True)

    # Summarize all cases (excluding summary pseudo-cases without full fields).
    detail_cases = [c for c in cases if "diffs_opt_vs_incumbent" in c and
                    "shape" in c]
    seq_rec = [c for c in cases if c.get("category") == "sequential_decode"]
    seq_total = sum(c["total_diffs"] for c in seq_rec)
    seq_guard_total = sum(c["guards"]["total_guard_violations"] for c in seq_rec)
    total_diffs = sum(
        c["diffs_opt_vs_incumbent"]["diffs"] +
        c.get("diffs_opt_vs_native_cpu", {}).get("diffs", 0) +
        c.get("diffs_opt_vs_c_ref", {}).get("diffs", 0) +
        c.get("diffs_inc_vs_native_cpu", {}).get("diffs", 0) +
        c.get("diffs_inc_vs_c_ref", {}).get("diffs", 0)
        for c in detail_cases) + seq_total
    total_guard = sum(c["guards"]["total_guard_violations"] for c in detail_cases) + seq_guard_total
    repeated = [c for c in detail_cases if "repeatability" in c]
    repeat_ok = all(all(c["repeatability"].values()) for c in repeated)
    result = {
        "description": "R003.G.2A production-quality strict output-parallel vsum qualification",
        "shader": str(PROD_SHADER.relative_to(ROOT)),
        "shader_sha256": hashlib.sha256(PROD_SHADER.read_bytes()).hexdigest(),
        "candidate_kernel": "r4d_attn_vsum_f32_exact_perdim",
        "incumbent_kernel": "r4d_attn_vsum_f32_exact",
        "negative_control_shader": str(NEG_SHADER.relative_to(ROOT)),
        "negative_control_shader_sha256": hashlib.sha256(NEG_SHADER.read_bytes()).hexdigest(),
        "c_ref_source": str(C_REF_SRC.relative_to(ROOT)),
        "c_ref_sha256": hashlib.sha256(C_REF_SRC.read_bytes()).hexdigest(),
        "native_cpu_library": str(NATIVE_LIB.relative_to(ROOT)),
        "native_cpu_library_sha256": hashlib.sha256(NATIVE_LIB.read_bytes()).hexdigest(),
        "cases": cases,
        "negative_controls": neg,
        "summary": {
            "detailed_cases": len(detail_cases),
            "sequential_decode_steps": len(seq_rec[0]["steps"]) if seq_rec else 0,
            "total_bit_differences": total_diffs,
            "total_guard_violations": total_guard,
            "repeatability_cases": len(repeated),
            "repeatability_all_identical": bool(repeat_ok),
            "negative_controls_detected": neg["all_detected"],
            "by_category": {
                "sequential_decode": {
                    "steps": len(seq_rec[0]["steps"]) if seq_rec else 0,
                    "diffs": seq_total,
                    "guards": seq_guard_total,
                }
            },
        },
        "all_ok": bool(total_diffs == 0 and total_guard == 0 and repeat_ok and neg["all_detected"]),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    for c in detail_cases:
        cat = c["category"]
        s = result["summary"]["by_category"].setdefault(cat, {"cases": 0, "diffs": 0, "guards": 0})
        s["cases"] += 1
        s["diffs"] += (c["diffs_opt_vs_incumbent"]["diffs"] +
                       c.get("diffs_opt_vs_native_cpu", {}).get("diffs", 0) +
                       c.get("diffs_opt_vs_c_ref", {}).get("diffs", 0))
        s["guards"] += c["guards"]["total_guard_violations"]
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print("VSUM_QUALIFICATION_SUMMARY " + json.dumps(result["summary"], sort_keys=True), flush=True)
    print(f"VSUM_QUALIFICATION all_ok={result['all_ok']}", flush=True)
    ctx_h.ctx.close()
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
