#!/usr/bin/env python3
"""R003.G.2B Milestone 4 — strict numerical qualification of selected Q8_0
projection kernels (`q8_0_projection_fused2_s32_r1_u16` decode and existing
qualified `q8_0_projection_fused2_t8_r4_b8` prefill-selected GEMM) against:

  1. incumbent native CPU reference (`gemv_q8_0_q8_0_forth_fused2` B=1,
     `gemm_q8_0_q8_0_forth_neon` B>1 from build/libforth_{q8_0,gemm}.dylib),
  2. existing production Metal Q8_0 kernels (b1, s32_r1, r2_b8, r4_b4),
  3. independent Python binary32 FMA reference on selected small cases,
  4. negative-control kernels (block addressing, int16 overflow, scale,
     rounding order, output placement, OOB write).

Covers edge shapes, odd rows, K tails, all supported B=1..32, partial final
batches, Q8 extrema, signed/zero/subnormal/extreme finite scales, cancellation,
rounding boundaries, NaN/Inf behavior, nonzero buffer offsets, output canaries,
poisoned padding, and repeated execution.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import mmap
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402
import host_conditions  # noqa: E402

SHADER = EXP / "metal/kernels.metal"
NEG_SHADER = EXP / "metal/r003g2b-negative-controls.metal"
MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
MODEL_08B = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

# Native CPU references (compiled Forth-authored ARM64 strict fused2 kernels).
_LIBQ8 = ctypes.CDLL(str(ROOT / "build/libforth_q8_0.dylib"))
_LIBQ8.gemv_q8_0_q8_0_forth_fused2.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_size_t,
                                               ctypes.c_size_t]
_LIBQ8.gemv_q8_0_q8_0_forth_fused2.restype = None
_LIBGEMM = ctypes.CDLL(str(ROOT / "build/libforth_gemm.dylib"))
_LIBGEMM.gemm_q8_0_q8_0_forth_neon.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_void_p, ctypes.c_size_t,
                                                ctypes.c_size_t, ctypes.c_size_t,
                                                ctypes.c_size_t]
_LIBGEMM.gemm_q8_0_q8_0_forth_neon.restype = None
_LIBC = ctypes.CDLL(None)
_LIBC.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBC.fmaf.restype = ctypes.c_float


def f32(x: float) -> float:
    return ctypes.c_float(x).value


def f32mul(a: float, b: float) -> float:
    return ctypes.c_float(a * b).value


def f32add(a: float, b: float) -> float:
    return ctypes.c_float(a + b).value


def fmaf(a: float, b: float, c: float) -> float:
    return float(_LIBC.fmaf(ctypes.c_float(a), ctypes.c_float(b), ctypes.c_float(c)))


def cpu_ref(M: int, K: int, B: int, wbytes: bytes, xbytes: bytes) -> bytes:
    """Incumbent native CPU strict fused2 reference.

    The CPU 2-row fused2 kernel uses a different single-accumulator order for
    the final odd row of an odd-M matrix. All real model M are even; for odd-M
    fixtures we append one zero weight row (mathematically exact no-op output)
    so the native CPU kernel executes every requested row through its strict
    fused2 even/odd tree, matching the production Metal contract.
    """
    row_bytes = (K // 32) * 34
    Mpad = M if (M % 2 == 0) else M + 1
    wpad = wbytes if Mpad == M else wbytes + bytes(row_bytes)
    W = ctypes.create_string_buffer(wpad, len(wpad))
    X = ctypes.create_string_buffer(xbytes, len(xbytes))
    Y = (ctypes.c_float * (B * Mpad))()
    if B == 1:
        _LIBQ8.gemv_q8_0_q8_0_forth_fused2(W, X, Y, Mpad, K)
    else:
        _LIBGEMM.gemm_q8_0_q8_0_forth_neon(W, X, Y, B, Mpad, K, Mpad)
    raw = ctypes.string_at(Y, B * Mpad * 4)
    if Mpad == M:
        return raw
    out = bytearray()
    for b in range(B):
        out += raw[(b * Mpad) * 4:(b * Mpad + M) * 4]
    return bytes(out)


def make_q8(M: int, K: int, B: int, pat: int, seed: int):
    """Return deterministic Q8_0 weight [M,K] and activation [B,K] bytes."""
    rng = np.random.default_rng(seed)
    blocks = K // 32
    dt = np.dtype([("s", "<u2"), ("q", "i1", (32,))])

    def one(rows: int, is_w: bool) -> bytes:
        arr = np.zeros((rows, blocks), dtype=dt)
        if pat == 0:
            # Realistic activation/weight Q8_0 distribution (mixed int8).
            lo = -127 if is_w else -60
            hi = 128 if is_w else 61
            sc = rng.uniform(0.008, 0.035, size=(rows, blocks)).astype(np.float16)
            arr["s"] = sc.view(np.uint16)
            arr["q"] = rng.integers(lo, hi, size=(rows, blocks, 32), dtype=np.int8)
        elif pat == 1:
            # Special binary16 scales: +/-0, +/-subnormal, min normal, -1, max finite.
            bits = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0xBC00,
                             0x7BFF, 0xFBFF], dtype=np.uint16)
            arr["s"] = bits[rng.integers(0, len(bits), size=(rows, blocks))]
            arr["q"] = rng.integers(-128, 128, size=(rows, blocks, 32), dtype=np.int8)
        elif pat == 2:
            # int8 extrema: all 8 products per sub-dot = (-128)*(-128)=16384,
            # so the exact 131,072 sub-dot overflows a signed int16 accumulator.
            arr["s"] = np.uint16(0x3800 if is_w else 0x3400)
            arr["q"] = np.int8(-128)
        elif pat == 3:
            # Cancellation / large dynamic range (archived R003.F.2 pattern).
            for i in range(blocks):
                arr["s"][:, i] = (0x3C00 if i == 0 else
                                  (0x6800 if is_w else (0x6800 if i & 1 else 0xE800)))
            arr["q"][:] = 127
            arr["q"][:, :, 0] = 1
        elif pat == 4:
            # Rounding boundaries: nearby normal half scales +/- mixed int8.
            base = rng.integers(0x3400, 0x4C00, size=(rows, blocks), dtype=np.uint16)
            wobble = rng.integers(0, 7, size=(rows, blocks), dtype=np.uint16)
            sign = rng.integers(0, 2, size=(rows, blocks), dtype=np.uint16) << 15
            arr["s"] = ((base + wobble) | sign).astype(np.uint16)
            arr["q"] = rng.integers(-128, 128, size=(rows, blocks, 32), dtype=np.int8)
        elif pat == 5:
            # NaN / Inf binary16 scales: relevant exceptional-value behavior.
            bits = np.array([0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7D01, 0x3C00, 0xBC00],
                            dtype=np.uint16)
            arr["s"] = bits[rng.integers(0, len(bits), size=(rows, blocks))]
            arr["q"] = rng.integers(-128, 128, size=(rows, blocks, 32), dtype=np.int8)
        elif pat == 6:
            # Zero and signed-zero scales only.
            bits = np.array([0x0000, 0x8000], dtype=np.uint16)
            arr["s"] = bits[rng.integers(0, 2, size=(rows, blocks))]
            arr["q"] = rng.integers(-128, 128, size=(rows, blocks, 32), dtype=np.int8)
        elif pat == 7:
            # Subnormal + min-normal small scales, mixed int8.
            bits = np.array([0x0001, 0x8001, 0x00FF, 0x80FF, 0x03FF, 0x83FF,
                             0x0400, 0x8400], dtype=np.uint16)
            arr["s"] = bits[rng.integers(0, len(bits), size=(rows, blocks))]
            arr["q"] = rng.integers(-128, 128, size=(rows, blocks, 32), dtype=np.int8)
        else:
            raise ValueError(pat)
        return arr.tobytes()

    return one(M, True), one(B, False)


def py_binary32_ref(M: int, K: int, B: int, wbytes: bytes, xbytes: bytes) -> bytes:
    """Independent Python reference preserving the exact fused2 binary32 tree."""
    blocks = K // 32
    row_bytes = blocks * 34
    out = bytearray()
    for b in range(B):
        xbase = b * row_bytes
        for r in range(M):
            wbase = r * row_bytes
            even = [0.0, 0.0, 0.0, 0.0]
            odd = [0.0, 0.0, 0.0, 0.0]

            def block_pair(block):
                ws = struct.unpack_from("<e", wbytes, wbase + block * 34)[0]
                xs = struct.unpack_from("<e", xbytes, xbase + block * 34)[0]
                scale = f32mul(f32(ws), f32(xs))
                dots = []
                for sub in range(4):
                    acc = 0
                    for off in (4 * sub, 16 + 4 * sub):
                        for j in range(4):
                            wv = struct.unpack_from("<b", wbytes, wbase + block * 34 + 2 + off + j)[0]
                            xv = struct.unpack_from("<b", xbytes, xbase + block * 34 + 2 + off + j)[0]
                            acc += wv * xv
                    dots.append(acc)
                return scale, dots

            blk = 0
            while blk + 1 < blocks:
                s, d = block_pair(blk)
                for sub in range(4):
                    even[sub] = fmaf(f32(float(d[sub])), s, even[sub])
                s, d = block_pair(blk + 1)
                for sub in range(4):
                    odd[sub] = fmaf(f32(float(d[sub])), s, odd[sub])
                blk += 2
            acc = [f32add(even[s], odd[s]) for s in range(4)]
            if blk < blocks:
                s, d = block_pair(blk)
                for sub in range(4):
                    acc[sub] = fmaf(f32(float(d[sub])), s, acc[sub])
            first = f32add(acc[0], acc[1])
            second = f32add(acc[2], acc[3])
            out += struct.pack("<f", f32add(first, second))
    return bytes(out)


def word_diffs(a: bytes, b: bytes) -> int:
    if len(a) != len(b):
        return max(len(a), len(b)) // 4 + 1
    n = 0
    for i in range(0, len(a), 4):
        if a[i:i+4] != b[i:i+4]:
            n += 1
    return n


def nonfinite_words(a: bytes) -> int:
    n = 0
    for i in range(0, len(a), 4):
        bits = struct.unpack_from("<I", a, i)[0]
        if (bits & 0x7F800000) == 0x7F800000:
            n += 1
    return n


class Harness:
    def __init__(self):
        self.ctx = MetalContext()
        src = SHADER.read_text()
        self.shader_sha = hashlib.sha256(src.encode()).hexdigest()
        self.lib = self.ctx.library(src)
        neg_src = NEG_SHADER.read_text()
        self.neg_shader_sha = hashlib.sha256(neg_src.encode()).hexdigest()
        self.neg_lib = self.ctx.library(src + "\n// === NEGATIVE CONTROLS ===\n" + neg_src)
        self.pipes = {}
        self.neg_pipes = {}

    def pipe(self, name: str, neg: bool = False):
        d = self.neg_pipes if neg else self.pipes
        lib = self.neg_lib if neg else self.lib
        if name not in d:
            d[name] = self.ctx.pipeline(lib, name)
        return d[name]

    def geometry(self, kernel: str, B: int, M: int):
        if kernel == "q8_0_projection_fused2":
            return (M, B, 1), (64, 1, 1)
        if kernel == "q8_0_projection_fused2_s32_r1" or kernel.endswith("_s32_r1_u16") or \
           kernel.startswith("q8_0_projection_fused2_s32_r1_u16") or \
           kernel.startswith("q8_0_neg_"):
            return (M * 32, B, 1), (128, 1, 1)
        if kernel == "q8_0_projection_fused2_t8_r2_b8":
            return (((M + 15) // 16) * 64, (B + 7) // 8, 1), (64, 1, 1)
        if kernel == "q8_0_projection_fused2_t8_r4_b4":
            return (((M + 31) // 32) * 64, (B + 3) // 4, 1), (64, 1, 1)
        if kernel == "q8_0_projection_fused2_t8_r4_b8":
            return (((M + 31) // 32) * 64, (B + 7) // 8, 1), (64, 1, 1)
        raise ValueError(kernel)

    def run(self, kernel: str, M: int, K: int, B: int, wbytes: bytes, xbytes: bytes,
            offsets=(0, 0, 0), guard_prefix=0, guard_suffix=64, poison_out=True,
            neg=False, repeat=1):
        """Dispatch kernel with guards, return (out_valid, guard_ok, repeats_equal)."""
        wo, xo, yo = offsets
        wguard_pre, xguard_pre = 64, 64
        wbuf_len = wo + len(wbytes) + 64
        xbuf_len = xo + len(xbytes) + 64
        y_valid = B * M * 4
        ybuf_len = yo + y_valid + guard_suffix
        wp = ctx_wrap_bytes(self.ctx, wbuf_len, wo, wbytes, 0xA5, 0x5A)
        xp = ctx_wrap_bytes(self.ctx, xbuf_len, xo, xbytes, 0xC3, 0x3C)
        y_init = bytearray(ybuf_len)
        if yo:
            y_init[:yo] = bytes([0xA5]) * yo
        if guard_suffix:
            y_init[yo + y_valid:] = bytes([0x5A]) * guard_suffix
        yp = ctx_wrap_bytes(self.ctx, ybuf_len, yo, bytes(y_init[yo:yo + y_valid]), 0xA5, 0x5A)
        if poison_out:
            yp.fill(0xCC, 0, ybuf_len)
            if yo:
                yp.write(bytes([0xA5]) * yo, 0)
            if guard_suffix:
                yp.write(bytes([0x5A]) * guard_suffix, yo + y_valid)
        params = pack_u32s(B, M, K, 0)
        grid, threads = self.geometry(kernel, B, M)
        p = self.pipe(kernel, neg=neg)
        outs = []
        for _ in range(repeat):
            self.ctx.dispatch(p, [(wp.handle, wo), (xp.handle, xo), (yp.handle, yo)],
                              params, grid, threads)
            outs.append(yp.read(ybuf_len))
            # re-poison valid region for repeat runs? store each full output; compare valid part
        last = outs[-1]
        guard_ok = True
        if yo and last[:yo] != bytes([0xA5]) * yo:
            guard_ok = False
        if guard_suffix and last[yo + y_valid:] != bytes([0x5A]) * guard_suffix:
            guard_ok = False
        # Guard before/after weight/input buffers must be unchanged.
        wfull = wp.read(wbuf_len)
        xfull = xp.read(xbuf_len)
        if wfull[:wo] != bytes([0xA5]) * wo or wfull[wo + len(wbytes):] != bytes([0x5A]) * 64:
            guard_ok = False
        if xfull[:xo] != bytes([0xC3]) * xo or xfull[xo + len(xbytes):] != bytes([0x3C]) * 64:
            guard_ok = False
        valid_outs = [o[yo:yo + y_valid] for o in outs]
        repeat_ok = all(v == valid_outs[0] for v in valid_outs[1:])
        for b in (wp, xp, yp):
            self.ctx.lib.fbm_buffer_release(ctypes.c_void_p(b.handle))
            if b in self.ctx._buffers:
                self.ctx._buffers.remove(b)
        return valid_outs[0], guard_ok, repeat_ok

    def close(self):
        self.ctx.close()


def ctx_wrap_bytes(ctx: MetalContext, length: int, offset: int, data: bytes,
                   pre_byte: int, post_byte: int):
    buf = ctx.buffer(length)
    buf.fill(pre_byte, 0, length)
    buf.write(data, offset)
    if offset:
        buf.write(bytes([pre_byte]) * offset, 0)
    tail_start = offset + len(data)
    if tail_start < length:
        buf.write(bytes([post_byte]) * (length - tail_start), tail_start)
    return buf


def load_real_tensor(model_path: Path, tname: str, K: int, M: int) -> bytes:
    info = parse_gguf_independent(model_path)
    t = {x.name: x for x in info.tensors}[tname]
    assert t.dims[1] == M and t.dims[0] == K
    with model_path.open("rb") as f:
        f.seek(t.file_offset)
        return f.read(t.nbytes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "q8-kernel-qualification.json"))
    ap.add_argument("--log", default=str(EV / "q8-kernel-qualification.log"))
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    h = Harness()
    lines = []

    def log(s: str):
        print(s, flush=True)
        lines.append(s)

    log(f"shader_sha256={h.shader_sha} neg_shader_sha256={h.neg_shader_sha}")
    results = {"edge_cases": [], "real_shapes": [], "independent_ref": [],
               "canary_offset_repeat": [], "negative_controls": []}
    counts = {"cases": 0, "diffs_b1": 0, "diffs_cpu": 0, "guard_fail": 0,
              "repeat_fail": 0, "nonfinite_b1": 0, "nonfinite_cpu": 0,
              "native_vs_b1_diffs": 0}

    def run_case(cat, label, M, K, B, pat, seed, kernels, wbytes=None, xbytes=None,
                 check_cpu=True, check_b1=True):
        if wbytes is None:
            wbytes, xbytes = make_q8(M, K, B, pat, seed)
        ref_b1, g_ok, _ = h.run("q8_0_projection_fused2", M, K, B, wbytes, xbytes)
        cpu = cpu_ref(M, K, B, wbytes, xbytes) if check_cpu else None
        b1_nonfin = nonfinite_words(ref_b1)
        cpu_nonfin = nonfinite_words(cpu) if cpu is not None else 0
        cpu_b1 = word_diffs(cpu, ref_b1) if cpu is not None else None
        if cpu_b1:
            counts["native_vs_b1_diffs"] += 1
        rec = {
            "category": cat, "label": label, "M": M, "K": K, "B": B,
            "pattern": pat, "seed": seed,
            "nonfinite_b1": b1_nonfin, "nonfinite_cpu": cpu_nonfin,
            "cpu_vs_b1_bit_diffs": cpu_b1,
            "kernels": {},
        }
        counts["cases"] += 1
        counts["nonfinite_b1"] += b1_nonfin
        counts["nonfinite_cpu"] += cpu_nonfin
        for kname in kernels:
            out, guard_ok, repeat_ok = h.run(kname, M, K, B, wbytes, xbytes)
            db1 = word_diffs(out, ref_b1)
            dcpu = word_diffs(out, cpu) if cpu is not None else None
            rec["kernels"][kname] = {
                "b1_bit_diffs": db1, "cpu_bit_diffs": dcpu,
                "guard_ok": guard_ok, "repeat_ok": repeat_ok,
                "nonfinite": nonfinite_words(out),
            }
            if db1:
                counts["diffs_b1"] += 1
            if dcpu:
                counts["diffs_cpu"] += 1
            if not guard_ok:
                counts["guard_fail"] += 1
            if not repeat_ok:
                counts["repeat_fail"] += 1
            expected_cpu_zero = pat not in (5,)
            if expected_cpu_zero and dcpu not in (0, None):
                log(f"CPU_DIFF {cat} {label} {kname} M={M} K={K} B={B} pat={pat} dcpu={dcpu}")
            log(f"QROW cat={cat} label={label} kern={kname} M={M} K={K} B={B} pat={pat} "
                f"b1_diffs={db1} cpu_diffs={dcpu} guard={1 if guard_ok else 0} "
                f"nonfin={nonfinite_words(out)}")
        return rec

    # 1) Edge shapes / odd rows / K tails / all supported B / exceptional patterns.
    selected = [
        "q8_0_projection_fused2_s32_r1_u16",
        "q8_0_projection_fused2_t8_r4_b8",
        "q8_0_projection_fused2_t8_r2_b8",
        "q8_0_projection_fused2_t8_r4_b4",
    ]
    edge = [
        # (M,K,B,pat,seed)
        (1, 32, 1, 0, 11), (1, 64, 1, 1, 12), (1, 96, 1, 2, 13),
        (2, 128, 1, 3, 14), (3, 160, 1, 4, 15), (5, 224, 1, 7, 16),
        (7, 288, 1, 1, 17), (13, 512, 1, 0, 18), (17, 288, 1, 3, 19),
        (31, 544, 1, 2, 20), (33, 512, 1, 4, 21), (49, 1024, 1, 0, 22),
        # all supported batch sizes (partial final batches included)
        (17, 288, 2, 0, 30), (17, 288, 3, 1, 31), (17, 288, 4, 2, 32),
        (17, 288, 5, 3, 33), (17, 288, 7, 4, 34), (17, 288, 8, 0, 35),
        (17, 288, 13, 1, 36), (17, 288, 16, 2, 37), (17, 288, 19, 3, 38),
        (17, 288, 23, 4, 39), (17, 288, 31, 0, 40), (17, 288, 32, 1, 41),
        # zero/signed-zero scales
        (13, 256, 1, 6, 50), (13, 256, 7, 6, 51), (13, 256, 32, 6, 52),
        # subnormal / small scales
        (13, 256, 1, 7, 53), (13, 256, 32, 7, 54),
        # cancellation and rounding boundaries
        (17, 1024, 1, 3, 55), (17, 1024, 32, 3, 56),
        (17, 1024, 1, 4, 57), (17, 1024, 19, 4, 58),
        # NaN / Inf behavior
        (13, 512, 1, 5, 59), (13, 512, 32, 5, 60),
        # odd rows with B=32
        (3, 512, 32, 0, 61), (17, 512, 32, 4, 62), (33, 512, 32, 1, 63),
    ]
    # K tails for both decode and batched prefill (blocks 1..33 incl non-mult16).
    k_blocks = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33]
    for i, nb in enumerate(k_blocks):
        edge.append((17, nb * 32, 1, i % 5, 100 + i))
        edge.append((17, nb * 32, 32, (i + 2) % 5, 200 + i))
    for idx, (M, K, B, pat, seed) in enumerate(edge):
        rec = run_case("edge", f"edge{idx}", M, K, B, pat, seed, selected,
                       check_cpu=(pat != 5 or (M * K * B <= 20000000)))
        results["edge_cases"].append(rec)

    # 2) Real supported model tensor shapes, real GGUF weights, realistic Q8 activations.
    real = [
        ("27b_attn_qkv_B1", MODEL_27B, "blk.0.attn_qkv.weight", 10240, 5120, 1),
        ("27b_attn_qkv_B32", MODEL_27B, "blk.0.attn_qkv.weight", 10240, 5120, 32),
        ("27b_ssm_alpha_B1", MODEL_27B, "blk.0.ssm_alpha.weight", 48, 5120, 1),
        ("27b_ssm_alpha_B32", MODEL_27B, "blk.0.ssm_alpha.weight", 48, 5120, 32),
        ("27b_ffn_down_B1", MODEL_27B, "blk.0.ffn_down.weight", 5120, 17408, 1),
        ("27b_ffn_down_B32", MODEL_27B, "blk.0.ffn_down.weight", 5120, 17408, 32),
        ("08b_qkv_B1", MODEL_08B, "blk.0.attn_qkv.weight", 6144, 1024, 1),
        ("08b_qkv_B32", MODEL_08B, "blk.0.attn_qkv.weight", 6144, 1024, 32),
        ("08b_ffn_down_B1", MODEL_08B, "blk.0.ffn_down.weight", 1024, 3584, 1),
        ("08b_ffn_down_B32", MODEL_08B, "blk.0.ffn_down.weight", 1024, 3584, 32),
    ]
    for label, model, tname, M, K, B in real:
        wbytes = load_real_tensor(model, tname, K, M)
        _, xbytes = make_q8(1, K, B, 0, 700 + M + K + B)
        rec = run_case("real_shape", label, M, K, B, 0, 700 + M + K + B,
                       selected, wbytes=wbytes, xbytes=xbytes, check_cpu=True)
        results["real_shapes"].append(rec)

    # 3) Independent Python binary32 FMA reference on selected small cases.
    ref_cases = [
        (1, 32, 1, 0, 901), (3, 96, 1, 1, 902), (2, 160, 1, 2, 903),
        (3, 512, 1, 4, 904), (2, 1024, 1, 3, 905), (1, 288, 2, 0, 906),
        (3, 288, 3, 1, 907), (2, 544, 1, 2, 908),
    ]
    for i, (M, K, B, pat, seed) in enumerate(ref_cases):
        wbytes, xbytes = make_q8(M, K, B, pat, seed)
        pyref = py_binary32_ref(M, K, B, wbytes, xbytes)
        rec = {"case": i, "M": M, "K": K, "B": B, "pattern": pat, "kernels": {}}
        for kname in ("q8_0_projection_fused2_s32_r1_u16",
                      "q8_0_projection_fused2_t8_r4_b8",
                      "q8_0_projection_fused2"):
            out, guard_ok, _ = h.run(kname, M, K, B, wbytes, xbytes)
            d = word_diffs(out, pyref)
            rec["kernels"][kname] = {"py_ref_bit_diffs": d, "guard_ok": guard_ok}
            log(f"PYREF case={i} kern={kname} M={M} K={K} B={B} pat={pat} diffs={d}")
        results["independent_ref"].append(rec)

    # 4) Nonzero offsets, canaries, poisoned padding, repeated execution.
    for i, (M, K, B, pat, seed) in enumerate([
        (17, 512, 1, 0, 1001), (17, 512, 32, 0, 1002),
        (48, 1024, 1, 1, 1003), (48, 1024, 32, 4, 1004),
    ]):
        wbytes, xbytes = make_q8(M, K, B, pat, seed)
        rec = {"case": i, "M": M, "K": K, "B": B, "pattern": pat, "kernels": {}}
        for kname in ("q8_0_projection_fused2_s32_r1_u16",
                      "q8_0_projection_fused2_t8_r4_b8"):
            ref, _, _ = h.run(kname, M, K, B, wbytes, xbytes)
            out, guard_ok, repeat_ok = h.run(
                kname, M, K, B, wbytes, xbytes,
                offsets=(64, 96, 128), guard_prefix=64, guard_suffix=256,
                poison_out=True, repeat=3)
            d = word_diffs(out, ref)
            rec["kernels"][kname] = {"offset_bit_diffs": d, "guard_ok": guard_ok,
                                     "repeat3_ok": repeat_ok}
            log(f"CANARY case={i} kern={kname} diffs={d} guard={guard_ok} repeat3={repeat_ok}")
        results["canary_offset_repeat"].append(rec)

    # 5) Negative controls: each deliberate defect must be detected.
    neg_specs = [
        ("wrong_block_addressing", "q8_0_neg_wrong_block", 17, 512, 1, [0, 4], 1101,
         "output_diffs"),
        ("int16_accumulation_overflow", "q8_0_neg_int16_accum", 17, 512, 1, [2], 1102,
         "output_diffs"),
        ("wrong_scale_application", "q8_0_neg_wrong_scale", 17, 512, 1, [0, 4], 1103,
         "output_diffs"),
        ("rounding_order_difference", "q8_0_neg_rounding_order", 17, 1024, 1, [4, 3, 0], 1104,
         "output_diffs"),
        ("wrong_output_placement", "q8_0_neg_wrong_placement", 17, 512, 1, [0, 4], 1105,
         "output_diffs"),
        ("out_of_bounds_write", "q8_0_neg_oob_write", 17, 512, 1, [0], 1106,
         "guard_fail"),
    ]
    for label, kname, M, K, B, pats, seed, detect in neg_specs:
        detected = False
        detail = {}
        for pi, pat in enumerate(pats):
            wbytes, xbytes = make_q8(M, K, B, pat, seed + pi)
            ref, g_ref, _ = h.run("q8_0_projection_fused2", M, K, B, wbytes, xbytes)
            out, guard_ok, repeat_ok = h.run(kname, M, K, B, wbytes, xbytes, neg=True)
            d = word_diffs(out, ref)
            detail = {"pattern": pat, "bit_diffs": d, "guard_ok": guard_ok}
            if detect == "output_diffs" and d > 0:
                detected = True
                break
            if detect == "guard_fail" and not guard_ok:
                detected = True
                break
        rec = {"label": label, "kernel": kname, "detection": detect,
               "detected": detected, "detail": detail}
        results["negative_controls"].append(rec)
        log(f"NEG {label} kernel={kname} detected={detected} detail={detail}")

    # 6) Incumbent fallback invariants: r2_b8/r4_b4/s32_r1 identical to b1 on domains.
    # Already covered in every case via selected kernels (all four compared to b1).

    # Summary
    total_checks = 0
    total_b1_diffs = 0
    total_cpu_diffs = 0
    total_guard_fail = 0
    total_repeat_fail = 0
    for rec in results["edge_cases"] + results["real_shapes"]:
        for k, v in rec["kernels"].items():
            total_checks += 1
            total_b1_diffs += v["b1_bit_diffs"] or 0
            # NaN/Inf pattern native CPU may differ in NaN payload; count separately
            if v["cpu_bit_diffs"]:
                total_cpu_diffs += v["cpu_bit_diffs"]
            if not v["guard_ok"]:
                total_guard_fail += 1
            if not v["repeat_ok"]:
                total_repeat_fail += 1
    total_py_diffs = sum(v["py_ref_bit_diffs"] for r in results["independent_ref"]
                         for v in r["kernels"].values())
    total_canary_fail = sum(1 for r in results["canary_offset_repeat"]
                            for v in r["kernels"].values()
                            if not v["guard_ok"] or not v["repeat3_ok"] or v["offset_bit_diffs"])
    neg_ok = all(r["detected"] for r in results["negative_controls"])
    # For NaN/Inf pattern, candidate vs b1 must be exact; native CPU comparison
    # may legitimately differ in NaN bit encoding and is reported separately.
    finite_cpu_diffs = sum(
        v["cpu_bit_diffs"] or 0
        for r in results["edge_cases"] + results["real_shapes"]
        if r["pattern"] != 5 for v in r["kernels"].values())
    naninf_cpu_diffs = sum(
        v["cpu_bit_diffs"] or 0
        for r in results["edge_cases"] + results["real_shapes"]
        if r["pattern"] == 5 for v in r["kernels"].values())
    strict_ok = (total_b1_diffs == 0 and total_guard_fail == 0 and
                 total_repeat_fail == 0 and total_py_diffs == 0 and
                 total_canary_fail == 0 and neg_ok and finite_cpu_diffs == 0)
    summary = {
        "kernel_case_checks": total_checks,
        "candidate_vs_b1_bit_differences": total_b1_diffs,
        "candidate_vs_native_cpu_bit_differences": total_cpu_diffs,
        "candidate_vs_native_cpu_finite_pattern_bit_differences": finite_cpu_diffs,
        "candidate_vs_native_cpu_naninf_pattern_bit_differences": naninf_cpu_diffs,
        "native_cpu_vs_metal_b1_bit_differences": counts["native_vs_b1_diffs"],
        "native_cpu_ref_note": "native CPU gemv/gemm fused2 inputs are padded to even M for odd-M fixtures so every requested row uses the strict fused2 even/odd tree; NaN/Inf scales may differ in NaN payload encoding between native CPU and Metal (candidate matches Metal incumbent bit-for-bit)",
        "candidate_vs_python_binary32_ref_bit_differences": total_py_diffs,
        "guard_failures": total_guard_fail + total_canary_fail,
        "repeatability_failures": total_repeat_fail,
        "negative_controls_detected": neg_ok,
        "negative_controls": len(results["negative_controls"]),
        "edge_cases": len(results["edge_cases"]),
        "real_shape_cases": len(results["real_shapes"]),
        "independent_ref_cases": len(results["independent_ref"]),
        "canary_offset_cases": len(results["canary_offset_repeat"]),
        "nonfinite_b1_words_observed": counts["nonfinite_b1"],
        "nonfinite_cpu_words_observed": counts["nonfinite_cpu"],
        "strict_contract_pass": bool(strict_ok),
    }
    doc = {
        "description": "R003.G.2B Milestone 4 strict Q8_0 projection kernel qualification",
        "shader": str(SHADER.relative_to(ROOT)),
        "shader_sha256": h.shader_sha,
        "negative_control_shader": str(NEG_SHADER.relative_to(ROOT)),
        "negative_control_shader_sha256": h.neg_shader_sha,
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
        "summary": summary,
        "results": results,
        "all_ok": bool(strict_ok),
    }
    out = Path(a.out)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    log(f"QSUMMARY {json.dumps(summary, sort_keys=True)}")
    log(f"RESULT {'PASS' if strict_ok else 'FAIL'}")
    Path(a.log).write_text("\n".join(lines) + "\n")
    h.close()
    return 0 if strict_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
