#!/usr/bin/env python3
"""R003.G.2C Milestone 5 — strict BF16 candidate kernel qualification.

Compares the R003.G.2C candidate kernels (a7 production entry, a8b2, a9) with:
  1. the production native CPU BF16 incumbent (`r002_bf16_f2_pw_ldnp` /
     `gemm_bf16_f32_forth_neon`, via the Forth-authored ARM64 dylibs);
  2. the production Metal BF16 incumbent (`bf16_a6_strict_dd_cert_s8` / `_b4`);
  3. the independent Python/NumPy binary64 reference (finite inputs only);
and runs negative controls (textual variants of the candidate shader) that
must be detected.  Output padding canaries, nontrivial buffer offsets/strides,
repeat execution, exhaustive K=1 BF16 patterns and device-side cascade counters
are included.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import bf16_harness as H  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402
import host_conditions  # noqa: E402

POISON = 0x5A5A5A5A
TENSOR = {"q": "blk.3.attn_q.weight", "k": "blk.3.attn_k.weight", "v": "blk.3.attn_v.weight"}


def f32(x) -> np.float32:
    return np.float32(x)


def bf16_bits(x: float) -> int:
    return int(np.float32(x).view(np.uint32) >> 16)


def bits_f32(b: int) -> np.float32:
    return np.array([b], dtype=np.uint32).view(np.float32)[0]


def rnd_w(rng, M, K, lo=0x3800, hi=0x4000, signs=True) -> np.ndarray:
    w = rng.integers(lo, hi, size=M * K, dtype=np.uint32)
    if signs:
        w ^= (rng.integers(0, 2, size=M * K, dtype=np.uint32) << 15)
    return (w & 0xffff).astype(np.uint16).reshape(M, K)


def rnd_x(rng, B, K, scale=0.5) -> np.ndarray:
    return (rng.standard_normal((B, K)).astype(np.float32) * f32(scale))


def build_fixtures(t27, model_path, quick: bool, tiny: bool = False) -> list[dict]:
    rng = np.random.default_rng(20261224)
    F: list[dict] = []

    def add(name, W, X, classes, ldy_extra=0, off=False, py=True, cpu=True):
        F.append({"name": name, "W": np.ascontiguousarray(W, dtype=np.uint16),
                  "X": np.ascontiguousarray(X, dtype=np.float32), "classes": classes,
                  "ldy_extra": ldy_extra, "off": off, "py": py, "cpu": cpu})

    def real(key, rows=None, K=None):
        t = t27[TENSOR[key]]
        M, Kk = t.dims[1], t.dims[0]
        if K is not None:
            W = H.read_tensor_u16(model_path, t.file_offset, M * Kk).reshape(M, Kk)[:rows, :K]
        elif rows is not None:
            W = H.read_tensor_u16(model_path, t.file_offset, rows * Kk).reshape(rows, Kk)
        else:
            W = H.read_tensor_u16(model_path, t.file_offset, M * Kk).reshape(M, Kk)
        return W

    # 1. Production shapes with real 27B weights.
    for key in ("q", "k", "v"):
        for B in (1, 2, 7, 8, 16, 19, 31, 32):
            if quick and B not in (1, 7, 32):
                continue
            if tiny and not ((key == "q" and B == 7) or (key != "q" and B == 1)):
                continue
            W = real(key)
            add(f"prod_{key}_b{B}", W, rnd_x(rng, B, W.shape[1]), ["production_shape", "real_weights"],
                ldy_extra=3, off=True)
    # 2. Production K with small/odd M (single-row tail rule, trailing odd row).
    for M in (1, 2, 3, 5, 16, 17):
        if tiny and M not in (1, 3):
            continue
        W = real("k", rows=M)
        add(f"prodK_M{M}", W, rnd_x(rng, 1, 5120), ["odd_rows", "tail_rule"])
    # 3. Production K with odd/partial K.
    for K in (5119, 5121, 5136, 5152):
        if tiny and K != 5121:
            continue
        W = real("k", rows=6, K=min(K, 5120))
        if K > 5120:
            W = np.concatenate([W, rnd_w(rng, 6, K - 5120)], axis=1)
        add(f"prodK_K{K}_M6", W, rnd_x(rng, 2, K), ["k_tail"])
    # 4. Small shapes: M/K boundaries and tails.
    Ms = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33]
    Ks = [1, 2, 7, 8, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 63, 64, 65, 96, 127, 128, 129, 255, 256, 257, 512]
    n = 0
    tiny_small = {(1, 1), (2, 7), (3, 17), (8, 33), (7, 24), (16, 32), (9, 129)}
    for M in Ms:
        for K in Ks:
            if quick and (M + K) % 5:
                continue
            if tiny and (M, K) not in tiny_small:
                continue
            B = 1 + (n % 3)
            add(f"small_M{M}_K{K}_B{B}", rnd_w(rng, M, K), rnd_x(rng, B, K), ["small_shape", "k_tail"])
            n += 1
    # 5. High dynamic range.
    for i in range(6):
        if tiny and i > 1:
            continue
        M, K, B = 12 + 4 * i, 512 + 96 * i, 1 + i % 3
        w = rng.integers(0x3000, 0x4c00, size=M * K, dtype=np.uint32)
        w ^= (rng.integers(0, 2, size=M * K, dtype=np.uint32) << 15)
        W = (w & 0xffff).astype(np.uint16).reshape(M, K)
        X = (rng.standard_normal((B, K)).astype(np.float32) *
             (2.0 ** rng.integers(-30, 30, size=(B, K))).astype(np.float32))
        add(f"hdr_{i}_M{M}_K{K}_B{B}", W, X, ["high_dynamic_range"])
    # 6. Reduction-order cancellation (+-2^60): binary64 lane partials round.
    for K in (16, 24, 40, 72):
        for M in (2, 3):
            if tiny and (K, M) != (16, 2):
                continue
            W = np.full((M, K), bf16_bits(1.0), dtype=np.uint16)
            X = np.zeros((1, K), dtype=np.float32)
            for l in range(8):
                X[0, l] = f32(2.0 ** 60)
                if l + 8 < K:
                    X[0, l + 8] = f32(2.0 ** -30)
                if l + 16 < K:
                    X[0, l + 16] = f32(-(2.0 ** 60))
            X[0, 9] = f32(2.0 ** -30)
            X[0, 1] = f32(3.0)
            add(f"cancel60_K{K}_M{M}", W, X, ["cancellation", "reduction_order"])
    # 6b. Tree-order fixtures: +/-2^60 placed in different lanes so that the
    # incumbent binary64 tree loses the 3.0 term while the exact real sum keeps
    # it (a method certified only against the real sum would answer 3.0).
    for (p60, m60, three) in ((0, 1, 2), (0, 2, 4), (4, 0, 2), (0, 4, 1), (5, 3, 0), (7, 0, 4)):
        for K in (16, 24):
            for M in (2, 3):
                if tiny and (p60, m60, three, K, M) not in {(0, 1, 2, 16, 2), (0, 2, 4, 16, 2), (7, 0, 4, 24, 3)}:
                    continue
                W = np.full((M, K), bf16_bits(1.0), dtype=np.uint16)
                X = np.zeros((1, K), dtype=np.float32)
                X[0, p60] = f32(2.0 ** 60)
                X[0, m60] = f32(-(2.0 ** 60))
                X[0, three] = f32(3.0)
                X[0, 8 + (three + 3) % 8] = f32(2.0 ** -20)
                add(f"treeorder_{p60}_{m60}_{three}_K{K}_M{M}", W, X,
                    ["tree_order", "cancellation", "reduction_order"])
    # 6c. Lane-order fixture: within one lane, ascending vs descending k changes
    # the binary64 partial sums (2^60, 2^-30, -2^60, 2^-10 at k = 0, 8, 16, 24).
    for M in (2, 3):
        if tiny and M != 2:
            continue
        W = np.full((M, 32), bf16_bits(1.0), dtype=np.uint16)
        X = np.zeros((1, 32), dtype=np.float32)
        X[0, 0] = f32(2.0 ** 60); X[0, 8] = f32(2.0 ** -30); X[0, 16] = f32(-(2.0 ** 60)); X[0, 24] = f32(2.0 ** -10)
        add(f"laneorder_K32_M{M}", W, X, ["lane_order", "reduction_order"])

    # 7. Midpoint / tie and near-boundary fixtures.
    i = 0
    for base in (1.0, 1.0 + 2.0 ** -23, 2.0 ** -3, 3.0 * 2.0 ** -5):
        e = np.floor(np.log2(base))
        half_ulp = 2.0 ** (e - 24)
        for delta in (0.0, 2.0 ** -53, -2.0 ** -53, 2.0 ** -90, -2.0 ** -90):
            W = np.full((2, 16), bf16_bits(1.0), dtype=np.uint16)
            X = np.zeros((1, 16), dtype=np.float32)
            X[0, 0] = f32(base)
            X[0, 1] = f32(half_ulp)
            if delta != 0.0:
                X[0, 2] = f32(delta * 2.0 ** e)
            add(f"tie_{i}_base{base}_d{delta}", W, X, ["rounding_boundary"])
            i += 1
    # 8. Signed zeros and exact zero results.
    W = rnd_w(rng, 6, 32)
    add("zero_x", W, np.zeros((2, 32), dtype=np.float32), ["signed_zero"])
    X = np.zeros((1, 32), dtype=np.float32); X[0, :] = f32(-0.0)
    add("negzero_x", W, X, ["signed_zero"])
    Wz = np.zeros((4, 16), dtype=np.uint16); Wz[1, :] = 0x8000
    add("zero_w", Wz, rnd_x(rng, 1, 16), ["signed_zero"])
    Wc = np.full((3, 32), bf16_bits(1.0), dtype=np.uint16)
    Xc = rnd_x(rng, 2, 32); Xc[:, 16:] = -Xc[:, :16]
    add("exact_cancel", Wc, Xc, ["signed_zero", "cancellation"])
    add("exact_cancel_negzero", Wc, np.where(Xc == 0, f32(-0.0), Xc), ["signed_zero", "cancellation"])
    # 9. Subnormals (BF16 subnormal weights, f32 subnormal activations).
    Ws = rnd_w(rng, 12, 48, lo=0x0001, hi=0x0080)
    Ws[:6] = (rng.integers(0x0001, 0x0080, size=(6, 48), dtype=np.uint32) |
              (rng.integers(0, 2, size=(6, 48), dtype=np.uint32) << 15)).astype(np.uint16)
    add("subnormal_w", Ws, rnd_x(rng, 2, 48, scale=1.0), ["subnormal"])
    Xs = rnd_x(rng, 2, 48, scale=1e-40)
    add("subnormal_x", rnd_w(rng, 9, 48), Xs + np.where(np.arange(48) % 3 == 0, f32(1e-45), f32(0)), ["subnormal"])
    Nm = np.full((4, 24), bf16_bits(2.0 ** -126), dtype=np.uint16); Nm[1, :] = 0x0001; Nm[2, :] = 0x007f
    add("subnormal_sum", Nm, np.ones((1, 24), dtype=np.float32), ["subnormal", "signed_zero"])
    # 10. Extreme finite (overflow guard).
    We = np.full((4, 32), 0x7f7f, dtype=np.uint16); We[1, :] = 0xff7f; We[2, :] = 0x7f00
    Xe = np.full((1, 32), 2.0 ** 100, dtype=np.float32)
    add("extreme_overflow", We, Xe, ["extreme_finite"], py=False)
    add("extreme_finite", np.full((4, 32), 0x7f7f, dtype=np.uint16),
        np.full((1, 32), 2.0 ** -60, dtype=np.float32), ["extreme_finite"], py=False)
    # 11. Non-finite: Inf, NaN payloads, Inf*0, multiple exceptional operands.
    Wn = rnd_w(rng, 8, 32); Xn = rnd_x(rng, 1, 32)
    Wn[0, 3] = 0x7f80; Wn[1, 5] = 0xff80; Wn[2, 7] = 0x7fc0; Wn[3, 9] = 0x7f81
    Wn[4, 11] = 0xffc0; Wn[5, 13] = 0x7f80; Wn[6, 15] = 0x7fc1; Wn[7, 17] = 0x0000
    Xn2 = Xn.copy()
    Xn2[0, 19] = bits_f32(0x7f800000); Xn2[0, 21] = bits_f32(0xff800000)
    Xn2[0, 23] = bits_f32(0x7fc00000); Xn2[0, 25] = bits_f32(0x7f800001)
    Xn2[0, 27] = bits_f32(0x00000000); Xn2[0, 29] = bits_f32(0x80000000)
    Xn2[0, 31] = bits_f32(0xffc00000)
    add("nonfinite_w", Wn, Xn, ["nonfinite"], py=False, cpu=True)
    add("nonfinite_wx", Wn, Xn2, ["nonfinite"], py=False, cpu=True)
    add("nonfinite_inf_zero", np.full((4, 16), 0x7f80, dtype=np.uint16),
        np.where(np.arange(16) % 2 == 0, f32(0.0), f32(1.0)).reshape(1, 16), ["nonfinite"], py=False)
    # 12. Stride / canary / offset fixture.
    add("stride_M7_K24_B3_ldy14", rnd_w(rng, 7, 24), rnd_x(rng, 3, 24), ["stride_offset"],
        ldy_extra=7, off=True)
    # 13. Exhaustive BF16 patterns at K=1 against representative activations.
    patterns = np.arange(65536, dtype=np.uint16)
    xs = [1.0, -1.0, 0.5, 3.0, 1e-10, 1e10, 2.0 ** -60, 2.0 ** 60, 2.0 ** -100, 1.401298464e-45,
          0.0, -0.0, 2.0 ** 20 + 1.0, 2.0 ** 20 + 3.0, 3.4028235e38, -3.4028235e38]
    if tiny:
        for i, xv in ((0, 1.0), (9, 1.401298464e-45)):
            add(f"exhaustive_k1_x{i}_tiny", patterns.reshape(-1, 1),
                np.full((1, 1), np.float32(xv), dtype=np.float32), ["exhaustive_k1"], py=bool(np.isfinite(np.float32(xv))))
    elif not quick:
        for i, xv in enumerate(xs):
            finite = np.isfinite(np.float32(xv))
            for blk in range(0, 65536, 8192):
                W = patterns[blk:blk + 8192].reshape(-1, 1)
                add(f"exhaustive_k1_x{i}_{blk}", W, np.full((1, 1), np.float32(xv), dtype=np.float32),
                    ["exhaustive_k1"], py=finite)
    else:
        W = patterns.reshape(-1, 1)
        add("exhaustive_k1_x0", W, np.ones((1, 1), dtype=np.float32), ["exhaustive_k1"])
        add("exhaustive_k1_x3", W, np.full((1, 1), 3.0, dtype=np.float32), ["exhaustive_k1"])
    return F


def run_context(fixtures, variant_sources: dict[str, tuple[str, dict]]):
    """Returns (rows, negative_rows)."""
    cpu = H.CpuReference()
    rows = []
    cctx = H.MetalContext()
    prod = cctx.library(H.PROD_SHADER.read_text() + "\n" + H.CAND_SHADER.read_text())
    pp: dict[str, int] = {}

    def pipe(lib, tag):
        key = (id(lib), tag)
        if key not in pp:
            pp[key] = cctx.pipeline(lib, H.KERNELS[tag][0])
        return pp[key]

    stats = cctx.buffer(16)
    diag = cctx.buffer(4 * 32 * 250000)
    for fx in fixtures:
        W, X = fx["W"], fx["X"]
        M, K = W.shape
        B = X.shape[0]
        ldy = M + fx["ldy_extra"]
        woff = 256 if fx["off"] else 0
        xoff = 512 if fx["off"] else 0
        yoff = 1024 if fx["off"] else 0
        wpad = 256 if fx["off"] else 0
        wb = cctx.buffer(wpad + M * K * 2, b"\0" * wpad + W.tobytes())
        xb = cctx.buffer(xoff + B * K * 4, b"\0" * xoff + X.tobytes())
        ylen = yoff + B * ldy * 4 + 256
        params = H.params_bytes(B, M, K, ldy)
        ref_cpu = cpu.run(W, X) if fx["cpu"] else None
        ref_py = H.py_ref(W, X) if fx["py"] else None
        rec = {"name": fx["name"], "classes": fx["classes"], "M": M, "K": K, "B": B, "ldy": ldy,
               "kernels": {}}
        ymeta = {}
        for tag in ("a6" if B < 16 else "a6b4", "a7", "a7d", "a8b2", "a9", "a8b2d"):
            entry, geo, _ = H.KERNELS[tag]
            g, th = geo(M, B)
            yb = cctx.buffer(ylen)
            yb.fill(0, 0, ylen)
            import ctypes as _ct
            _ct.memset(yb.ptr + yoff, POISON & 0xFF, B * ldy * 4 + 256)
            base = [(wb.handle, woff), (xb.handle, xoff), (yb.handle, yoff)]
            if tag.endswith("d"):
                bufs = base + [(diag.handle, 0)]
            elif tag in H.STATS_TAGS:
                bufs = base + [(stats.handle, 0)]
            else:
                bufs = base
            p = pipe(prod, tag)
            t0 = time.perf_counter()
            if tag in H.STATS_TAGS:
                stats.fill(0)
            cctx.dispatch(p, bufs, params, g, th)
            raw = yb.read(B * ldy * 4 + 256, yoff)
            y = np.frombuffer(raw[:B * ldy * 4], dtype=np.float32).reshape(B, ldy)[:, :M].copy()
            y2 = y
            if tag in ("a7", "a8b2", "a9"):
                # second execution resets its own counter origin so that the
                # recorded device counts describe one execution
                yb.fill(0, 0, ylen)
                _ct.memset(yb.ptr + yoff, POISON & 0xFF, B * ldy * 4 + 256)
                if tag in H.STATS_TAGS:
                    stats.fill(0)
                cctx.dispatch(p, bufs, params, g, th)
                y2 = np.frombuffer(yb.read(B * ldy * 4, yoff), dtype=np.float32).reshape(B, ldy)[:, :M]
            pad = raw[B * ldy * 4:]
            canary_ok = all(b == (POISON & 0xFF) for b in pad)
            # gap columns inside ldy (columns M..ldy-1) must also be untouched
            gap_bad = 0
            if fx["ldy_extra"]:
                full = np.frombuffer(raw[:B * ldy * 4], dtype=np.uint32).reshape(B, ldy)
                gaps = full[:, M:]
                gap_bad = int((gaps != np.uint32(0x5A5A5A5A)).sum())
            d = {"repeat_identical": bool(np.array_equal(y.view(np.uint32), y2.view(np.uint32))), "canary_ok": bool(canary_ok),
                 "gap_violations": gap_bad, "gpu_ms": None}
            if ref_cpu is not None:
                dc = H.diff_words(y, ref_cpu)
                d["bit_diffs_vs_cpu"] = dc["bit_diffs"]
                fin = np.isfinite(y.ravel()) & np.isfinite(ref_cpu.ravel())
                d["finite_bit_diffs_vs_cpu"] = int(
                    (y.ravel().view(np.uint32)[fin] != ref_cpu.ravel().view(np.uint32)[fin]).sum())
                nf = ~np.isfinite(ref_cpu.ravel())
                if nf.any():
                    # non-finite: count value-level differences excluding NaN payload
                    a = y.ravel().view(np.uint32)[nf] & np.uint32(0x7fc00000)
                    b = ref_cpu.ravel().view(np.uint32)[nf] & np.uint32(0x7fc00000)
                    d["nonfinite_words"] = int(nf.sum())
                    d["nonfinite_class_diffs_vs_cpu"] = int((a != b).sum())
                    d["nonfinite_payload_diffs_vs_cpu"] = int(
                        (y.ravel().view(np.uint32)[nf] != ref_cpu.ravel().view(np.uint32)[nf]).sum())
            if ref_py is not None:
                d["bit_diffs_vs_python_ref"] = H.diff_words(y, ref_py)["bit_diffs"]
            if tag in H.STATS_TAGS:
                st = np.frombuffer(stats.read(8), dtype=np.uint32)
                d["device_l2_rows"] = int(st[0]); d["device_l3_rows"] = int(st[1])
            if tag.endswith("d"):
                lv = np.frombuffer(diag.read(B * ldy * 4), dtype=np.uint32).reshape(B, ldy)[:, :M]
                d["diag_l1"] = int((lv == 0).sum()); d["diag_l2"] = int((lv == 1).sum())
                d["diag_l3"] = int(((lv == 2) | (lv == 3)).sum())
            ymeta[tag] = y
            rec["kernels"][tag] = d
        rec["a7_vs_metal_incumbent_bit_diffs"] = H.diff_words(ymeta["a7"], ymeta["a6" if B < 16 else "a6b4"])["bit_diffs"]
        rec["a8b2_vs_a7_bit_diffs"] = H.diff_words(ymeta["a8b2"], ymeta["a7"])["bit_diffs"]
        rec["a9_vs_a7_bit_diffs"] = H.diff_words(ymeta["a9"], ymeta["a7"])["bit_diffs"]
        # device counters must agree with the diagnostic per-row levels
        for pt, dt in (("a7", "a7d"), ("a8b2", "a8b2d")):
            k, kd = rec["kernels"][pt], rec["kernels"][dt]
            # stats[0] counts rows that entered L2 (= certified at L2 + reached L3),
            # stats[1] counts rows that reached the exact level L3.
            k["counters_match_diag"] = bool(
                k.get("device_l2_rows") == kd.get("diag_l2", 0) + kd.get("diag_l3", 0) and
                k.get("device_l3_rows") == kd.get("diag_l3"))
        rows.append(rec)
    # Negative controls: textual variants, detection on a reduced fixture set.
    neg = []
    subset = [fx for fx in fixtures if not fx["name"].startswith("prod_")]
    if len(subset) > 400:
        subset = subset[::max(1, len(subset) // 400)]
    for vname, (src, info) in variant_sources.items():
        vlib = cctx.library(src)
        det = {"variant": vname, "intent": info["intent"], "fixtures": 0, "detected": 0,
               "first_detection": None, "detections_by_class": {}}
        for fx in subset:
            W, X = fx["W"], fx["X"]
            M, K = W.shape
            B = X.shape[0]
            ldy = M + fx["ldy_extra"]
            wb = cctx.buffer(M * K * 2, W.tobytes())
            xb = cctx.buffer(B * K * 4, X.tobytes())
            yb = cctx.buffer(B * ldy * 4 + 256)
            import ctypes as _ct
            _ct.memset(yb.ptr, POISON & 0xFF, B * ldy * 4 + 256)
            params = H.params_bytes(B, M, K, ldy)
            entry, geo, _ = H.KERNELS["a7"]
            g, th = geo(M, B)
            p = cctx.pipeline(vlib, entry)
            try:
                cctx.dispatch(p, [(wb.handle, 0), (xb.handle, 0), (yb.handle, 0), (stats.handle, 0)],
                              params, g, th)
            except Exception as e:  # pragma: no cover
                det["error"] = str(e)[:200]
                break
            raw = yb.read(B * ldy * 4 + 256)
            y = np.frombuffer(raw[:B * ldy * 4], dtype=np.float32).reshape(B, ldy)[:, :M]
            ref = cpu.run(W, X)
            dc = H.diff_words(y, ref)
            pad = raw[B * ldy * 4:]
            canary_bad = any(b != (POISON & 0xFF) for b in pad)
            gap_bad = False
            if fx["ldy_extra"]:
                full = np.frombuffer(raw[:B * ldy * 4], dtype=np.uint32).reshape(B, ldy)
                gap_bad = bool((full[:, M:] != np.uint32(0x5A5A5A5A)).any())
            detected = dc["bit_diffs"] > 0 or canary_bad or gap_bad
            det["fixtures"] += 1
            if detected:
                det["detected"] += 1
                if det["first_detection"] is None:
                    det["first_detection"] = fx["name"]
                for c in fx["classes"]:
                    det["detections_by_class"][c] = det["detections_by_class"].get(c, 0) + 1
        det["all_detected"] = det["fixtures"] > 0 and det["detected"] >= max(1, info.get("min_detections", 1))
        neg.append(det)
    cctx.close()
    return rows, neg


CAND_TEXT = None


def variant_sources() -> dict[str, tuple[str, dict]]:
    global CAND_TEXT
    CAND_TEXT = H.CAND_SHADER.read_text()
    prod = H.PROD_SHADER.read_text() + "\n// === R003.G.2C CANDIDATES ===\n"
    V: dict[str, tuple[str, dict]] = {}

    def rep(text, old, new):
        assert old in text, old[:60]
        return text.replace(old, new)

    # NC1: conventional float32 accumulation (no certification, wrong precision).
    f0 = CAND_TEXT.index("static inline uint r2c_exact_row_s8(")
    f1 = CAND_TEXT.index("return sd_to_f32_bits(sum);\n}", f0) + len("return sd_to_f32_bits(sum);\n}")
    nc1 = CAND_TEXT[:f0] + (
        "static inline uint r2c_exact_row_s8(device const ushort *wrow, device const uint *xrow,\n"
        "                                    uint K, uint single_row, uint k_loop_end, uint lane8) {\n"
        "    float fa = 0.0f;\n"
        "    for (uint k = 0u; k < K; ++k) fa = fma(bf16_bits_to_f32((uint)wrow[k]), as_type<float>(xrow[k]), fa);\n"
        "    (void)single_row; (void)k_loop_end; (void)lane8;\n"
        "    return as_type<uint>(fa);\n"
        "}\n") + CAND_TEXT[f1:]
    V["nc1_fp32_accumulate"] = (prod + nc1, {"intent": "conventional FP32 accumulation in place of the strict tree"})

    # NC2: unsound certification (fast path always accepted).
    nc2 = rep(CAND_TEXT, "        if (fabs(res.lo) + err_bound < mid) {\n            out_bits = rbits;\n            need_fallback = 0u;\n        }\n    }\n    return need_fallback;",
              "        out_bits = rbits;\n        need_fallback = 0u;\n    }\n    return need_fallback;")
    nc2 = rep(nc2, "            if (fabs(e) + fabs(acc.l) + err_bound < mid) {\n                out_bits = rbits;\n                need_fallback = 0u;\n            }",
              "            out_bits = rbits;\n            need_fallback = 0u;")
    V["nc2_unsound_certification"] = (prod + nc2, {"intent": "certification margin removed (always accept fast path)"})

    # NC3: lost subnormal contributions / missing FTZ domain guard.
    nc3 = rep(CAND_TEXT, "bool safe = (flag == 0u) && (rexp >= 27u) && (rexp <= 247u) &&",
              "bool safe = (flag == 0u) && (rexp <= 247u) &&")
    nc3 = rep(nc3, "        if (fabs(res.lo) + err_bound < mid) {",
               "        if (fabs(res.lo) + err_bound < mid || rexp < 27u) {")
    nc3 = rep(nc3, "            if (fabs(e) + fabs(acc.l) + err_bound < mid) {",
               "            if (fabs(e) + fabs(acc.l) + err_bound < mid || rexp < 27u) {")
    V["nc3_lost_subnormals"] = (prod + nc3, {"intent": "FTZ/subnormal domain guard removed (tiny results certified)"})
    assert "rexp >= 27u" not in nc3

    # NC4: incorrect rounding order in the exact level (descending lane order).
    nc4 = rep(CAND_TEXT, "    Sd eacc = sd_zero(1u);\n    for (uint k = lane8; k < k_loop_end; k += 8u) {\n        eacc = sd_fma_fast((uint)wrow[k], xrow[k], eacc);\n    }",
              "    Sd eacc = sd_zero(1u);\n    for (int kk = (int)k_loop_end - 8 + (int)lane8; kk >= 0; kk -= 8) {\n        eacc = sd_fma_fast((uint)wrow[kk], xrow[kk], eacc);\n    }\n    (void)0;")
    V["nc4_wrong_rounding_order"] = (prod + nc4, {"intent": "exact level accumulates each lane in descending k"})

    # NC5: incorrect signed-zero treatment (zero results forced to -0).
    nc5 = rep(CAND_TEXT, "    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;\n}\n\n// Diagnostic twin",
              "    if (lane8 == 0u) {\n        if ((ob0 & 0x7fffffffu) == 0u) ob0 = 0x80000000u;\n        output_bits[(ulong)b * p.ldy + row] = ob0;\n    }\n}\n\n// Diagnostic twin")
    V["nc5_signed_zero"] = (prod + nc5, {"intent": "zero results forced to -0.0"})

    # NC6: out-of-bounds write one row past M (inside ldy padding).
    nc6 = rep(CAND_TEXT, "    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;\n}\n\n// Diagnostic twin",
              "    if (lane8 == 0u) {\n        output_bits[(ulong)b * p.ldy + row] = ob0;\n        if (row + 1u == p.rows) output_bits[(ulong)b * p.ldy + row + 1u] = ob0;\n    }\n}\n\n// Diagnostic twin")
    V["nc6_out_of_bounds_write"] = (prod + nc6, {"intent": "writes one element past the M rows (ldy gap / tail canary)"})
    return V


def summarize(rows, neg) -> dict:
    def allk(row, fn):
        return all(fn(k, v) for k, v in row["kernels"].items())
    finite_rows = [r for r in rows if "bit_diffs_vs_cpu" in r["kernels"]["a7"]]
    a7 = [r["kernels"]["a7"] for r in rows]
    n_cpu = sum(int(v.get("finite_bit_diffs_vs_cpu", 0)) for v in a7)
    n_cpu_all = sum(int(v.get("bit_diffs_vs_cpu", 0)) for v in a7)
    n_py = sum(int(v.get("bit_diffs_vs_python_ref", 0)) for v in a7)
    nonfin_rows = [r for r in rows if r["kernels"]["a7"].get("nonfinite_words")]
    nf_class = sum(r["kernels"]["a7"].get("nonfinite_class_diffs_vs_cpu", 0) for r in nonfin_rows)
    nf_payload = sum(r["kernels"]["a7"].get("nonfinite_payload_diffs_vs_cpu", 0) for r in nonfin_rows)
    summary = {
        "fixtures": len(rows),
        "fixtures_by_class": {},
        "a7_outputs_compared_vs_cpu": sum(r["M"] * r["B"] for r in finite_rows),
        "a7_finite_bit_diffs_vs_cpu": n_cpu,
        "a7_all_bit_diffs_vs_cpu_including_nan_payloads": n_cpu_all,
        "a7_bit_diffs_vs_python_ref": n_py,
        "a7_vs_metal_incumbent_bit_diffs": sum(r["a7_vs_metal_incumbent_bit_diffs"] for r in rows),
        "a8b2_vs_a7_bit_diffs": sum(r["a8b2_vs_a7_bit_diffs"] for r in rows),
        "a9_vs_a7_bit_diffs": sum(r["a9_vs_a7_bit_diffs"] for r in rows),
        "nonfinite_fixtures": len(nonfin_rows),
        "nonfinite_words": sum(r["kernels"]["a7"]["nonfinite_words"] for r in nonfin_rows),
        "nonfinite_class_diffs_vs_cpu": nf_class,
        "nonfinite_payload_diffs_vs_cpu": nf_payload,
        "canary_violations": sum(int(not v["canary_ok"]) + int(v["gap_violations"] > 0) for r in rows for v in r["kernels"].values()),
        "repeat_mismatches": sum(int(not v["repeat_identical"]) for r in rows for v in r["kernels"].values()),
        "counter_diag_mismatches": sum(int(not v.get("counters_match_diag", True)) for r in rows for v in r["kernels"].values()),
        "device_l2_rows_total": sum(r["kernels"]["a7"].get("device_l2_rows", 0) for r in rows),
        "device_l3_rows_total": sum(r["kernels"]["a7"].get("device_l3_rows", 0) for r in rows),
        "negative_controls": neg,
        "negative_controls_all_detected": all(n.get("all_detected") for n in neg),
    }
    for r in rows:
        for c in r["classes"]:
            summary["fixtures_by_class"][c] = summary["fixtures_by_class"].get(c, 0) + 1
    summary["pass"] = bool(
        n_cpu == 0 and n_py == 0 and summary["a7_vs_metal_incumbent_bit_diffs"] == 0 and
        summary["a8b2_vs_a7_bit_diffs"] == 0 and summary["a9_vs_a7_bit_diffs"] == 0 and
        nf_class == 0 and summary["canary_violations"] == 0 and summary["repeat_mismatches"] == 0 and
        summary["counter_diag_mismatches"] == 0 and summary["negative_controls_all_detected"])
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "evidence/kernel-qualification.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="reduced durable-regression fixture set")
    ap.add_argument("--no-negatives", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    t27 = {t.name: t for t in parse_gguf_independent(H.MODEL_27B).tensors}
    fixtures = build_fixtures(t27, H.MODEL_27B, a.quick, a.tiny)
    srcs = {} if a.no_negatives else variant_sources()
    rows, neg = run_context(fixtures, srcs)
    doc = {"description": "R003.G.2C strict BF16 kernel qualification (a7 production entry / a8b2 / a9 vs CPU incumbent, "
                          "Metal incumbent and independent Python reference; negative controls)",
           "host": host_conditions.snapshot(), "summary": summarize(rows, neg), "rows": rows,
           "wall_s": round(time.time() - t0, 1)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    s = doc["summary"]
    print(json.dumps({k: v for k, v in s.items() if k != "negative_controls" and k != "fixtures_by_class"}, indent=1))
    for n in neg:
        print(f"  NC {n['variant']}: detected {n['detected']}/{n['fixtures']} first={n['first_detection']} "
              f"classes={n['detections_by_class']}")
    print(f"wall {doc['wall_s']}s  wrote {out}")
    return 0 if s["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
