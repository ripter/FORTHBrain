#!/usr/bin/env python3
"""Independent High-Precision Mathematical Oracle for Experiment R001.1.

Computes exact ground truth using Python `fractions.Fraction` (exact rational
arithmetic over IEEE binary16/bfloat16/binary32 values) and 60-digit
`decimal.Decimal` (~200 bits) for transcendentals, completely independent of
NumPy, FORTHBrain, and GGML.

Explicitly separates:
  Regime A: Ideal mathematical operation on original FP32 activations & decoded weights.
  Regime B: Ideal mathematical operation on already-quantized activations & weights.
  Regime C: Each actual implementation (FORTHBrain modes & pinned GGML) on identical inputs.
  Regime D: Accumulated effects across composed multi-operation pipelines.
"""
from __future__ import annotations

import decimal
from decimal import Decimal
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # noqa: E402

DEC_CTX = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN)

GGML_HARNESS = REPO_ROOT / "build" / "r001_1" / "ggml_ops_harness"
FORTH_HARNESS = Path(__file__).resolve().parent / "forth_ops_harness.fs"
MAIN_BUILD = Path("/Users/<user>/dev/FORTHBrain/build")
MODEL_27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")


# ---------------------------------------------------------------------------
# Exact IEEE bit / rational / 60-digit Decimal conversions
# ---------------------------------------------------------------------------

def f32_bytes_to_list(b: bytes) -> List[float]:
    n = len(b) // 4
    return list(struct.unpack(f"<{n}f", b))


def list_to_f32_bytes(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *[float(v) for v in vals])


def f32_to_frac(x: float) -> Fraction:
    # Pack/unpack through binary32 to guarantee exact binary32 value.
    x32 = struct.unpack("<f", struct.pack("<f", float(x)))[0]
    return Fraction(x32)


def f32_to_dec(x: float) -> Decimal:
    fr = f32_to_frac(x)
    return DEC_CTX.divide(Decimal(fr.numerator), Decimal(fr.denominator))


def f16_u16_to_frac(u: int) -> Fraction:
    sign = -1 if (u >> 15) & 1 else 1
    exp = (u >> 10) & 0x1F
    mant = u & 0x3FF
    if exp == 0:
        if mant == 0:
            return Fraction(0)
        return Fraction(sign * mant, 1 << 24)
    if exp == 31:
        raise ValueError(f"Non-finite f16 bits: 0x{u:04x}")
    sig = (1 << 10) | mant
    shift = exp - 25
    if shift >= 0:
        return Fraction(sign * (sig << shift), 1)
    return Fraction(sign * sig, 1 << (-shift))


def bf16_u16_to_frac(u: int) -> Fraction:
    bits32 = (u & 0xFFFF) << 16
    val = struct.unpack("<f", struct.pack("<I", bits32))[0]
    return Fraction(val)


def f32_to_bf16_u16_rne(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        return (bits >> 16) | 0x0040
    rounding = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16) & 0xFFFF


def frac_to_f16_u16_rne(fr: Fraction) -> int:
    # Exact round-to-nearest-even of a rational number to IEEE binary16.
    if fr == 0:
        return 0
    sign = 0x8000 if fr < 0 else 0
    a = abs(fr)
    # Find floor(log2(a))
    # a = p / q
    p, q = a.numerator, a.denominator
    e = p.bit_length() - q.bit_length()
    if (p << max(0, -e)) < (q << max(0, e)):
        e -= 1
    if e >= 16:
        return sign | 0x7C00
    if e < -14:
        # Subnormal: value = k * 2^-24
        scaled = a * (1 << 24)
        k = int(round(scaled))  # Python 3 round(Fraction) is exact round-half-to-even!
        if k >= 1024:
            return sign | (1 << 10)
        return sign | k
    # Normal: value = (1024 + m) * 2^(e - 10)
    shift = 10 - e
    scaled = a * (1 << shift) if shift >= 0 else a / (1 << (-shift))
    sig = int(round(scaled))  # exact round-half-to-even on Fraction
    if sig >= 2048:
        sig >>= 1
        e += 1
        if e >= 16:
            return sign | 0x7C00
    return sign | ((e + 15) << 10) | (sig - 1024)


def frac_to_f32_rne(fr: Fraction) -> float:
    if fr == 0:
        return 0.0
    sign = -1.0 if fr < 0 else 1.0
    a = abs(fr)
    p, q = a.numerator, a.denominator
    e = p.bit_length() - q.bit_length()
    if (p << max(0, -e)) < (q << max(0, e)):
        e -= 1
    if e >= 128:
        return math.copysign(math.inf, sign)
    if e < -126:
        scaled = a * (1 << 149)
        k = int(round(scaled))
        bits = (0x80000000 if sign < 0 else 0) | k
        return struct.unpack("<f", struct.pack("<I", bits))[0]
    shift = 23 - e
    scaled = a * (1 << shift) if shift >= 0 else a / (1 << (-shift))
    sig = int(round(scaled))
    if sig >= (1 << 24):
        sig >>= 1
        e += 1
        if e >= 128:
            return math.copysign(math.inf, sign)
    bits = (0x80000000 if sign < 0 else 0) | ((e + 127) << 23) | (sig - (1 << 23))
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def dec_to_f32_rne(d: Decimal) -> float:
    return frac_to_f32_rne(Fraction(d))


def f32_ulp_diff(a: float, b: float) -> int:
    ia = struct.unpack("<I", struct.pack("<f", float(a)))[0]
    ib = struct.unpack("<I", struct.pack("<f", float(b)))[0]
    def ordered(u: int) -> int:
        if u & 0x80000000:
            return 0x80000000 - (u & 0x7FFFFFFF)
        return u + 0x80000000
    return abs(ordered(ia) - ordered(ib))


# ---------------------------------------------------------------------------
# Independent Mathematical Oracles (Exact Fraction / 60-digit Decimal)
# ---------------------------------------------------------------------------

def oracle_rmsnorm_exact(x_f32: Sequence[float], w_f32: Sequence[float], eps_f32: float) -> List[Decimal]:
    n = len(x_f32)
    xd = [f32_to_dec(v) for v in x_f32]
    wd = [f32_to_dec(v) for v in w_f32]
    eps = f32_to_dec(eps_f32)
    s2 = Decimal(0)
    for v in xd:
        s2 = DEC_CTX.add(s2, DEC_CTX.multiply(v, v))
    mean = DEC_CTX.divide(s2, Decimal(n))
    denom = DEC_CTX.sqrt(DEC_CTX.add(mean, eps))
    inv = DEC_CTX.divide(Decimal(1), denom)
    return [DEC_CTX.multiply(DEC_CTX.multiply(xd[i], inv), wd[i]) for i in range(n)]


def oracle_q8_0_quantize_exact_scale(x_f32: Sequence[float]) -> bytes:
    """Mathematically self-consistent Q8_0 quantizer (Regime B2):
    computes stored scale d_h = fp16_rne(amax / 127), then quantizes
    qs[j] = clamp(rne(x[j] / d_h), -127, 127) using the EXACT stored fp16 scale!
    """
    n = len(x_f32)
    assert n % 32 == 0
    out = bytearray()
    for b in range(n // 32):
        blk = [f32_to_frac(v) for v in x_f32[b * 32:(b + 1) * 32]]
        amax = max(abs(v) for v in blk)
        d_ideal = amax / 127
        d_u16 = frac_to_f16_u16_rne(d_ideal)
        d_stored = f16_u16_to_frac(d_u16)
        out.extend(struct.pack("<H", d_u16))
        if d_stored == 0:
            out.extend(bytes(32))
        else:
            for v in blk:
                q = int(round(v / d_stored))
                q = max(-127, min(127, q))
                out.append(q & 0xFF)
    return bytes(out)


def oracle_q8_0_dequant_frac(q8_bytes: bytes) -> List[Fraction]:
    nb = len(q8_bytes) // 34
    out: List[Fraction] = []
    for b in range(nb):
        off = b * 34
        d_u16 = struct.unpack_from("<H", q8_bytes, off)[0]
        d = f16_u16_to_frac(d_u16)
        qs = struct.unpack_from("<32b", q8_bytes, off + 2)
        for q in qs:
            out.append(d * q)
    return out


def oracle_gemv_q8_regime_a(W_q8: bytes, x_f32: Sequence[float], M: int, K: int) -> List[Fraction]:
    """Regime A: Exact rational dot product of dequantized W_q8 with original FP32 x."""
    nb = K // 32
    row_bytes = nb * 34
    xf = [f32_to_frac(v) for v in x_f32]
    res: List[Fraction] = []
    for r in range(M):
        base = r * row_bytes
        acc = Fraction(0)
        for b in range(nb):
            off = base + b * 34
            dw = f16_u16_to_frac(struct.unpack_from("<H", W_q8, off)[0])
            qs = struct.unpack_from("<32b", W_q8, off + 2)
            blk_sum = Fraction(0)
            k0 = b * 32
            for j in range(32):
                if qs[j]:
                    blk_sum += qs[j] * xf[k0 + j]
            acc += dw * blk_sum
        res.append(acc)
    return res


def oracle_gemv_q8_regime_b(W_q8: bytes, x_q8: bytes, M: int, K: int) -> List[Fraction]:
    """Regime B: Exact rational dot product on already-quantized Q8_0 (W_q8, x_q8)."""
    nb = K // 32
    row_bytes = nb * 34
    xd = [f16_u16_to_frac(struct.unpack_from("<H", x_q8, b * 34)[0]) for b in range(nb)]
    xq = [struct.unpack_from("<32b", x_q8, b * 34 + 2) for b in range(nb)]
    res: List[Fraction] = []
    for r in range(M):
        base = r * row_bytes
        acc = Fraction(0)
        for b in range(nb):
            off = base + b * 34
            dw = f16_u16_to_frac(struct.unpack_from("<H", W_q8, off)[0])
            wq = struct.unpack_from("<32b", W_q8, off + 2)
            idot = 0
            xqb = xq[b]
            for j in range(32):
                idot += wq[j] * xqb[j]
            if idot:
                acc += dw * xd[b] * idot
        res.append(acc)
    return res


def oracle_gemv_bf16_exact(W_bf16: bytes, x_f32: Sequence[float], M: int, K: int, round_x_bf16: bool) -> List[Fraction]:
    """Regime A (round_x_bf16=False) and Regime B (round_x_bf16=True) exact rational BF16 GEMV."""
    if round_x_bf16:
        xf = [bf16_u16_to_frac(f32_to_bf16_u16_rne(v)) for v in x_f32]
    else:
        xf = [f32_to_frac(v) for v in x_f32]
    row_bytes = K * 2
    res: List[Fraction] = []
    for r in range(M):
        ws = struct.unpack_from(f"<{K}H", W_bf16, r * row_bytes)
        acc = Fraction(0)
        for j in range(K):
            if ws[j] & 0x7FFF:
                acc += bf16_u16_to_frac(ws[j]) * xf[j]
        res.append(acc)
    return res


def oracle_deltanet_exact(
    state_in: Sequence[float],
    q: Sequence[float],
    k: Sequence[float],
    v: Sequence[float],
    g: Sequence[float],
    beta: Sequence[float],
    n_v: int,
    n_k: int,
    s_k: int,
    heads: Sequence[int] | None = None,
) -> Tuple[Dict[int, List[Decimal]], Dict[int, List[Decimal]]]:
    """60-digit Decimal exact DeltaNet update for selected value heads."""
    if heads is None:
        heads = list(range(n_v))
    scale = DEC_CTX.divide(Decimal(1), DEC_CTX.sqrt(Decimal(s_k)))
    outs: Dict[int, List[Decimal]] = {}
    states: Dict[int, List[Decimal]] = {}
    for h in heads:
        hk = h % n_k
        decay = DEC_CTX.exp(f32_to_dec(g[h]))
        bh = f32_to_dec(beta[h])
        qh = [f32_to_dec(q[hk * s_k + i]) for i in range(s_k)]
        kh = [f32_to_dec(k[hk * s_k + i]) for i in range(s_k)]
        vh = [f32_to_dec(v[h * s_k + j]) for j in range(s_k)]
        st_off = h * s_k * s_k
        M = [DEC_CTX.multiply(f32_to_dec(state_in[st_off + idx]), decay) for idx in range(s_k * s_k)]
        # Prediction + delta
        delta = [Decimal(0)] * s_k
        for j in range(s_k):
            row_off = j * s_k
            s = Decimal(0)
            for i in range(s_k):
                s = DEC_CTX.add(s, DEC_CTX.multiply(M[row_off + i], kh[i]))
            delta[j] = DEC_CTX.multiply(DEC_CTX.subtract(vh[j], s), bh)
        # Rank-1 update
        for j in range(s_k):
            row_off = j * s_k
            dj = delta[j]
            for i in range(s_k):
                M[row_off + i] = DEC_CTX.add(M[row_off + i], DEC_CTX.multiply(dj, kh[i]))
        # Output
        oh = [Decimal(0)] * s_k
        for j in range(s_k):
            row_off = j * s_k
            s = Decimal(0)
            for i in range(s_k):
                s = DEC_CTX.add(s, DEC_CTX.multiply(M[row_off + i], qh[i]))
            oh[j] = DEC_CTX.multiply(s, scale)
        outs[h] = oh
        states[h] = M
    return outs, states


def oracle_silu_dec(x: Decimal) -> Decimal:
    return DEC_CTX.divide(x, DEC_CTX.add(Decimal(1), DEC_CTX.exp(DEC_CTX.minus(x))))


def oracle_gated_norm_exact(
    o: Sequence[float],
    w: Sequence[float],
    z: Sequence[float],
    n_v: int,
    s_k: int,
    eps: float,
) -> List[Decimal]:
    out: List[Decimal] = []
    for h in range(n_v):
        oh = o[h * s_k:(h + 1) * s_k]
        zh = z[h * s_k:(h + 1) * s_k]
        normed = oracle_rmsnorm_exact(oh, w, eps)
        for j in range(s_k):
            sg = oracle_silu_dec(f32_to_dec(zh[j]))
            out.append(DEC_CTX.multiply(normed[j], sg))
    return out


def oracle_swiglu_exact(gate: Sequence[float], up: Sequence[float]) -> List[Decimal]:
    return [
        DEC_CTX.multiply(oracle_silu_dec(f32_to_dec(g)), f32_to_dec(u))
        for g, u in zip(gate, up)
    ]


def oracle_dot_exact(x: Sequence[float], y: Sequence[float]) -> Fraction:
    acc = Fraction(0)
    for a, b in zip(x, y):
        acc += f32_to_frac(a) * f32_to_frac(b)
    return acc


# ---------------------------------------------------------------------------
# Error metrics against exact rational/Decimal oracle and against FP32 ref
# ---------------------------------------------------------------------------

def metrics_vs_exact(cand_f32: Sequence[float], exact_vals: Sequence[Fraction | Decimal]) -> Dict[str, Any]:
    n = len(cand_f32)
    assert n == len(exact_vals)
    diffs: List[float] = []
    exact_sq = 0.0
    diff_sq = 0.0
    ulps: List[int] = []
    exact_rne_matches = 0
    for c, ex in zip(cand_f32, exact_vals):
        if isinstance(ex, Fraction):
            cf = f32_to_frac(c)
            d = float(abs(cf - ex))
            ex_f = float(ex)
            ex_rne = frac_to_f32_rne(ex)
        else:
            cd = f32_to_dec(c)
            d = float(abs(DEC_CTX.subtract(cd, ex)))
            ex_f = float(ex)
            ex_rne = dec_to_f32_rne(ex)
        diffs.append(d)
        diff_sq += d * d
        exact_sq += ex_f * ex_f
        u = f32_ulp_diff(c, ex_rne)
        ulps.append(u)
        if u == 0:
            exact_rne_matches += 1
    max_abs = max(diffs) if diffs else 0.0
    mae = sum(diffs) / n if n else 0.0
    rmse = math.sqrt(diff_sq / n) if n else 0.0
    norm_l2 = math.sqrt(diff_sq) / math.sqrt(exact_sq) if exact_sq > 0 else 0.0
    return {
        "n": n,
        "max_abs": max_abs,
        "mae": mae,
        "rmse": rmse,
        "normalized_l2": norm_l2,
        "max_ulp_vs_exact_rne_f32": max(ulps) if ulps else 0,
        "mean_ulp_vs_exact_rne_f32": (sum(ulps) / n) if n else 0.0,
        "exact_rne_f32_match_count": exact_rne_matches,
        "exact_rne_f32_match_rate": exact_rne_matches / n if n else 1.0,
    }


def metrics_f32_pair(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    n = len(a)
    assert n == len(b)
    ba = list_to_f32_bytes(a)
    bb = list_to_f32_bytes(b)
    byte_eq = (ba == bb)
    diffs = [abs(float(x) - float(y)) for x, y in zip(a, b)]
    ulps = [f32_ulp_diff(x, y) for x, y in zip(a, b)]
    sq_d = sum(d * d for d in diffs)
    sq_b = sum(float(y) * float(y) for y in b)
    return {
        "byte_identical": byte_eq,
        "max_abs": max(diffs) if diffs else 0.0,
        "rmse": math.sqrt(sq_d / n) if n else 0.0,
        "normalized_l2": math.sqrt(sq_d) / math.sqrt(sq_b) if sq_b > 0 else 0.0,
        "max_ulp": max(ulps) if ulps else 0,
        "nonzero_diffs": sum(1 for d in diffs if d > 0.0),
    }


# ---------------------------------------------------------------------------
# Subprocess runners for Pinned GGML and FORTHBrain
# ---------------------------------------------------------------------------

def run_ggml(args: List[str]) -> None:
    subprocess.run([str(GGML_HARNESS)] + args, check=True)


def run_forth(env_extra: Dict[str, str], load_native: bool = False) -> None:
    env = os.environ.copy()
    env["FORTHBRAIN_LIBDIR"] = str(REPO_ROOT / "build")
    env["XDG_CACHE_HOME"] = str(REPO_ROOT / "build" / "gforth-cache-r001")
    if load_native:
        env["FORTHBRAIN_LOAD_NATIVE"] = "1"
    else:
        env.pop("FORTHBRAIN_LOAD_NATIVE", None)
    env.update(env_extra)
    subprocess.run(["gforth", str(FORTH_HARNESS)], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


# ---------------------------------------------------------------------------
# Real GGUF tensor slice helper
# ---------------------------------------------------------------------------

class GgufReader:
    def __init__(self, path: Path):
        self.path = path
        self.info = parse_gguf_independent(path)
        self.by_name = {t.name: t for t in self.info.tensors}

    def read_tensor_bytes(self, name: str, byte_offset: int = 0, nbytes: int | None = None) -> bytes:
        t = self.by_name[name]
        if nbytes is None:
            nbytes = t.nbytes - byte_offset
        with open(self.path, "rb") as f:
            f.seek(t.file_offset + byte_offset)
            return f.read(nbytes)


# ---------------------------------------------------------------------------
# Main R001.1 evaluation suite
# ---------------------------------------------------------------------------

def main() -> None:
    out_path = Path(__file__).resolve().parent / "r001_1_results.json"
    rng = random.Random(20261203)
    gguf27 = GgufReader(MODEL_27B)
    cap27 = MAIN_BUILD / "009i2a" / "cap"
    results: Dict[str, Any] = {
        "experiment": "R001.1",
        "oracle_precision": "exact Fraction for linear ops; 60-digit Decimal (~200-bit) for transcendentals",
        "operations": {},
    }

    with tempfile.TemporaryDirectory(prefix="r001_1_") as td:
        tmp = Path(td)

        # ===================================================================
        # 1. RMSNorm (Synthetic + Real 27B attn_norm & small-norm ssm_norm)
        # ===================================================================
        print("[1/9] RMSNorm...")
        rmsnorm_res: Dict[str, Any] = {}
        # 1a. Synthetic cancellation + mixed dynamic range (n=128)
        x_syn = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 2.5)))[0] for _ in range(128)]
        w_syn = [struct.unpack("<f", struct.pack("<f", 1.0 + rng.gauss(0.0, 0.3)))[0] for _ in range(128)]
        # 1b. Real 27B Layer 30 token 5 l_out-29 (n=5120)
        x_l30 = f32_bytes_to_list((cap27 / "t5" / "l_out-29.bin").read_bytes())
        w_l30 = f32_bytes_to_list(gguf27.read_tensor_bytes("blk.30.attn_norm.weight"))
        # 1c. Real 27B Layer 30 token 4 ssm_norm head 4 (n=128, small-norm ~1e-3)
        attn_l30_t4 = f32_bytes_to_list((MAIN_BUILD / "009i2a2" / "col_dump_ggml_norm_and_q8_l30" / "attn-4.bin").read_bytes())
        x_ssm_h4 = attn_l30_t4[4 * 128:5 * 128]
        w_ssm_l30 = f32_bytes_to_list(gguf27.read_tensor_bytes("blk.30.ssm_norm.weight"))
        eps = 1e-6

        for label, xv, wv in [
            ("synthetic_n128", x_syn, w_syn),
            ("real_27b_l30_t5_attn_norm_n5120", x_l30, w_l30),
            ("real_27b_l30_t4_ssm_norm_h4_n128", x_ssm_h4, w_ssm_l30),
        ]:
            n = len(xv)
            fx, fw = tmp / f"rms_{label}_x.f32", tmp / f"rms_{label}_w.f32"
            fx.write_bytes(list_to_f32_bytes(xv))
            fw.write_bytes(list_to_f32_bytes(wv))
            exact = oracle_rmsnorm_exact(xv, wv, eps)

            f_fb_def = tmp / f"rms_{label}_fb_def.f32"
            f_fb_ggml = tmp / f"rms_{label}_fb_ggml.f32"
            f_ggml_fused = tmp / f"rms_{label}_ggml_fused.f32"
            f_ggml_unfused = tmp / f"rms_{label}_ggml_unfused.f32"

            run_forth({"R001_OP": "rmsnorm", "R001_MODE": "default", "R001_X": str(fx), "R001_W": str(fw), "R001_N": str(n), "R001_EPS": "1e-6", "R001_OUT": str(f_fb_def)})
            run_forth({"R001_OP": "rmsnorm", "R001_MODE": "ggml", "R001_X": str(fx), "R001_W": str(fw), "R001_N": str(n), "R001_EPS": "1e-6", "R001_OUT": str(f_fb_ggml)})
            run_ggml(["rmsnorm", str(fx), str(fw), str(f_ggml_fused), str(n), "1e-6", "1"])
            run_ggml(["rmsnorm", str(fx), str(fw), str(f_ggml_unfused), str(n), "1e-6", "0"])

            y_fb_def = f32_bytes_to_list(f_fb_def.read_bytes())
            y_fb_ggml = f32_bytes_to_list(f_fb_ggml.read_bytes())
            y_ggml_f = f32_bytes_to_list(f_ggml_fused.read_bytes())
            y_ggml_u = f32_bytes_to_list(f_ggml_unfused.read_bytes())

            rmsnorm_res[label] = {
                "vs_exact_oracle": {
                    "forth_rms_norm_f32": metrics_vs_exact(y_fb_def, exact),
                    "forth_rms_norm_f32_ggml": metrics_vs_exact(y_fb_ggml, exact),
                    "ggml_fused": metrics_vs_exact(y_ggml_f, exact),
                    "ggml_unfused": metrics_vs_exact(y_ggml_u, exact),
                },
                "vs_pinned_ggml_fused": {
                    "forth_rms_norm_f32": metrics_f32_pair(y_fb_def, y_ggml_f),
                    "forth_rms_norm_f32_ggml": metrics_f32_pair(y_fb_ggml, y_ggml_f),
                    "ggml_unfused": metrics_f32_pair(y_ggml_u, y_ggml_f),
                },
            }
        results["operations"]["rmsnorm"] = rmsnorm_res

        # ===================================================================
        # 2. Q8_0 Activation Quantization
        # ===================================================================
        print("[2/9] Q8_0 activation quantization...")
        q8_res: Dict[str, Any] = {}
        x_q8_syn = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.5)))[0] for _ in range(512)]
        x_l30_t5_norm = f32_bytes_to_list((cap27 / "t5" / "attn_norm-30.bin").read_bytes())
        x_l30_t4_gated = f32_bytes_to_list((cap27 / "t4" / "final_output-30.bin").read_bytes())
        x_l62_t7_gated = f32_bytes_to_list((cap27 / "t7" / "final_output-62.bin").read_bytes())

        for label, xv in [
            ("synthetic_n512", x_q8_syn),
            ("real_27b_l30_t5_attn_norm_n5120", x_l30_t5_norm),
            ("real_27b_l30_t4_gated_n6144", x_l30_t4_gated),
            ("real_27b_l62_t7_gated_n6144", x_l62_t7_gated),
        ]:
            n = len(xv)
            fx = tmp / f"q8_{label}_x.f32"
            fx.write_bytes(list_to_f32_bytes(xv))
            fq_fb_sc = tmp / f"q8_{label}_fb_sc.q8"
            fq_fb_ne = tmp / f"q8_{label}_fb_ne.q8"
            fq_ggml = tmp / f"q8_{label}_ggml.q8"

            run_forth({"R001_OP": "quant_q8", "R001_MODE": "scalar", "R001_X": str(fx), "R001_N": str(n), "R001_OUT": str(fq_fb_sc)})
            run_forth({"R001_OP": "quant_q8", "R001_MODE": "neon", "R001_X": str(fx), "R001_N": str(n), "R001_OUT": str(fq_fb_ne)}, load_native=True)
            run_ggml(["quant_q8_0", str(fx), str(fq_ggml), str(n)])

            b_sc = fq_fb_sc.read_bytes()
            b_ne = fq_fb_ne.read_bytes()
            b_gg = fq_ggml.read_bytes()
            b_b2 = oracle_q8_0_quantize_exact_scale(xv)

            exact_x = [f32_to_frac(v) for v in xv]
            def dequant_err(qb: bytes) -> Dict[str, Any]:
                dq = oracle_q8_0_dequant_frac(qb)
                diffs = [float(abs(a - b)) for a, b in zip(dq, exact_x)]
                sq_d = sum(d * d for d in diffs)
                sq_x = sum(float(v) * float(v) for v in xv)
                return {
                    "max_abs": max(diffs),
                    "mae": sum(diffs) / n,
                    "rmse": math.sqrt(sq_d / n),
                    "normalized_l2": math.sqrt(sq_d) / math.sqrt(sq_x) if sq_x > 0 else 0.0,
                }

            # Count lane differences between GGML and Oracle B2
            nb = n // 32
            b2_lane_diffs = 0
            b2_scale_diffs = 0
            for blk in range(nb):
                off = blk * 34
                if b_gg[off:off + 2] != b_b2[off:off + 2]:
                    b2_scale_diffs += 1
                for j in range(32):
                    if b_gg[off + 2 + j] != b_b2[off + 2 + j]:
                        b2_lane_diffs += 1

            q8_res[label] = {
                "byte_identical_forth_scalar_vs_ggml": b_sc == b_gg,
                "byte_identical_forth_neon_vs_ggml": b_ne == b_gg,
                "reconstruction_error_vs_original_f32_regime_a": {
                    "ggml_and_forth_standard": dequant_err(b_gg),
                    "oracle_b2_exact_stored_scale": dequant_err(b_b2),
                },
                "oracle_b2_vs_ggml": {
                    "scale_diffs": b2_scale_diffs,
                    "lane_diffs": b2_lane_diffs,
                    "lane_diff_fraction": b2_lane_diffs / n,
                },
            }
        results["operations"]["quantize_q8_0"] = q8_res

        # ===================================================================
        # 3. Q8_0 GEMV (Regimes A, B, C)
        # ===================================================================
        print("[3/9] Q8_0 GEMV (Regimes A, B, C)...")
        q8_gemv_res: Dict[str, Any] = {}
        # Real 27B blk.30.ssm_out.weight: [5120 x 6144] Q8_0, take first 128 rows
        M_q8, K_q8 = 128, 6144
        row_bytes_q8 = (K_q8 // 32) * 34
        W_l30_out = gguf27.read_tensor_bytes("blk.30.ssm_out.weight", 0, M_q8 * row_bytes_q8)
        x_l30_gated = x_l30_t4_gated

        # Synthetic Q8_0 [64 x 512]
        M_sq, K_sq = 64, 512
        x_sq = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(K_sq)]
        W_sq_f32 = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 0.25)))[0] for _ in range(M_sq * K_sq)]
        W_sq_q8 = bytearray()
        for r in range(M_sq):
            W_sq_q8.extend(oracle_q8_0_quantize_exact_scale(W_sq_f32[r * K_sq:(r + 1) * K_sq]))

        for label, Wb, xv, M, K in [
            ("synthetic_64x512", bytes(W_sq_q8), x_sq, M_sq, K_sq),
            ("real_27b_l30_ssm_out_128x6144_t4", W_l30_out, x_l30_gated, M_q8, K_q8),
        ]:
            fw = tmp / f"gq8_{label}_W.q8"
            fx = tmp / f"gq8_{label}_x.f32"
            fxq = tmp / f"gq8_{label}_x.q8"
            fw.write_bytes(Wb)
            fx.write_bytes(list_to_f32_bytes(xv))
            run_ggml(["quant_q8_0", str(fx), str(fxq), str(K)])
            xq_ggml = fxq.read_bytes()
            xq_b2 = oracle_q8_0_quantize_exact_scale(xv)

            exact_A = oracle_gemv_q8_regime_a(Wb, xv, M, K)
            exact_B = oracle_gemv_q8_regime_b(Wb, xq_ggml, M, K)
            exact_B2 = oracle_gemv_q8_regime_b(Wb, xq_b2, M, K)

            fo_fb_sc = tmp / f"gq8_{label}_fb_sc.f32"
            fo_fb_gg = tmp / f"gq8_{label}_fb_gg.f32"
            fo_fb_f2 = tmp / f"gq8_{label}_fb_f2.f32"
            fo_gg_unrep = tmp / f"gq8_{label}_gg_unrep.f32"
            fo_gg_rep = tmp / f"gq8_{label}_gg_rep.f32"

            run_forth({"R001_OP": "gemv_q8", "R001_MODE": "scalar", "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_fb_sc)})
            run_forth({"R001_OP": "gemv_q8", "R001_MODE": "ggml",   "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_fb_gg)})
            run_forth({"R001_OP": "gemv_q8", "R001_MODE": "fused2", "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_fb_f2)}, load_native=True)
            run_ggml(["gemv_q8_0", str(fw), str(fx), str(fo_gg_unrep), str(M), str(K), "0"])
            run_ggml(["gemv_q8_0", str(fw), str(fx), str(fo_gg_rep),   str(M), str(K), "1"])

            y_fb_sc = f32_bytes_to_list(fo_fb_sc.read_bytes())
            y_fb_gg = f32_bytes_to_list(fo_fb_gg.read_bytes())
            y_fb_f2 = f32_bytes_to_list(fo_fb_f2.read_bytes())
            y_gg_u = f32_bytes_to_list(fo_gg_unrep.read_bytes())
            y_gg_r = f32_bytes_to_list(fo_gg_rep.read_bytes())
            y_b2_f32 = [frac_to_f32_rne(v) for v in exact_B2]

            q8_gemv_res[label] = {
                "regime_A_vs_exact_unquantized_x": {
                    "ideal_quantized_standard_B": metrics_vs_exact([frac_to_f32_rne(v) for v in exact_B], exact_A),
                    "ideal_quantized_exact_scale_B2": metrics_vs_exact(y_b2_f32, exact_A),
                    "forth_scalar_fp64": metrics_vs_exact(y_fb_sc, exact_A),
                    "forth_ggml_fp32": metrics_vs_exact(y_fb_gg, exact_A),
                    "forth_native_fused2": metrics_vs_exact(y_fb_f2, exact_A),
                    "ggml_unrepacked": metrics_vs_exact(y_gg_u, exact_A),
                    "ggml_repacked_4x8": metrics_vs_exact(y_gg_r, exact_A),
                },
                "regime_B_vs_exact_quantized_dot": {
                    "forth_scalar_fp64": metrics_vs_exact(y_fb_sc, exact_B),
                    "forth_ggml_fp32": metrics_vs_exact(y_fb_gg, exact_B),
                    "forth_native_fused2": metrics_vs_exact(y_fb_f2, exact_B),
                    "ggml_unrepacked": metrics_vs_exact(y_gg_u, exact_B),
                    "ggml_repacked_4x8": metrics_vs_exact(y_gg_r, exact_B),
                },
                "vs_pinned_ggml_repacked": {
                    "forth_scalar_fp64": metrics_f32_pair(y_fb_sc, y_gg_r),
                    "forth_ggml_fp32": metrics_f32_pair(y_fb_gg, y_gg_r),
                    "forth_native_fused2": metrics_f32_pair(y_fb_f2, y_gg_r),
                    "ggml_unrepacked": metrics_f32_pair(y_gg_u, y_gg_r),
                },
            }
        results["operations"]["gemv_q8_0"] = q8_gemv_res

        # ===================================================================
        # 4. BF16 GEMV (Regimes A, B, C)
        # ===================================================================
        print("[4/9] BF16 GEMV (Regimes A, B, C)...")
        bf16_res: Dict[str, Any] = {}
        M_bf, K_bf = 128, 5120
        W_l3_q = gguf27.read_tensor_bytes("blk.3.attn_q.weight", 0, M_bf * K_bf * 2)
        x_l3_norm = f32_bytes_to_list((cap27 / "t0" / "attn_norm-3.bin").read_bytes())

        M_sbf, K_sbf = 64, 512
        x_sbf = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(K_sbf)]
        W_sbf = struct.pack(f"<{M_sbf * K_sbf}H", *[f32_to_bf16_u16_rne(rng.gauss(0.0, 0.25)) for _ in range(M_sbf * K_sbf)])

        for label, Wb, xv, M, K in [
            ("synthetic_64x512", W_sbf, x_sbf, M_sbf, K_sbf),
            ("real_27b_l3_attn_q_128x5120_t0", W_l3_q, x_l3_norm, M_bf, K_bf),
        ]:
            fw = tmp / f"gbf_{label}_W.bf16"
            fx = tmp / f"gbf_{label}_x.f32"
            fw.write_bytes(Wb)
            fx.write_bytes(list_to_f32_bytes(xv))

            exact_A = oracle_gemv_bf16_exact(Wb, xv, M, K, round_x_bf16=False)
            exact_B = oracle_gemv_bf16_exact(Wb, xv, M, K, round_x_bf16=True)

            fo_pres = tmp / f"gbf_{label}_pres.f32"
            fo_ref = tmp / f"gbf_{label}_ref.f32"
            fo_f2p = tmp / f"gbf_{label}_f2p.f32"
            fo_f2r = tmp / f"gbf_{label}_f2r.f32"
            fo_gg = tmp / f"gbf_{label}_gg.f32"

            run_forth({"R001_OP": "gemv_bf16", "R001_MODE": "preserve",         "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_pres)})
            run_forth({"R001_OP": "gemv_bf16", "R001_MODE": "reference",        "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_ref)})
            run_forth({"R001_OP": "gemv_bf16", "R001_MODE": "fused2_preserve",  "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_f2p)}, load_native=True)
            run_forth({"R001_OP": "gemv_bf16", "R001_MODE": "fused2_reference", "R001_W": str(fw), "R001_X": str(fx), "R001_M": str(M), "R001_K": str(K), "R001_OUT": str(fo_f2r)}, load_native=True)
            run_ggml(["gemv_bf16", str(fw), str(fx), str(fo_gg), str(M), str(K)])

            y_pres = f32_bytes_to_list(fo_pres.read_bytes())
            y_ref = f32_bytes_to_list(fo_ref.read_bytes())
            y_f2p = f32_bytes_to_list(fo_f2p.read_bytes())
            y_f2r = f32_bytes_to_list(fo_f2r.read_bytes())
            y_gg = f32_bytes_to_list(fo_gg.read_bytes())

            bf16_res[label] = {
                "regime_A_vs_exact_f32_x": {
                    "forth_preserve_portable": metrics_vs_exact(y_pres, exact_A),
                    "forth_preserve_native_fused2": metrics_vs_exact(y_f2p, exact_A),
                    "forth_reference_portable": metrics_vs_exact(y_ref, exact_A),
                    "forth_reference_native_fused2": metrics_vs_exact(y_f2r, exact_A),
                    "ggml_mul_mat_bf16": metrics_vs_exact(y_gg, exact_A),
                },
                "regime_B_vs_exact_bf16_x": {
                    "forth_reference_portable": metrics_vs_exact(y_ref, exact_B),
                    "forth_reference_native_fused2": metrics_vs_exact(y_f2r, exact_B),
                    "ggml_mul_mat_bf16": metrics_vs_exact(y_gg, exact_B),
                },
                "vs_pinned_ggml": {
                    "forth_preserve_portable": metrics_f32_pair(y_pres, y_gg),
                    "forth_reference_portable": metrics_f32_pair(y_ref, y_gg),
                    "forth_reference_native_fused2": metrics_f32_pair(y_f2r, y_gg),
                },
            }
        results["operations"]["gemv_bf16"] = bf16_res

        # ===================================================================
        # 5. DeltaNet Recurrent Update (Synthetic + Real 27B L30 t4 & L62 t7)
        # ===================================================================
        print("[5/9] DeltaNet recurrent update...")
        dn_res: Dict[str, Any] = {}
        # 5a. Synthetic (n_v=6, n_k=2, s_k=32)
        nv_s, nk_s, sk_s = 6, 2, 32
        st_s = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 0.5)))[0] for _ in range(nv_s * sk_s * sk_s)]
        q_s = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 0.2)))[0] for _ in range(nk_s * sk_s)]
        k_s = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 0.2)))[0] for _ in range(nk_s * sk_s)]
        v_s = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 0.5)))[0] for _ in range(nv_s * sk_s)]
        g_s = [struct.unpack("<f", struct.pack("<f", -abs(rng.gauss(0.1, 0.5))))[0] for _ in range(nv_s)]
        b_s = [struct.unpack("<f", struct.pack("<f", rng.uniform(0.05, 0.95)))[0] for _ in range(nv_s)]

        # 5b. Real 27B L30 token 4 (head 4 contains blk 17 elem 572 = 4*128 + 60)
        # 5c. Real 27B L62 token 7 (head 20 contains blk 81 elem 2595 = 20*128 + 35)
        def load_real_dn(layer: int, tok: int):
            d = cap27 / f"t{tok}"
            return (
                f32_bytes_to_list((d / f"state_predelta-{layer}.bin").read_bytes()),
                f32_bytes_to_list((d / f"q_conv_predelta-{layer}.bin").read_bytes()),
                f32_bytes_to_list((d / f"k_conv_predelta-{layer}.bin").read_bytes()),
                f32_bytes_to_list((d / f"v_conv_predelta-{layer}.bin").read_bytes()),
                f32_bytes_to_list((d / f"gate-{layer}.bin").read_bytes()),
                f32_bytes_to_list((d / f"beta_sigmoid-{layer}.bin").read_bytes()),
            )

        dn_cases = [
            ("synthetic_nv6_nk2_sk32", st_s, q_s, k_s, v_s, g_s, b_s, nv_s, nk_s, sk_s, list(range(nv_s))),
            ("real_27b_l30_t4_48x16x128", *load_real_dn(30, 4), 48, 16, 128, [0, 4, 17, 47]),
            ("real_27b_l62_t7_48x16x128", *load_real_dn(62, 7), 48, 16, 128, [0, 20, 31, 47]),
        ]
        for label, st_v, q_v, k_v, v_v, g_v, b_v, nv, nk, sk, exact_heads in dn_cases:
            fst = tmp / f"dn_{label}_st.f32"
            fq = tmp / f"dn_{label}_q.f32"
            fk = tmp / f"dn_{label}_k.f32"
            fv = tmp / f"dn_{label}_v.f32"
            fg = tmp / f"dn_{label}_g.f32"
            fb = tmp / f"dn_{label}_b.f32"
            fst.write_bytes(list_to_f32_bytes(st_v))
            fq.write_bytes(list_to_f32_bytes(q_v))
            fk.write_bytes(list_to_f32_bytes(k_v))
            fv.write_bytes(list_to_f32_bytes(v_v))
            fg.write_bytes(list_to_f32_bytes(g_v))
            fb.write_bytes(list_to_f32_bytes(b_v))

            fo_fb_p = tmp / f"dn_{label}_fb_p_out.f32"
            fs_fb_p = tmp / f"dn_{label}_fb_p_st.f32"
            fo_fb_n = tmp / f"dn_{label}_fb_n_out.f32"
            fs_fb_n = tmp / f"dn_{label}_fb_n_st.f32"
            fo_gg = tmp / f"dn_{label}_gg_out.f32"
            fs_gg = tmp / f"dn_{label}_gg_st.f32"

            run_forth({"R001_OP": "deltanet", "R001_MODE": "portable", "R001_ST": str(fst), "R001_Q": str(fq), "R001_K": str(fk), "R001_V": str(fv), "R001_G": str(fg), "R001_BETA": str(fb), "R001_NV": str(nv), "R001_NK": str(nk), "R001_SK": str(sk), "R001_OUT": str(fo_fb_p), "R001_STOUT": str(fs_fb_p)})
            run_forth({"R001_OP": "deltanet", "R001_MODE": "native",   "R001_ST": str(fst), "R001_Q": str(fq), "R001_K": str(fk), "R001_V": str(fv), "R001_G": str(fg), "R001_BETA": str(fb), "R001_NV": str(nv), "R001_NK": str(nk), "R001_SK": str(sk), "R001_OUT": str(fo_fb_n), "R001_STOUT": str(fs_fb_n)}, load_native=True)
            run_ggml(["deltanet", str(fst), str(fq), str(fk), str(fv), str(fg), str(fb), str(fo_gg), str(fs_gg), str(nv), str(nk), str(sk)])

            o_fb_p = f32_bytes_to_list(fo_fb_p.read_bytes())
            s_fb_p = f32_bytes_to_list(fs_fb_p.read_bytes())
            o_fb_n = f32_bytes_to_list(fo_fb_n.read_bytes())
            s_fb_n = f32_bytes_to_list(fs_fb_n.read_bytes())
            o_gg = f32_bytes_to_list(fo_gg.read_bytes())
            s_gg = f32_bytes_to_list(fs_gg.read_bytes())

            ex_outs, ex_sts = oracle_deltanet_exact(st_v, q_v, k_v, v_v, g_v, b_v, nv, nk, sk, heads=exact_heads)
            # Flatten sampled heads for exact oracle comparison
            ex_o_flat = [x for h in exact_heads for x in ex_outs[h]]
            ex_s_flat = [x for h in exact_heads for x in ex_sts[h]]
            fbp_o_flat = [o_fb_p[h * sk + j] for h in exact_heads for j in range(sk)]
            fbn_o_flat = [o_fb_n[h * sk + j] for h in exact_heads for j in range(sk)]
            gg_o_flat = [o_gg[h * sk + j] for h in exact_heads for j in range(sk)]
            fbp_s_flat = [s_fb_p[h * sk * sk + idx] for h in exact_heads for idx in range(sk * sk)]
            gg_s_flat = [s_gg[h * sk * sk + idx] for h in exact_heads for idx in range(sk * sk)]

            dn_res[label] = {
                "sampled_heads_for_60digit_oracle": exact_heads,
                "output_vs_exact_oracle": {
                    "forth_portable_fp64": metrics_vs_exact(fbp_o_flat, ex_o_flat),
                    "forth_native_fp64": metrics_vs_exact(fbn_o_flat, ex_o_flat),
                    "ggml_fp32": metrics_vs_exact(gg_o_flat, ex_o_flat),
                },
                "state_vs_exact_oracle": {
                    "forth_portable_fp64": metrics_vs_exact(fbp_s_flat, ex_s_flat),
                    "ggml_fp32": metrics_vs_exact(gg_s_flat, ex_s_flat),
                },
                "all_heads_vs_pinned_ggml": {
                    "output_forth_portable_vs_ggml": metrics_f32_pair(o_fb_p, o_gg),
                    "output_forth_portable_vs_native": metrics_f32_pair(o_fb_p, o_fb_n),
                    "state_forth_portable_vs_ggml": metrics_f32_pair(s_fb_p, s_gg),
                    "state_forth_portable_vs_native": metrics_f32_pair(s_fb_p, s_fb_n),
                },
            }
        results["operations"]["deltanet"] = dn_res

        # ===================================================================
        # 6. Gated Recurrent Normalization (RMSNorm(o, w) * silu(z))
        # ===================================================================
        print("[6/9] Gated recurrent normalization...")
        gn_res: Dict[str, Any] = {}
        # Use identical GGML DeltaNet output for L30 t4 & L62 t7 + captured z + real ssm_norm.weight
        for label, layer, tok, o_list in [
            ("real_27b_l30_t4_48x128", 30, 4, f32_bytes_to_list((tmp / "dn_real_27b_l30_t4_48x16x128_gg_out.f32").read_bytes())),
            ("real_27b_l62_t7_48x128", 62, 7, f32_bytes_to_list((tmp / "dn_real_27b_l62_t7_48x16x128_gg_out.f32").read_bytes())),
        ]:
            w_ssm = f32_bytes_to_list(gguf27.read_tensor_bytes(f"blk.{layer}.ssm_norm.weight"))
            z_cap = f32_bytes_to_list((cap27 / f"t{tok}" / f"z-{layer}.bin").read_bytes())
            # Also check against actual captured final_output from llama-capture-qwen35!
            cap_final = f32_bytes_to_list((cap27 / f"t{tok}" / f"final_output-{layer}.bin").read_bytes())

            fo_in = tmp / f"gn_{label}_o.f32"
            fw_in = tmp / f"gn_{label}_w.f32"
            fz_in = tmp / f"gn_{label}_z.f32"
            fo_in.write_bytes(list_to_f32_bytes(o_list))
            fw_in.write_bytes(list_to_f32_bytes(w_ssm))
            fz_in.write_bytes(list_to_f32_bytes(z_cap))

            f_fb_def = tmp / f"gn_{label}_fb_def.f32"
            f_fb_gg = tmp / f"gn_{label}_fb_gg.f32"
            f_gg = tmp / f"gn_{label}_gg.f32"

            run_forth({"R001_OP": "gated_norm", "R001_MODE": "default", "R001_O": str(fo_in), "R001_W": str(fw_in), "R001_Z": str(fz_in), "R001_NV": "48", "R001_SK": "128", "R001_EPS": "1e-6", "R001_OUT": str(f_fb_def)})
            run_forth({"R001_OP": "gated_norm", "R001_MODE": "ggml",    "R001_O": str(fo_in), "R001_W": str(fw_in), "R001_Z": str(fz_in), "R001_NV": "48", "R001_SK": "128", "R001_EPS": "1e-6", "R001_OUT": str(f_fb_gg)})
            run_ggml(["gated_norm", str(fo_in), str(fw_in), str(fz_in), str(f_gg), "48", "128", "1e-6"])

            y_fb_def = f32_bytes_to_list(f_fb_def.read_bytes())
            y_fb_gg = f32_bytes_to_list(f_fb_gg.read_bytes())
            y_gg = f32_bytes_to_list(f_gg.read_bytes())
            exact = oracle_gated_norm_exact(o_list, w_ssm, z_cap, 48, 128, 1e-6)

            gn_res[label] = {
                "vs_exact_oracle": {
                    "forth_default_fp64": metrics_vs_exact(y_fb_def, exact),
                    "forth_ggml_norm_fp64_silu": metrics_vs_exact(y_fb_gg, exact),
                    "ggml_rms_plus_neon_silu": metrics_vs_exact(y_gg, exact),
                },
                "vs_pinned_ggml_harness": {
                    "forth_default_fp64": metrics_f32_pair(y_fb_def, y_gg),
                    "forth_ggml_norm_fp64_silu": metrics_f32_pair(y_fb_gg, y_gg),
                    "llama_capture_final_output": metrics_f32_pair(cap_final, y_gg),
                },
            }
        results["operations"]["gated_recurrent_norm"] = gn_res

        # ===================================================================
        # 7. SwiGLU (Synthetic + Real 27B)
        # ===================================================================
        print("[7/9] SwiGLU...")
        sw_res: Dict[str, Any] = {}
        g_syn = [struct.unpack("<f", struct.pack("<f", rng.uniform(-12.0, 12.0)))[0] for _ in range(1024)]
        u_syn = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 2.0)))[0] for _ in range(1024)]
        # Real 27B Layer 30 token 4 ffn_gate & ffn_up from pinned capture (first 2048 elements for 60-digit oracle)
        g_real = f32_bytes_to_list((cap27 / "t4" / "ffn_gate-30.bin").read_bytes())[:2048]
        u_real = f32_bytes_to_list((cap27 / "t4" / "ffn_up-30.bin").read_bytes())[:2048]

        for label, gv, uv in [
            ("synthetic_range_m12_p12_n1024", g_syn, u_syn),
            ("real_27b_l30_t4_ffn_first2048", g_real, u_real),
        ]:
            n = len(gv)
            fg, fu = tmp / f"sw_{label}_g.f32", tmp / f"sw_{label}_u.f32"
            fg.write_bytes(list_to_f32_bytes(gv))
            fu.write_bytes(list_to_f32_bytes(uv))
            f_fb = tmp / f"sw_{label}_fb.f32"
            f_gg = tmp / f"sw_{label}_gg.f32"
            run_forth({"R001_OP": "swiglu", "R001_GATE": str(fg), "R001_UP": str(fu), "R001_N": str(n), "R001_OUT": str(f_fb)})
            run_ggml(["swiglu", str(fg), str(fu), str(f_gg), str(n)])
            y_fb = f32_bytes_to_list(f_fb.read_bytes())
            y_gg = f32_bytes_to_list(f_gg.read_bytes())
            exact = oracle_swiglu_exact(gv, uv)
            sw_res[label] = {
                "vs_exact_oracle": {
                    "forth_silu_mul_f32_fp64": metrics_vs_exact(y_fb, exact),
                    "ggml_swiglu_neon_poly_expf": metrics_vs_exact(y_gg, exact),
                },
                "vs_pinned_ggml": metrics_f32_pair(y_fb, y_gg),
            }
        results["operations"]["swiglu"] = sw_res

        # ===================================================================
        # 8. Floating-Point Reductions (dot_f32)
        # ===================================================================
        print("[8/9] Floating-point reductions...")
        red_res: Dict[str, Any] = {}
        # 8a. Random Gaussian n=128 (DeltaNet head dim) and n=5120
        x128 = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(128)]
        y128 = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(128)]
        x5120 = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(5120)]
        y5120 = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(5120)]
        # 8b. Catastrophic cancellation stress test (n=128): large cancelling terms + small signal
        xc = [1e4 if i == 0 else (-1e4 if i == 16 else 1e-3 * ((i % 7) - 3)) for i in range(128)]
        yc = [1.0 for _ in range(128)]

        for label, xv, yv in [
            ("gaussian_n128", x128, y128),
            ("gaussian_n5120", x5120, y5120),
            ("cancellation_n128", xc, yc),
        ]:
            n = len(xv)
            fx, fy = tmp / f"dot_{label}_x.f32", tmp / f"dot_{label}_y.f32"
            fx.write_bytes(list_to_f32_bytes(xv))
            fy.write_bytes(list_to_f32_bytes(yv))
            f_fb = tmp / f"dot_{label}_fb.f32"
            f_gg = tmp / f"dot_{label}_gg.f32"
            run_forth({"R001_OP": "dot_f32", "R001_X": str(fx), "R001_Y": str(fy), "R001_N": str(n), "R001_OUT": str(f_fb)})
            run_ggml(["dot_f32", str(fx), str(fy), str(f_gg), str(n)])
            r_fb = f32_bytes_to_list(f_fb.read_bytes())
            r_gg = f32_bytes_to_list(f_gg.read_bytes())
            ex = [oracle_dot_exact(xv, yv)]
            red_res[label] = {
                "exact_value": float(ex[0]),
                "forth_dot_f32_val": r_fb[0],
                "ggml_vec_dot_f32_val": r_gg[0],
                "vs_exact_oracle": {
                    "forth_dot_f32_fp64": metrics_vs_exact(r_fb, ex),
                    "ggml_vec_dot_f32_neon_fp32": metrics_vs_exact(r_gg, ex),
                },
                "forth_vs_ggml": metrics_f32_pair(r_fb, r_gg),
            }
        results["operations"]["fp_reductions_dot_f32"] = red_res

        # ===================================================================
        # 9. Regime D: Composed Multi-Op Pipelines
        # ===================================================================
        print("[9/9] Regime D composed pipelines...")
        comp_res: Dict[str, Any] = {}

        # Pipeline D1: Real 27B Layer 30 token 5: l_out-29 -> RMSNorm -> Q8_0 Quantize -> attn_qkv[0:128]
        M_d1, K_d1 = 128, 5120
        W_qkv = gguf27.read_tensor_bytes("blk.30.attn_qkv.weight", 0, M_d1 * (K_d1 // 32) * 34)
        # Ideal A: exact 60-digit RMSNorm rounded to Fraction? Keep high precision Decimal -> Fraction!
        norm_exact_dec = oracle_rmsnorm_exact(x_l30, w_l30, 1e-6)
        norm_exact_f32 = [dec_to_f32_rne(d) for d in norm_exact_dec]
        # Exact Regime A on ideal RMSNorm (no Q8_0 quantization of activation)
        d1_exact_A = oracle_gemv_q8_regime_a(W_qkv, norm_exact_f32, M_d1, K_d1)
        # Ideal Regime B on ideal RMSNorm quantized with standard Q8_0
        fx_id = tmp / "d1_norm_ideal.f32"
        fx_id.write_bytes(list_to_f32_bytes(norm_exact_f32))
        fq_id = tmp / "d1_norm_ideal.q8"
        run_ggml(["quant_q8_0", str(fx_id), str(fq_id), str(K_d1)])
        d1_exact_B = oracle_gemv_q8_regime_b(W_qkv, fq_id.read_bytes(), M_d1, K_d1)
        d1_exact_B2 = oracle_gemv_q8_regime_b(W_qkv, oracle_q8_0_quantize_exact_scale(norm_exact_f32), M_d1, K_d1)

        fw_d1 = tmp / "d1_W.q8"
        fw_d1.write_bytes(W_qkv)
        f_d1_fb_def = tmp / "d1_fb_def.f32"
        f_d1_fb_gg = tmp / "d1_fb_gg.f32"
        f_d1_gg = tmp / "d1_gg.f32"
        # Inputs are the RMSNorm outputs already computed in step 1 for real_27b_l30_t5_attn_norm_n5120
        run_forth({"R001_OP": "gemv_q8", "R001_MODE": "scalar", "R001_W": str(fw_d1), "R001_X": str(tmp / "rms_real_27b_l30_t5_attn_norm_n5120_fb_def.f32"), "R001_M": str(M_d1), "R001_K": str(K_d1), "R001_OUT": str(f_d1_fb_def)})
        run_forth({"R001_OP": "gemv_q8", "R001_MODE": "ggml",   "R001_W": str(fw_d1), "R001_X": str(tmp / "rms_real_27b_l30_t5_attn_norm_n5120_fb_ggml.f32"), "R001_M": str(M_d1), "R001_K": str(K_d1), "R001_OUT": str(f_d1_fb_gg)})
        run_ggml(["gemv_q8_0", str(fw_d1), str(tmp / "rms_real_27b_l30_t5_attn_norm_n5120_ggml_fused.f32"), str(f_d1_gg), str(M_d1), str(K_d1), "1"])

        y_d1_fb_def = f32_bytes_to_list(f_d1_fb_def.read_bytes())
        y_d1_fb_gg = f32_bytes_to_list(f_d1_fb_gg.read_bytes())
        y_d1_gg = f32_bytes_to_list(f_d1_gg.read_bytes())

        comp_res["pipeline_D1_rmsnorm_q8_gemv_l30_t5"] = {
            "vs_exact_regime_A": {
                "ideal_quantized_standard_B": metrics_vs_exact([frac_to_f32_rne(v) for v in d1_exact_B], d1_exact_A),
                "ideal_quantized_exact_scale_B2": metrics_vs_exact([frac_to_f32_rne(v) for v in d1_exact_B2], d1_exact_A),
                "forth_default_pipeline": metrics_vs_exact(y_d1_fb_def, d1_exact_A),
                "forth_ggml_pipeline": metrics_vs_exact(y_d1_fb_gg, d1_exact_A),
                "ggml_pipeline": metrics_vs_exact(y_d1_gg, d1_exact_A),
            },
            "vs_pinned_ggml_pipeline": {
                "forth_default_pipeline": metrics_f32_pair(y_d1_fb_def, y_d1_gg),
                "forth_ggml_pipeline": metrics_f32_pair(y_d1_fb_gg, y_d1_gg),
            },
        }

        # Pipeline D2: DeltaNet -> Gated Norm -> Q8_0 Quantize -> ssm_out[0:128] on L30 t4 & L62 t7!
        # Specifically inspect the exact Stage-D trigger blocks (L30 t4 blk 17; L62 t7 blk 81)
        for label, layer, tok, blk_idx, elem_idx in [
            ("pipeline_D2_l30_t4_stageD", 30, 4, 17, 572),
            ("pipeline_D2_l62_t7_stageD", 62, 7, 81, 2595),
        ]:
            dn_lbl = f"real_27b_l{layer}_t{tok}_48x16x128"
            o_fb = f32_bytes_to_list((tmp / f"dn_{dn_lbl}_fb_p_out.f32").read_bytes())
            o_gg = f32_bytes_to_list((tmp / f"dn_{dn_lbl}_gg_out.f32").read_bytes())
            w_ssm = f32_bytes_to_list(gguf27.read_tensor_bytes(f"blk.{layer}.ssm_norm.weight"))
            z_cap = f32_bytes_to_list((cap27 / f"t{tok}" / f"z-{layer}.bin").read_bytes())

            # Run gated norm on FORTHBrain's own DeltaNet output vs GGML's own DeltaNet output
            f_ofb = tmp / f"d2_{label}_ofb.f32"
            f_ogg = tmp / f"d2_{label}_ogg.f32"
            f_w = tmp / f"d2_{label}_w.f32"
            f_z = tmp / f"d2_{label}_z.f32"
            f_ofb.write_bytes(list_to_f32_bytes(o_fb))
            f_ogg.write_bytes(list_to_f32_bytes(o_gg))
            f_w.write_bytes(list_to_f32_bytes(w_ssm))
            f_z.write_bytes(list_to_f32_bytes(z_cap))

            f_g_fb_def = tmp / f"d2_{label}_g_fb_def.f32"
            f_g_fb_gg = tmp / f"d2_{label}_g_fb_gg.f32"
            f_g_gg = tmp / f"d2_{label}_g_gg.f32"
            run_forth({"R001_OP": "gated_norm", "R001_MODE": "default", "R001_O": str(f_ofb), "R001_W": str(f_w), "R001_Z": str(f_z), "R001_NV": "48", "R001_SK": "128", "R001_EPS": "1e-6", "R001_OUT": str(f_g_fb_def)})
            run_forth({"R001_OP": "gated_norm", "R001_MODE": "ggml",    "R001_O": str(f_ofb), "R001_W": str(f_w), "R001_Z": str(f_z), "R001_NV": "48", "R001_SK": "128", "R001_EPS": "1e-6", "R001_OUT": str(f_g_fb_gg)})
            run_ggml(["gated_norm", str(f_ogg), str(f_w), str(f_z), str(f_g_gg), "48", "128", "1e-6"])

            # Also compute 60-digit exact gated_norm for the trigger head!
            trig_head = blk_idx // 4  # 128 elems per head = 4 blocks of 32
            st_v, q_v, k_v, v_v, g_v, b_v = load_real_dn(layer, tok)
            ex_dn_o, _ = oracle_deltanet_exact(st_v, q_v, k_v, v_v, g_v, b_v, 48, 16, 128, heads=[trig_head])
            # Exact gated norm on exact 60-digit DeltaNet output (without rounding intermediate o!)
            oh_dec = ex_dn_o[trig_head]
            wd = [f32_to_dec(x) for x in w_ssm]
            s2 = Decimal(0)
            for val in oh_dec:
                s2 = DEC_CTX.add(s2, DEC_CTX.multiply(val, val))
            inv = DEC_CTX.divide(Decimal(1), DEC_CTX.sqrt(DEC_CTX.add(DEC_CTX.divide(s2, Decimal(128)), f32_to_dec(1e-6))))
            ex_gated_h = [
                DEC_CTX.multiply(DEC_CTX.multiply(DEC_CTX.multiply(oh_dec[j], inv), wd[j]), oracle_silu_dec(f32_to_dec(z_cap[trig_head * 128 + j])))
                for j in range(128)
            ]
            # Exact fp16(amax/127) for the trigger block inside trig_head
            local_blk = blk_idx % 4
            local_slice = ex_gated_h[local_blk * 32:(local_blk + 1) * 32]
            ex_amax = max(abs(x) for x in local_slice)
            ex_d_u16 = frac_to_f16_u16_rne(Fraction(ex_amax) / 127)

            # Quantize the full gated vectors to inspect fp16(d) of blk_idx
            fq_fb_def = tmp / f"d2_{label}_q_fb_def.q8"
            fq_fb_gg = tmp / f"d2_{label}_q_fb_gg.q8"
            fq_gg = tmp / f"d2_{label}_q_gg.q8"
            run_ggml(["quant_q8_0", str(f_g_fb_def), str(fq_fb_def), "6144"])
            run_ggml(["quant_q8_0", str(f_g_fb_gg),  str(fq_fb_gg),  "6144"])
            run_ggml(["quant_q8_0", str(f_g_gg),     str(fq_gg),     "6144"])

            d_fb_def = struct.unpack_from("<H", fq_fb_def.read_bytes(), blk_idx * 34)[0]
            d_fb_gg = struct.unpack_from("<H", fq_fb_gg.read_bytes(), blk_idx * 34)[0]
            d_gg = struct.unpack_from("<H", fq_gg.read_bytes(), blk_idx * 34)[0]

            g_fb_def = f32_bytes_to_list(f_g_fb_def.read_bytes())
            g_fb_gg = f32_bytes_to_list(f_g_fb_gg.read_bytes())
            g_gg = f32_bytes_to_list(f_g_gg.read_bytes())
            local_elem = elem_idx - trig_head * 128

            comp_res[label] = {
                "trigger_head": trig_head,
                "trigger_block": blk_idx,
                "trigger_elem": elem_idx,
                "exact_oracle_gated_elem": str(ex_gated_h[local_elem])[:25],
                "exact_oracle_fp16_d_hex": f"0x{ex_d_u16:04x}",
                "forth_default_fp16_d_hex": f"0x{d_fb_def:04x}",
                "forth_ggml_norm_fp16_d_hex": f"0x{d_fb_gg:04x}",
                "ggml_fp16_d_hex": f"0x{d_gg:04x}",
                "which_matches_exact_oracle_fp16_d": {
                    "forth_default": d_fb_def == ex_d_u16,
                    "forth_ggml_norm": d_fb_gg == ex_d_u16,
                    "ggml": d_gg == ex_d_u16,
                },
                "trigger_head_gated_vs_exact_oracle": {
                    "forth_default": metrics_vs_exact(g_fb_def[trig_head * 128:(trig_head + 1) * 128], ex_gated_h),
                    "forth_ggml_norm": metrics_vs_exact(g_fb_gg[trig_head * 128:(trig_head + 1) * 128], ex_gated_h),
                    "ggml": metrics_vs_exact(g_gg[trig_head * 128:(trig_head + 1) * 128], ex_gated_h),
                },
                "trigger_head_rms_of_o": math.sqrt(sum(v * v for v in o_gg[trig_head * 128:(trig_head + 1) * 128]) / 128.0),
                "trigger_head_inv_rms_amplification": 1.0 / math.sqrt(sum(v * v for v in o_gg[trig_head * 128:(trig_head + 1) * 128]) / 128.0 + 1e-6),
            }

        results["operations"]["composed_pipelines_regime_d"] = comp_res

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
