#!/usr/bin/env python3
"""R003.F.3A — independent CPU BF16 arithmetic characterization probe.

Reads the production CPU dylibs through ctypes and verifies:
  * exact BF16->F32 decode (all 65,536 patterns),
  * exact binary64 product precision / binary32 final rounding,
  * binary64 fused2 tree model (paired rows + trailing-odd single-row path),
  * portable sequential binary64 vs fused2 order on a crafted fixture,
  * subnormal, signed-zero, NaN/Inf propagation, overflow behavior,
  * GEMM/GEMV and R002 candidate parity.
Writes evidence/cpu-arithmetic-probe.json and human-readable stdout.
"""
from __future__ import annotations
import ctypes, json, math, os, struct, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"

P = ctypes.c_void_p
S = ctypes.c_size_t

bf16 = ctypes.CDLL(str(ROOT / "build/libforth_bf16.dylib"))
strict = ctypes.CDLL(str(ROOT / "build/libforth_r002_strict_bf16.dylib"))
gemm = ctypes.CDLL(str(ROOT / "build/libforth_gemm.dylib"))
r2g = ctypes.CDLL(str(ROOT / "build/libforth_r002_gemm_bf16.dylib"))

bf16.bf16_row_to_f32_forth_neon.argtypes = [P, P, S]
bf16.gemv_bf16_f32_forth_fused2.argtypes = [P, P, P, S, S]
strict.r002_bf16_f2_pw_ldnp.argtypes = [P, P, P, S, S]
gemm.gemm_bf16_f32_forth_neon.argtypes = [P, P, P, S, S, S, S]
r2g.r002_bf16_gemm_b4_pw.argtypes = [P, P, P, S, S, S, S]


def u16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (int(bits) & 0xFFFF) << 16))[0]


def f32_bits_to_float(bits: int) -> np.float32:
    return np.array([bits & 0xFFFFFFFF], dtype=np.uint32).view(np.float32)[0]


def f32_of(x: float) -> np.float32:
    return np.float32(x)


def bits_of(x: np.float32) -> int:
    return int(np.array([x], dtype=np.float32).view(np.uint32)[0])


def hexb(bits: int) -> str:
    return f"0x{bits & 0xFFFFFFFF:08x}"


def run_gemv(fn, w: np.ndarray, x: np.ndarray, M: int, K: int) -> np.ndarray:
    wc = np.ascontiguousarray(w, dtype=np.uint16)
    xc = np.ascontiguousarray(x, dtype=np.float32)
    y = np.zeros(M, dtype=np.float32)
    fn(wc.ctypes.data, xc.ctypes.data, y.ctypes.data, M, K)
    return y


def run_gemm(fn, w: np.ndarray, X: np.ndarray, B: int, M: int, K: int, ldy: int | None = None) -> np.ndarray:
    if ldy is None:
        ldy = M
    wc = np.ascontiguousarray(w, dtype=np.uint16)
    Xc = np.ascontiguousarray(X, dtype=np.float32)
    Y = np.full((B, ldy), np.float32(0.0), dtype=np.float32)
    fn(wc.ctypes.data, Xc.ctypes.data, Y.ctypes.data, B, M, K, ldy)
    return Y


def u32_bits_array(a: np.ndarray) -> list[int]:
    return [int(v) for v in np.asarray(a, dtype=np.float32).view(np.uint32).ravel()]


def emu_fused2_row(wbits, xf32: np.ndarray, single_row: bool) -> np.float32:
    """Exact Python model of generated ARM64 code (binary64 fmla/fadd tree)."""
    K = len(wbits)
    wf = [u16_to_f32(b) for b in wbits]
    xf = [float(v) for v in xf32]
    if single_row:
        a00 = 0.0; a01 = 0.0
        k = 0
        if K >= 16:
            a10 = a11 = a20 = a21 = a30 = a31 = 0.0
            while k + 16 <= K:
                for h in (0, 1):
                    off = k + 8 * h
                    a00 = math.fma(wf[off+0], xf[off+0], a00)
                    a01 = math.fma(wf[off+1], xf[off+1], a01)
                    a10 = math.fma(wf[off+2], xf[off+2], a10)
                    a11 = math.fma(wf[off+3], xf[off+3], a11)
                    a20 = math.fma(wf[off+4], xf[off+4], a20)
                    a21 = math.fma(wf[off+5], xf[off+5], a21)
                    a30 = math.fma(wf[off+6], xf[off+6], a30)
                    a31 = math.fma(wf[off+7], xf[off+7], a31)
                k += 16
            a00 = (a00 + a10) + (a20 + a30)
            a01 = (a01 + a11) + (a21 + a31)
        if k + 8 <= K:
            off = k
            for q in range(4):
                a00 = math.fma(wf[off+2*q], xf[off+2*q], a00)
                a01 = math.fma(wf[off+2*q+1], xf[off+2*q+1], a01)
            k += 8
        acc = a00 + a01
        while k < K:
            acc = math.fma(wf[k], xf[k], acc)
            k += 1
        return np.float32(acc)
    else:
        a = [[0.0, 0.0] for _ in range(4)]
        k = 0
        while k + 16 <= K:
            for h in (0, 1):
                off = k + 8 * h
                for j in range(4):
                    a[j][0] = math.fma(wf[off+2*j], xf[off+2*j], a[j][0])
                    a[j][1] = math.fma(wf[off+2*j+1], xf[off+2*j+1], a[j][1])
            k += 16
        if k + 8 <= K:
            for j in range(4):
                a[j][0] = math.fma(wf[k+2*j], xf[k+2*j], a[j][0])
                a[j][1] = math.fma(wf[k+2*j+1], xf[k+2*j+1], a[j][1])
            k += 8
        r0 = (a[0][0] + a[1][0]) + (a[2][0] + a[3][0])
        r1 = (a[0][1] + a[1][1]) + (a[2][1] + a[3][1])
        acc = r0 + r1
        while k < K:
            acc = math.fma(wf[k], xf[k], acc)
            k += 1
        return np.float32(acc)


def emu_portable_row(wbits, xf32: np.ndarray) -> np.float32:
    s = 0.0
    for wb, x in zip(wbits, xf32):
        s = s + u16_to_f32(wb) * float(x)
    return np.float32(s)


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    out = {"assignment": "R003.F.3A", "probe": "cpu-arithmetic-probe.py"}
    print("=== 1. Exhaustive BF16 decode (all 65,536 bit patterns) ===")
    all_u16 = np.arange(65536, dtype=np.uint16)
    dec = np.zeros(65536, dtype=np.uint32)
    bf16.bf16_row_to_f32_forth_neon(all_u16.ctypes.data, dec.ctypes.data, 65536)
    dec_exp = (all_u16.astype(np.uint32) << 16)
    dec_diff = int(np.count_nonzero(dec != dec_exp))
    print(f"exhaustive_decode_diff={dec_diff} (expected 0; raw payload preserved by shll #16)")
    out["decode"] = {"patterns": 65536, "bit_diffs_vs_shl16": dec_diff}

    print("=== 2. Exhaustive BF16 weight * F32 product -> F32 final rounding (K=1, 65,536 rows) ===")
    exhaustive = []
    allw = all_u16.reshape(65536, 1)
    for xval in [1.0, -2.5, float(np.float32(1.0 / 3.0))]:
        xb = np.full(1, np.float32(xval), dtype=np.float32)
        y = run_gemv(bf16.gemv_bf16_f32_forth_fused2, allw, xb, 65536, 1)
        got = u32_bits_array(y)
        xbits = bits_of(xb[0])
        exp = []
        for wb in all_u16:
            wb = int(wb)
            aw = wb & 0x7FFF
            if aw > 0x7F80:  # NaN weight: quiet payload preserved
                exp.append(((wb << 16) | 0x00400000) & 0xFFFFFFFF)
            elif aw == 0x7F80:  # Inf weight * finite nonzero x
                sign = ((wb >> 15) ^ (xbits >> 31)) & 1
                exp.append((sign << 31) | 0x7F800000)
            elif (wb & 0x7FFF) == 0:  # zero product added to +0 => +0
                exp.append(0)
            else:
                val = u16_to_f32(wb) * float(np.float32(xval))
                with np.errstate(over="ignore", invalid="ignore"):
                    exp.append(bits_of(np.float32(val)))
        mism = sum(1 for a, b in zip(got, exp) if a != b)
        print(f"x={xf32_hex(xbits)} bit_diff_rows={mism}/65536")
        exhaustive.append({"x_bits": hexb(xbits), "rows": 65536, "bit_diff_rows": mism})
    out["exhaustive_k1_product"] = exhaustive

    print("=== 3. Subnormal weights and F32 subnormal activation ===")
    sub_cases = []
    for K in [1, 8, 16, 24, 264]:
        for wb in [0x0001, 0x007F, 0x8001, 0x807F, 0x0080]:
            w = np.zeros((1, K), dtype=np.uint16); w[0, 0] = wb
            x = np.zeros(K, dtype=np.float32); x[0] = 1.0
            y1 = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, 1, K)
            y2 = run_gemv(strict.r002_bf16_f2_pw_ldnp, w, x, 1, K)
            yg = run_gemm(gemm.gemm_bf16_f32_forth_neon, w, x.reshape(1, K), 1, 1, K)
            exp = (wb << 16) & 0xFFFFFFFF
            sub_cases.append({
                "K": K, "weight_bits": hexb(wb << 16),
                "fused2": hexb(bits_of(y1[0])), "strict": hexb(bits_of(y2[0])),
                "gemm": hexb(bits_of(yg[0, 0])), "expected": hexb(exp),
                "match": bits_of(y1[0]) == exp and bits_of(y2[0]) == exp and bits_of(yg[0, 0]) == exp,
            })
    sub_bad = sum(1 for c in sub_cases if not c["match"])
    print(f"subnormal_weight_cases={len(sub_cases)} mismatches={sub_bad}")
    # F32 subnormal activation * 1.0 (BF16 0x3f80)
    sub_x = []
    for xb in [0x00000001, 0x007FFFFF, 0x00800000, 0x80000001, 0x80800000]:
        xf = f32_bits_to_float(xb)
        w = np.array([[0x3F80] + [0] * 7], dtype=np.uint16)
        x = np.zeros(8, dtype=np.float32); x[0] = xf
        y = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, 1, 8)
        exp = bits_of(np.float32(float(xf)))
        sub_x.append({"x_bits": hexb(xb), "got": hexb(bits_of(y[0])), "expected": hexb(exp),
                      "match": bits_of(y[0]) == exp})
    print("subnormal_activation_mismatches=", sum(1 for c in sub_x if not c["match"]))
    out["subnormals"] = {"weights": sub_cases, "activation": sub_x}

    print("=== 4. Reduction-order / trailing-odd path fixture (K=8) ===")
    row = np.array([0x3F80, 0, 0x3F80, 0, 0xBF80, 0, 0x3F80, 0], dtype=np.uint16)
    xbits_list = [0x5D800000, 0, 0x3F800000, 0, 0x5D800000, 0, 0x3F800000, 0]
    xfixture = np.array([f32_bits_to_float(b) for b in xbits_list], dtype=np.float32)
    fixture = []
    for M in [1, 2, 3]:
        w = np.repeat(row.reshape(1, 8), M, axis=0)
        X = np.tile(xfixture, (2, 1))
        yf = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, xfixture, M, 8)
        ys = run_gemv(strict.r002_bf16_f2_pw_ldnp, w, xfixture, M, 8)
        yg = run_gemm(gemm.gemm_bf16_f32_forth_neon, w, X, 2, M, 8)
        yb = run_gemm(r2g.r002_bf16_gemm_b4_pw, w, X, 2, M, 8)
        yport = np.array([emu_portable_row(row, xfixture) for _ in range(M)], dtype=np.float32)
        yemu = np.array([emu_fused2_row(row, xfixture, (M % 2 == 1 and r == M - 1)) for r in range(M)], dtype=np.float32)
        fixture.append({
            "M": M,
            "portable_seq_bits": [hexb(b) for b in u32_bits_array(yport)],
            "fused2_bits": [hexb(b) for b in u32_bits_array(yf)],
            "strict_bits": [hexb(b) for b in u32_bits_array(ys)],
            "gemm_neon_b0_bits": [hexb(b) for b in u32_bits_array(yg[0])],
            "gemm_b4pw_b0_bits": [hexb(b) for b in u32_bits_array(yb[0])],
            "python_fused2_model_bits": [hexb(b) for b in u32_bits_array(yemu)],
            "fused2_eq_strict": np.array_equal(yf.view(np.uint32), ys.view(np.uint32)),
            "fused2_eq_gemm": np.array_equal(yf.view(np.uint32), yg[0].view(np.uint32)),
            "gemm_eq_b4pw": np.array_equal(yg.view(np.uint32), yb.view(np.uint32)),
            "python_model_eq_fused2": np.array_equal(yf.view(np.uint32), yemu.view(np.uint32)),
            "portable_eq_fused2": np.array_equal(yf.view(np.uint32), yport.view(np.uint32)),
        })
        print(f"M={M} portable={fixture[-1]['portable_seq_bits']} fused2={fixture[-1]['fused2_bits']} "
              f"gemm={fixture[-1]['gemm_neon_b0_bits']} model_eq={fixture[-1]['python_model_eq_fused2']}")
    out["order_fixture_k8"] = fixture

    print("=== 5. Signed zero behavior ===")
    zeros = []
    for wb in [0x0000, 0x8000]:
        for xb in [0x00000000, 0x80000000, 0x3F800000, 0xBF800000]:
            w = np.array([[wb]], dtype=np.uint16)
            x = np.array([f32_bits_to_float(xb)], dtype=np.float32)
            y = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, 1, 1)
            zeros.append({"w": hexb(wb << 16), "x": hexb(xb), "out": hexb(bits_of(y[0]))})
    print("signed_zero_outputs=", [z["out"] for z in zeros])
    out["signed_zero"] = zeros

    print("=== 6. Exceptional values / NaN payload propagation ===")
    def mv_single(wbits, xbits_arr):
        w = np.array([wbits], dtype=np.uint16)
        x = np.array([f32_bits_to_float(b) for b in xbits_arr], dtype=np.float32)
        y = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, 1, len(wbits))
        return bits_of(y[0])
    exc = {}
    for label, wbits, xb in [
        ("weight_signaling_nan", [0x7F81] + [0]*7, [0x3F800000] + [0]*7),
        ("weight_quiet_nan", [0x7FC2] + [0]*7, [0x3F800000] + [0]*7),
        ("x_signaling_nan", [0x3F80] + [0]*7, [0x7F810000] + [0]*7),
        ("weight_and_x_nan_weight_wins", [0x7F81] + [0]*7, [0x7F820000] + [0]*7),
        ("inf_times_zero", [0x7F80] + [0]*7, [0x00000000] + [0]*7),
        ("inf_plus_minus_inf", [0x7F80, 0x7F80] + [0]*6, [0x3F800000, 0xBF800000] + [0]*6),
    ]:
        exc[label] = hexb(mv_single(wbits, xb))
    # Same-lane accumulator NaN priority (K=16 main loop path)
    exc["acc_nan_then_weight_nan_k16"] = hexb(mv_single([0x7F81] + [0]*7 + [0x7F82] + [0]*7, [0x3F800000]*16))
    exc["weight_nan_then_acc_nan_k16_swapped"] = hexb(mv_single([0x7F82] + [0]*7 + [0x7F81] + [0]*7, [0x3F800000]*16))
    print(json.dumps(exc, indent=2))
    out["exceptional"] = exc

    print("=== 7. GEMM/GEMV parity and R002 candidate parity ===")
    rng = np.random.default_rng(20261220)
    parity = []
    for B, M, K in [(1, 1, 0), (1, 1, 1), (2, 3, 7), (3, 4, 8), (4, 7, 15), (2, 8, 16),
                    (3, 7, 24), (4, 6, 33), (2, 8, 264), (2, 4, 5120)]:
        if K == 0:
            w = np.zeros((M, K), dtype=np.uint16)
            X = np.zeros((B, K), dtype=np.float32)
        else:
            exps = rng.integers(110, 140, size=(M, K), dtype=np.uint32)
            mant = rng.integers(0, 128, size=(M, K), dtype=np.uint32)
            sign = rng.integers(0, 2, size=(M, K), dtype=np.uint32)
            w = ((sign << 15) | (exps << 7) | mant).astype(np.uint16)
            X = rng.normal(0, 1, size=(B, K)).astype(np.float32)
        yg = run_gemm(gemm.gemm_bf16_f32_forth_neon, w, X, B, M, K)
        yb = run_gemm(r2g.r002_bf16_gemm_b4_pw, w, X, B, M, K) if B >= 1 and K <= 5120 else yg
        yf = np.stack([run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, X[b], M, K) for b in range(B)])
        parity.append({
            "B": B, "M": M, "K": K,
            "gemm_eq_fused2_gemv": bool(np.array_equal(yg.view(np.uint32), yf.view(np.uint32))),
            "b4pw_eq_gemm": bool(np.array_equal(yg.view(np.uint32), yb.view(np.uint32))),
        })
    print("parity_all_match=", all(p["gemm_eq_fused2_gemv"] and p["b4pw_eq_gemm"] for p in parity))
    out["gemm_parity"] = parity

    print("=== 8. Portable sequential vs FUSED2 on representative random rows ===")
    seqcmp = []
    for seed in [1, 2, 3]:
        r = np.random.default_rng(seed)
        M, K = 8, 5120
        exps = r.integers(110, 140, size=(M, K), dtype=np.uint32)
        mant = r.integers(0, 128, size=(M, K), dtype=np.uint32)
        sign = r.integers(0, 2, size=(M, K), dtype=np.uint32)
        w = ((sign << 15) | (exps << 7) | mant).astype(np.uint16)
        x = r.normal(0, 1, size=K).astype(np.float32)
        yf = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, M, K)
        yp = np.array([emu_portable_row(w[r0], x) for r0 in range(M)], dtype=np.float32)
        diff = int(np.count_nonzero(yf.view(np.uint32) != yp.view(np.uint32)))
        seqcmp.append({"seed": seed, "M": M, "K": K, "diff_values": diff})
        print(f"seed={seed} M=8 K=5120 portable_vs_fused2_diff_values={diff}")
    out["portable_vs_fused2_random"] = seqcmp

    print("=== 9. Extreme finite / overflow / underflow final rounding ===")
    extreme = []
    for label, wb, xb in [
        ("max_bf16_times_max_f32", 0x7F7F, 0x7F7FFFFF),
        ("neg_max_bf16_times_max_f32", 0xFF7F, 0x7F7FFFFF),
        ("min_subnormal_bf16_times_one", 0x0001, 0x3F800000),
        ("neg_min_subnormal_bf16_times_one", 0x8001, 0x3F800000),
        ("one_times_min_f32_subnormal", 0x3F80, 0x00000001),
        ("neg_one_times_min_f32_subnormal", 0xBF80, 0x00000001),
        ("neg_tiny_underflows_f32", 0x8001, 0x00000001),
        ("neg_tiny_times_neg_underflows_f32", 0x8001, 0x80000001),
    ]:
        w = np.array([[wb]], dtype=np.uint16)
        x = np.array([f32_bits_to_float(xb)], dtype=np.float32)
        y = run_gemv(bf16.gemv_bf16_f32_forth_fused2, w, x, 1, 1)
        extreme.append({"case": label, "w": hexb(wb << 16), "x": hexb(xb), "out": hexb(bits_of(y[0]))})
    print(json.dumps(extreme, indent=2))
    out["extreme_rounding"] = extreme

    (EVID / "cpu-arithmetic-probe.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", EVID / "cpu-arithmetic-probe.json")
    return 0


def xf32_hex(bits: int) -> str:
    return hexb(bits)


if __name__ == "__main__":
    raise SystemExit(main())
