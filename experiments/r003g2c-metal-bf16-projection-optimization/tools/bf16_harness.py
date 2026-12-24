#!/usr/bin/env python3
"""R003.G.2C — shared harness for isolated strict BF16 projection measurement
and qualification.

* Metal interop through the production thin bridge (build/libforthbrain_metal.dylib);
  shader sources and dispatch geometries are chosen explicitly by callers.
* CPU incumbent reference through the production Forth-authored ARM64 dylibs
  (`r002_bf16_f2_pw_ldnp` for B=1, `gemm_bf16_f32_forth_neon` for B>1).
* Independent Python/NumPy binary64 reference (exact products, canonical
  8-lane tree, single-row tail rule, RNE to binary32).
"""
from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/r003g2b-metal-q8-projection-optimization/tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402

MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
MODEL_08B = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
PROD_SHADER = ROOT / "experiments/r003g2b-metal-q8-projection-optimization/metal/kernels.metal"
CAND_SHADER = EXP / "metal/r003g2c-bf16-kernels.metal"


def bf16_bits_to_f64(w: np.ndarray) -> np.ndarray:
    """Exact BF16 (uint16 bit patterns) -> binary64."""
    f32 = (w.astype(np.uint32) << 16).view(np.float32)
    return f32.astype(np.float64)


def py_ref_row(w: np.ndarray, x: np.ndarray, single_row: bool) -> np.float32:
    """Independent binary64 reference for one output element (finite inputs).

    Canonical contract: lane l accumulates k == l (mod 8) in ascending order
    with a binary64 FMA (product exact), tree ((l0+l2)+(l4+l6)) + ((l1+l3)+(l5+l7)),
    scalar tail after the tree; trailing odd row reduces the tree before
    folding the 8-element tail.  Final RNE to binary32.
    """
    W = bf16_bits_to_f64(w)
    X = x.astype(np.float64)
    P = W * X  # exact in binary64 (<= 32 significant bits)
    K = len(P)
    lanes = [np.float64(0.0)] * 8
    if not single_row:
        k_end = K & ~7
        for k in range(k_end):
            l = k & 7
            lanes[l] = np.float64(lanes[l] + P[k])
        s00 = (lanes[0] + lanes[2]) + (lanes[4] + lanes[6])
        s01 = (lanes[1] + lanes[3]) + (lanes[5] + lanes[7])
        s = s00 + s01
        for k in range(k_end, K):
            s = np.float64(s + P[k])
        return np.float32(s)
    k_main = K & ~15
    for k in range(k_main):
        l = k & 7
        lanes[l] = np.float64(lanes[l] + P[k])
    if K >= 16:
        a00 = (lanes[0] + lanes[2]) + (lanes[4] + lanes[6])
        a01 = (lanes[1] + lanes[3]) + (lanes[5] + lanes[7])
    else:
        a00 = np.float64(0.0)
        a01 = np.float64(0.0)
    for k in range(k_main, min(K, k_main + 8)):
        j = k - k_main
        if j % 2 == 0:
            a00 = np.float64(a00 + P[k])
        else:
            a01 = np.float64(a01 + P[k])
    s = a00 + a01
    for k in range(k_main + 8, K):
        s = np.float64(s + P[k])
    return np.float32(s)


def py_ref(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Independent binary64 reference for W[M,K] x X[B,K] (finite inputs)."""
    M, K = W.shape
    B = X.shape[0]
    Y = np.zeros((B, M), dtype=np.float32)
    for b in range(B):
        for m in range(M):
            Y[b, m] = py_ref_row(W[m], X[b], (M & 1) == 1 and m == M - 1)
    return Y


class CpuReference:
    """Production Forth-authored ARM64 BF16 kernels (incumbent contract)."""

    def __init__(self, libdir: Path = ROOT / "build"):
        self.gemv = ctypes.CDLL(str(libdir / "libforth_r002_strict_bf16.dylib"))
        self.gemv.r002_bf16_f2_pw_ldnp.restype = None
        self.gemv.r002_bf16_f2_pw_ldnp.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64] * 2
        self.gemm = ctypes.CDLL(str(libdir / "libforth_gemm.dylib"))
        self.gemm.gemm_bf16_f32_forth_neon.restype = None
        self.gemm.gemm_bf16_f32_forth_neon.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint64] * 4

    def run(self, W: np.ndarray, X: np.ndarray) -> np.ndarray:
        W = np.ascontiguousarray(W, dtype=np.uint16)
        X = np.ascontiguousarray(X, dtype=np.float32)
        M, K = W.shape
        B = X.shape[0]
        Y = np.zeros((B, M), dtype=np.float32)
        if B == 1:
            self.gemv.r002_bf16_f2_pw_ldnp(W.ctypes.data, X.ctypes.data, Y.ctypes.data, M, K)
        else:
            self.gemm.gemm_bf16_f32_forth_neon(W.ctypes.data, X.ctypes.data, Y.ctypes.data, B, M, K, M)
        return Y


def params_bytes(B: int, M: int, K: int, ldy: int | None = None) -> bytes:
    return pack_u32s(B, M, K, M if ldy is None else ldy)


def geometry_a6(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 15) // 16) * 128, B, 1), (128, 1, 1)


def geometry_a6b4(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 15) // 16) * 128, (B + 3) // 4, 1), (128, 1, 1)


def geometry_s16(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 7) // 8) * 128, B, 1), (128, 1, 1)


def geometry_b2(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 15) // 16) * 128, (B + 1) // 2, 1), (128, 1, 1)


def geometry_c1(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 3) // 4) * 128, B, 1), (128, 1, 1)


def geometry_c2(M: int, B: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (((M + 3) // 4 + 7) // 8 * 64, (B + 3) // 4, 1), (64, 1, 1)


STATS_TAGS = {"a7", "a8b2", "a9"}  # production entries bind a 2-uint counter buffer at index 3

KERNELS = {
    # name: (entry, geometry fn, lanes per row)
    "a6": ("bf16_a6_strict_dd_cert_s8", geometry_a6, 8),
    "a6b4": ("bf16_a6_strict_dd_cert_s8_b4", geometry_a6b4, 8),
    "a7": ("bf16_a7_strict_dd_cert_s8_v4", geometry_a6, 8),
    "a7d": ("bf16_a7_strict_dd_cert_s8_v4_diag", geometry_a6, 8),
    "a7s16": ("bf16_a7_strict_dd_cert_s16_v4", geometry_s16, 16),
    "a8b2": ("bf16_a8_strict_dd_cert_s8_v4_b2", geometry_b2, 8),
    "a8b2d": ("bf16_a8_strict_dd_cert_s8_v4_b2_diag", geometry_b2, 8),
    "a9": ("bf16_a9_strict_tsq_cert_s8_v4", geometry_a6, 8),
    "a9d": ("bf16_a9_strict_tsq_cert_s8_v4_diag", geometry_a6, 8),
    "c1": ("bf16_c1_f32_gemv_s32", geometry_c1, 32),
    "c2": ("bf16_c2_f32_gemm_t8_r4_b4", geometry_c2, 8),
}


def synthetic_x(B: int, K: int, seed: int = 2026, scale: float = 0.5,
                outliers: float = 0.0) -> np.ndarray:
    """Deterministic representative activations (RMSNorm-like normal values with
    optional large outliers)."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((B, K)).astype(np.float32) * np.float32(scale))
    if outliers > 0.0:
        mask = rng.random((B, K)) < 0.01
        x[mask] *= np.float32(outliers)
    return x


def read_tensor_u16(path: Path, offset: int, count: int) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(offset)
        return np.frombuffer(f.read(count * 2), dtype="<u2").copy()


def diff_words(a: np.ndarray, b: np.ndarray) -> dict:
    a32 = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).ravel()
    b32 = np.ascontiguousarray(b, dtype=np.float32).view(np.uint32).ravel()
    n = min(len(a32), len(b32))
    d = a32[:n] != b32[:n]
    nf = ~np.isfinite(np.ascontiguousarray(a, dtype=np.float32).ravel()[:n])
    return {"n": int(n), "bit_diffs": int(d.sum()),
            "first_index": int(np.argmax(d)) if d.any() else -1,
            "nonfinite_compared": int(nf.sum())}
