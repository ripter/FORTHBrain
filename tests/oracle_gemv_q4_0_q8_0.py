"""Independent Python/NumPy oracle for Q4_0 x Q8_0 quantized matrix-vector multiplication.

Extends tests/oracle_q4_0_q8_0.py to M x K weight matrices (row-major block_q4_0)
multiplied by a shared K-element activation vector (block_q8_0), producing M FP32 outputs.

Never calls Forth or GGML decoders.
"""
from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from tests.oracle_q4_0_q8_0 import (
    Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
    QK4_0,
    dot_block_fsum_py,
    dot_elemwise_fsum_py,
    fp32_error_bound,
    fp64_error_bound,
)


def validate_gemv_dimensions(
    w_bytes: bytes | memoryview,
    x_bytes: bytes | memoryview,
    M: int,
    K: int,
) -> Tuple[int, int]:
    """Validate M, K and exact byte sizes; return (nb, row_bytes)."""
    if M < 0:
        raise ValueError(f"Unsupported negative row count M={M}")
    if K < 0 or (K % QK4_0) != 0:
        raise ValueError(f"Unsupported logical column count K={K}; must be non-negative multiple of {QK4_0}")
    nb = K // QK4_0
    row_bytes = nb * Q4_0_BLOCK_BYTES
    expected_w = M * row_bytes
    expected_x = nb * Q8_0_BLOCK_BYTES
    if len(w_bytes) != expected_w:
        raise ValueError(f"W buffer byte length mismatch: expected {expected_w}, got {len(w_bytes)}")
    if len(x_bytes) != expected_x:
        raise ValueError(f"x buffer byte length mismatch: expected {expected_x}, got {len(x_bytes)}")
    return nb, row_bytes


def gemv_oracle_py(
    w_bytes: bytes | memoryview,
    x_bytes: bytes | memoryview,
    M: int,
    K: int,
    check_elemwise: bool = False,
) -> Tuple[List[float], List[float], List[float] | None]:
    """Pure-Python row-by-row independent GEMV oracle (for small/medium fixture cross-checks).

    Returns (refs, sum_abs_blocks, sum_abs_elems_or_None).
    """
    nb, row_bytes = validate_gemv_dimensions(w_bytes, x_bytes, M, K)
    mvw, mvx = memoryview(w_bytes), memoryview(x_bytes)
    refs: List[float] = []
    sabs_b: List[float] = []
    sabs_e: List[float] | None = [] if check_elemwise else None
    for r in range(M):
        row = mvw[r * row_bytes : (r + 1) * row_bytes]
        ref, sab, _ = dot_block_fsum_py(row, mvx, K)
        refs.append(ref)
        sabs_b.append(sab)
        if check_elemwise and sabs_e is not None:
            eref, sae = dot_elemwise_fsum_py(row, mvx, K)
            tol = max(1e-35, 1e-12 * max(sab, sae))
            if abs(ref - eref) > tol:
                raise AssertionError(f"Row {r}: block_ref={ref} vs elemwise_ref={eref} exceeded {tol}")
            sabs_e.append(sae)
    return refs, sabs_b, sabs_e


def gemv_oracle_np(
    w_bytes: bytes | memoryview,
    x_bytes: bytes | memoryview,
    M: int,
    K: int,
    chunk_rows: int = 2048,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast, memory-bounded independent NumPy GEMV oracle (cross-checked against gemv_oracle_py).

    Decodes raw Q4_0 and Q8_0 bytes independently, computes exact int64 block integer
    dot products (and exact int64 absolute product sums for Higham conditioning),
    applies exact binary64 FP16 scales, and sums each row using exact math.fsum
    (or binary64 compensated/exact sum per row).

    Returns float64 arrays of shape (M,): (refs, sum_abs_blocks, sum_abs_elems).
    """
    nb, row_bytes = validate_gemv_dimensions(w_bytes, x_bytes, M, K)
    refs = np.zeros(M, dtype=np.float64)
    sabs_b = np.zeros(M, dtype=np.float64)
    sabs_e = np.zeros(M, dtype=np.float64)
    if M == 0 or nb == 0:
        return refs, sabs_b, sabs_e

    # Decode shared Q8_0 activation x once
    xb = np.frombuffer(x_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)  # (nb,)
    qx_all = xb[:, 2:].view(np.int8).astype(np.int32)  # (nb, 32)
    qx_lo = qx_all[:, :16]  # (nb, 16)
    qx_hi = qx_all[:, 16:]  # (nb, 16)

    w_u8 = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_0_BLOCK_BYTES)

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        wc = w_u8[r0:r1]  # (R, nb, 18)
        R = r1 - r0

        # Decode FP16 scales (R, nb)
        dw = np.frombuffer(np.ascontiguousarray(wc[:, :, :2]), dtype="<f2").reshape(R, nb).astype(np.float64)

        # Unpack Q4_0 split-half nibbles (R, nb, 16)
        qs = wc[:, :, 2:]
        qw_lo = (qs & 0x0F).astype(np.int32) - 8
        qw_hi = (qs >> 4).astype(np.int32) - 8

        # Exact integer products per block (max |sumi| = 32768, exact in int32/int64)
        prod_lo = qw_lo * qx_lo[None, :, :]
        prod_hi = qw_hi * qx_hi[None, :, :]
        sumi = np.sum(prod_lo, axis=2, dtype=np.int64) + np.sum(prod_hi, axis=2, dtype=np.int64)
        abs_sumi = np.sum(np.abs(prod_lo), axis=2, dtype=np.int64) + np.sum(np.abs(prod_hi), axis=2, dtype=np.int64)

        scale_prod = dw * dx[None, :]  # (R, nb)
        terms = sumi.astype(np.float64) * scale_prod
        abs_elem_terms = abs_sumi.astype(np.float64) * np.abs(scale_prod)

        # Row-wise exact math.fsum over block contributions (avoids any fp64 summation drift)
        terms_list = terms.tolist()
        abs_b_list = np.abs(terms).tolist()
        abs_e_list = abs_elem_terms.tolist()
        for i in range(R):
            refs[r0 + i] = math.fsum(terms_list[i])
            sabs_b[r0 + i] = math.fsum(abs_b_list[i])
            sabs_e[r0 + i] = math.fsum(abs_e_list[i])

    return refs, sabs_b, sabs_e


def gemv_row_fp32_bounds(nb: int, sum_abs_blocks: np.ndarray, sum_abs_elems: np.ndarray) -> np.ndarray:
    """Vectorized predeclared per-row FP32 output error bounds (matching Exp 002 exactly)."""
    n_rows = len(sum_abs_blocks)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    scale = np.maximum(sum_abs_blocks, sum_abs_elems)
    k = max(8, 2 * nb + 8)
    u = 2.0 ** -24
    ku = k * u
    factor = min(4.0 * (ku / (1.0 - ku)), 1e-4) if ku < 0.5 else 1e-4
    # Include binary32 rounding of the stored FP32 output (already covered by factor >= 8*u)
    return np.maximum(1e-35, factor * scale)


def gemv_row_fp64_to_fp32_bounds(nb: int, sum_abs_blocks: np.ndarray, sum_abs_elems: np.ndarray) -> np.ndarray:
    """Per-row error bound for FP64-accumulated scalar Forth stored into FP32 output y[r].

    Accumulation error is O(u64 * S), plus one IEEE binary32 rounding error <= 0.5*u32 * |ref|
    (with subnormal-safe floor 1e-35) when stored via sf!.
    """
    n_rows = len(sum_abs_blocks)
    if n_rows == 0:
        return np.empty(0, dtype=np.float64)
    # Use the tight FP32 single-rounding bound + FP64 accumulation bound
    scale = np.maximum(sum_abs_blocks, sum_abs_elems)
    u64 = 2.0 ** -53
    u32 = 2.0 ** -24
    k = max(8, 2 * nb + 8)
    gamma64 = (k * u64) / (1.0 - k * u64)
    return np.maximum(1e-35, (16.0 * gamma64 + 1.0 * u32) * scale)
