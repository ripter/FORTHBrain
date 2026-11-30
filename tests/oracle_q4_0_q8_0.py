"""Independent Python oracle for GGML Q4_0 x Q8_0 quantized dot product.

This module decodes raw Q4_0 (18 bytes/block) and Q8_0 (34 bytes/block) buffers
directly from bytes using only Python standard library (and optional NumPy
vectorized cross-check), without calling Forth or GGML decoders.

Two independent reference formulations are implemented:
  1. Elementwise decoded formulation: decode every Q4_0 and Q8_0 element into
     IEEE binary64, multiply elementwise, and sum with math.fsum.
  2. Block-integer formulation: compute exact Python-int block dot products
     sumi_b = sum(q4_j * q8_j), scale by fp64(d_x) * fp64(d_y), and sum with
     math.fsum.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

QK4_0 = 32
QK8_0 = 32
Q4_0_BLOCK_BYTES = 18  # 2-byte fp16 d + 16-byte packed nibbles
Q8_0_BLOCK_BYTES = 34  # 2-byte fp16 d + 32-byte int8 qs
COMBINED_BLOCK_BYTES = Q4_0_BLOCK_BYTES + Q8_0_BLOCK_BYTES  # 52 bytes per 32 elements

U_FP32 = 2.0 ** -24


def fp16_bits_to_float_pure(bits: int) -> float:
    """Decode IEEE 754 binary16 bit pattern to Python float (binary64) purely in Python."""
    sign = -1.0 if (bits & 0x8000) else 1.0
    exp = (bits >> 10) & 0x1F
    frac = bits & 0x03FF
    if exp == 0:
        if frac == 0:
            return math.copysign(0.0, sign)
        return sign * math.ldexp(float(frac), -24)
    if exp == 31:
        if frac == 0:
            return sign * math.inf
        return math.nan
    return sign * math.ldexp(float(1024 + frac), exp - 25)


def fp16_bytes_to_float(b0: int, b1: int) -> float:
    bits = b0 | (b1 << 8)
    return fp16_bits_to_float_pure(bits)


def float_to_fp16_bytes(val: float) -> bytes:
    return struct.pack("<e", val)


def encode_q4_0_block(d_bits_or_val: int | float, quants: Sequence[int], raw_bits: bool = False) -> bytes:
    """Pack a single Q4_0 block from 32 signed integers in [-8, 7] and an FP16 scale."""
    if len(quants) != QK4_0:
        raise ValueError(f"Q4_0 block requires {QK4_0} elements, got {len(quants)}")
    d_bytes = struct.pack("<H", int(d_bits_or_val)) if raw_bits else struct.pack("<e", float(d_bits_or_val))
    qs = bytearray(16)
    for j in range(16):
        lo = int(quants[j]) + 8
        hi = int(quants[j + 16]) + 8
        if not (0 <= lo <= 15 and 0 <= hi <= 15):
            raise ValueError(f"Q4_0 quant out of [-8, 7] at j={j}: ({quants[j]}, {quants[j+16]})")
        qs[j] = lo | (hi << 4)
    return d_bytes + bytes(qs)


def encode_q8_0_block(d_bits_or_val: int | float, quants: Sequence[int], raw_bits: bool = False) -> bytes:
    """Pack a single Q8_0 block from 32 signed integers in [-128, 127] and an FP16 scale."""
    if len(quants) != QK8_0:
        raise ValueError(f"Q8_0 block requires {QK8_0} elements, got {len(quants)}")
    d_bytes = struct.pack("<H", int(d_bits_or_val)) if raw_bits else struct.pack("<e", float(d_bits_or_val))
    qs = bytearray(32)
    for j in range(32):
        v = int(quants[j])
        if not (-128 <= v <= 127):
            raise ValueError(f"Q8_0 quant out of [-128, 127] at j={j}: {v}")
        qs[j] = v & 0xFF
    return d_bytes + bytes(qs)


def validate_buffer_lengths(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> int:
    """Validate logical length and exact byte sizes; return block count nb."""
    if n < 0 or (n % QK4_0) != 0:
        raise ValueError(f"Unsupported logical length n={n}; must be non-negative multiple of {QK4_0}")
    nb = n // QK4_0
    if len(x_bytes) != nb * Q4_0_BLOCK_BYTES:
        raise ValueError(f"Q4_0 buffer length mismatch: expected {nb * Q4_0_BLOCK_BYTES}, got {len(x_bytes)}")
    if len(y_bytes) != nb * Q8_0_BLOCK_BYTES:
        raise ValueError(f"Q8_0 buffer length mismatch: expected {nb * Q8_0_BLOCK_BYTES}, got {len(y_bytes)}")
    return nb


def decode_q4_0_block_py(block: bytes | memoryview) -> Tuple[float, List[int]]:
    if len(block) != Q4_0_BLOCK_BYTES:
        raise ValueError(f"Expected {Q4_0_BLOCK_BYTES} bytes for Q4_0 block, got {len(block)}")
    d = fp16_bytes_to_float(block[0], block[1])
    qs = [0] * 32
    for j in range(16):
        b = block[2 + j]
        qs[j] = (b & 0x0F) - 8
        qs[j + 16] = (b >> 4) - 8
    return d, qs


def decode_q8_0_block_py(block: bytes | memoryview) -> Tuple[float, List[int]]:
    if len(block) != Q8_0_BLOCK_BYTES:
        raise ValueError(f"Expected {Q8_0_BLOCK_BYTES} bytes for Q8_0 block, got {len(block)}")
    d = fp16_bytes_to_float(block[0], block[1])
    qs = [b - 256 if b >= 128 else b for b in block[2:34]]
    return d, qs


def block_idot_py(x_block: bytes | memoryview, y_block: bytes | memoryview) -> int:
    """Exact Python-integer dot product of one Q4_0 block and one Q8_0 block (unscaled)."""
    _, qx = decode_q4_0_block_py(x_block)
    _, qy = decode_q8_0_block_py(y_block)
    total = 0
    for j in range(32):
        total += qx[j] * qy[j]
    return total


def all_block_idots_py(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> List[int]:
    nb = validate_buffer_lengths(x_bytes, y_bytes, n)
    mvx, mvy = memoryview(x_bytes), memoryview(y_bytes)
    return [
        block_idot_py(
            mvx[ib * Q4_0_BLOCK_BYTES : (ib + 1) * Q4_0_BLOCK_BYTES],
            mvy[ib * Q8_0_BLOCK_BYTES : (ib + 1) * Q8_0_BLOCK_BYTES],
        )
        for ib in range(nb)
    ]


@dataclass(frozen=True)
class OracleResult:
    n: int
    nb: int
    block_ref: float
    elemwise_ref: float | None
    sum_abs_blocks: float
    sum_abs_elems: float | None
    max_abs_block_idot: int


def dot_block_fsum_py(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> Tuple[float, float, int]:
    """Formulation 2 (pure Python): exact int block dots, fp64 scales, math.fsum."""
    nb = validate_buffer_lengths(x_bytes, y_bytes, n)
    mvx, mvy = memoryview(x_bytes), memoryview(y_bytes)
    terms: List[float] = []
    abs_terms: List[float] = []
    max_idot = 0
    for ib in range(nb):
        dx, qx = decode_q4_0_block_py(mvx[ib * Q4_0_BLOCK_BYTES : (ib + 1) * Q4_0_BLOCK_BYTES])
        dy, qy = decode_q8_0_block_py(mvy[ib * Q8_0_BLOCK_BYTES : (ib + 1) * Q8_0_BLOCK_BYTES])
        sumi = 0
        for j in range(32):
            sumi += qx[j] * qy[j]
        if abs(sumi) > max_idot:
            max_idot = abs(sumi)
        term = float(sumi) * (dx * dy)
        terms.append(term)
        abs_terms.append(abs(term))
    return math.fsum(terms), math.fsum(abs_terms), max_idot


def dot_elemwise_fsum_py(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> Tuple[float, float]:
    """Formulation 1 (pure Python): dequantize every element to fp64, multiply, math.fsum."""
    nb = validate_buffer_lengths(x_bytes, y_bytes, n)
    mvx, mvy = memoryview(x_bytes), memoryview(y_bytes)
    terms: List[float] = []
    abs_terms: List[float] = []
    for ib in range(nb):
        dx, qx = decode_q4_0_block_py(mvx[ib * Q4_0_BLOCK_BYTES : (ib + 1) * Q4_0_BLOCK_BYTES])
        dy, qy = decode_q8_0_block_py(mvy[ib * Q8_0_BLOCK_BYTES : (ib + 1) * Q8_0_BLOCK_BYTES])
        for j in range(32):
            xv = qx[j] * dx
            yv = qy[j] * dy
            prod = xv * yv
            terms.append(prod)
            abs_terms.append(abs(prod))
    return math.fsum(terms), math.fsum(abs_terms)


def dot_block_fsum_np(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> Tuple[float, float, int]:
    """Fast independent NumPy decoder + exact int64 block dots + math.fsum.

    Used for validating tens of thousands of benchmark pairs and multi-million
    element vectors after being cross-checked against dot_block_fsum_py.
    """
    ref, sum_abs_blocks, _sum_abs_elems, max_idot = dot_block_and_abs_np(x_bytes, y_bytes, n)
    return ref, sum_abs_blocks, max_idot


def dot_block_and_abs_np(
    x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int
) -> Tuple[float, float, float, int]:
    """Return (ref, sum_abs_blocks, sum_abs_elems, max_abs_block_idot).

    sum_abs_elems = sum_{i=0}^{n-1} |x_decoded[i] * y_decoded[i]| is the exact
    Higham conditioning scale (matching Experiment 001's sum|xy|), which properly
    accounts for intra-block cancellation across SIMD lanes.
    """
    nb = validate_buffer_lengths(x_bytes, y_bytes, n)
    if nb == 0:
        return 0.0, 0.0, 0.0, 0
    xb = np.frombuffer(x_bytes, dtype=np.uint8).reshape(nb, Q4_0_BLOCK_BYTES)
    yb = np.frombuffer(y_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)

    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)
    dy = np.frombuffer(np.ascontiguousarray(yb[:, :2]), dtype="<f2").astype(np.float64)

    q4_raw = xb[:, 2:]  # (nb, 16) uint8
    q4_lo = (q4_raw & 0x0F).astype(np.int32) - 8
    q4_hi = (q4_raw >> 4).astype(np.int32) - 8

    q8_all = yb[:, 2:].view(np.int8).astype(np.int32)  # (nb, 32)
    q8_lo = q8_all[:, :16]
    q8_hi = q8_all[:, 16:]

    prod_lo = q4_lo * q8_lo
    prod_hi = q4_hi * q8_hi

    # Exact integer dot product per block (max magnitude 32768, fits easily in int32/int64)
    sumi = np.sum(prod_lo, axis=1, dtype=np.int64) + np.sum(prod_hi, axis=1, dtype=np.int64)
    abs_sumi = np.sum(np.abs(prod_lo), axis=1, dtype=np.int64) + np.sum(np.abs(prod_hi), axis=1, dtype=np.int64)
    max_idot = int(np.max(np.abs(sumi)))

    scale_prod = dx * dy
    terms = sumi.astype(np.float64) * scale_prod
    abs_elem_terms = abs_sumi.astype(np.float64) * np.abs(scale_prod)
    ref = math.fsum(terms.tolist())
    sum_abs_blocks = math.fsum(np.abs(terms).tolist())
    sum_abs_elems = math.fsum(abs_elem_terms.tolist())
    return ref, sum_abs_blocks, sum_abs_elems, max_idot


def dot_elemwise_fsum_np(x_bytes: bytes | memoryview, y_bytes: bytes | memoryview, n: int) -> Tuple[float, float]:
    """Independent NumPy elementwise decoded formulation for medium/large cross-checks."""
    nb = validate_buffer_lengths(x_bytes, y_bytes, n)
    if nb == 0:
        return 0.0, 0.0
    xb = np.frombuffer(x_bytes, dtype=np.uint8).reshape(nb, Q4_0_BLOCK_BYTES)
    yb = np.frombuffer(y_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)

    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)[:, None]
    dy = np.frombuffer(np.ascontiguousarray(yb[:, :2]), dtype="<f2").astype(np.float64)[:, None]

    q4_raw = xb[:, 2:]
    q4_lo = ((q4_raw & 0x0F).astype(np.int32) - 8).astype(np.float64) * dx
    q4_hi = ((q4_raw >> 4).astype(np.int32) - 8).astype(np.float64) * dx
    x_dec = np.concatenate([q4_lo, q4_hi], axis=1)

    y_dec = yb[:, 2:].view(np.int8).astype(np.float64) * dy
    prods = (x_dec * y_dec).ravel()
    return math.fsum(prods.tolist()), math.fsum(np.abs(prods).tolist())


def fp32_error_bound(nb: int, sum_abs_blocks: float, sum_abs_elems: float | None = None) -> float:
    """Predeclared finite-scale error bound for FP32-accumulating Q4_0 x Q8_0 kernels.

    Within each block, SIMD kernels split the 32 integer products into 4 lanes
    (8 products each), convert each int32 lane to FP32 (exact since |lane| <= 8192),
    multiply by fp32(d_x) * fp32(d_y) (or scale sumi by d_x then d_y in scalar),
    and accumulate across nb blocks in FP32 (u = 2^-24).

    Note: when a block has cancellation across its 4 lanes (e.g. +8000 and -8000
    yielding sumi = 0), individual lane contributions can have magnitude up to
    sum_abs_elems, so the conditioning scale uses S = max(sum_abs_blocks, sum_abs_elems)
    when sum_abs_elems is provided (or sum_abs_blocks for large-n block-level checks).

    For k = max(8, 2*nb + 8):
      - When k * u < 0.5: gamma_k = (k * u) / (1 - k * u); factor = min(4 * gamma_k, 1e-4)
      - When k * u >= 0.5: factor = 1e-4 (supplemental finite ceiling, as in Exp 001A)
    Floor is 1e-35 so FP16 subnormal scales (product ~ 2^-48 ~ 3.55e-15) are
    checked tightly while exact-zero vectors require <= 1e-35.
    """
    scale = sum_abs_blocks if sum_abs_elems is None else max(sum_abs_blocks, sum_abs_elems)
    if scale == 0.0:
        return 1e-35
    k = max(8, 2 * nb + 8)
    ku = k * U_FP32
    if ku < 0.5:
        gamma_k = ku / (1.0 - ku)
        factor = min(4.0 * gamma_k, 1e-4)
    else:
        factor = 1e-4
    return max(1e-35, factor * scale)


def fp64_error_bound(nb: int, sum_abs_blocks: float, sum_abs_elems: float | None = None) -> float:
    """Predeclared tighter error bound for FP64-accumulating scalar kernels (Forth / scalar C f64)."""
    scale = sum_abs_blocks if sum_abs_elems is None else max(sum_abs_blocks, sum_abs_elems)
    if scale == 0.0:
        return 1e-35
    u64 = 2.0 ** -53
    k = max(8, 2 * nb + 8)
    gamma_k = (k * u64) / (1.0 - k * u64)
    return max(1e-35, 16.0 * gamma_k * scale)
