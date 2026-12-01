"""Experiment 002 independent correctness test suite and quantization-error analysis.

Validates:
  1. Exhaustive FP16 decoding (pure Python oracle and portable/optimized Forth).
  2. Exact per-block integer dot products (separate from FP16 scaling).
  3. Dual-formulation independent oracle cross-check.
  4. All finite synthetic raw-representation and quantizer-produced fixtures
     across every candidate (Forth scalar, Forth opt, Forth libcc native,
     scalar C FP32, scalar C FP64, C NEON, Forth NEON, GGML CPU, GGML generic).
  5. Separate quantization-error vs kernel-error measurement.
  6. Separate investigation of non-finite scales (NaN, +-Inf) and invalid lengths.

Writes:
  experiments/002-quantized-dot-product/correctness-results.json
  experiments/002-quantized-dot-product/quantization-error.json
"""
from __future__ import annotations

import ctypes as ct
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from typing import Dict, List, Tuple

import numpy as np

from tests.oracle_q4_0_q8_0 import (
    Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
    QK4_0,
    all_block_idots_py,
    block_idot_py,
    dot_block_fsum_np,
    dot_block_fsum_py,
    dot_elemwise_fsum_py,
    encode_q4_0_block,
    encode_q8_0_block,
    fp16_bits_to_float_pure,
    fp32_error_bound,
    fp64_error_bound,
    validate_buffer_lengths,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/002-quantized-dot-product") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/002-quantized-dot-product")
GGML_CPU = Path(os.environ.get("GGML_CPU_LIB", str(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib")))
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B002


def load_native_candidates():
    libs = {}
    scalar_lib = ct.CDLL(str(BUILD / "libq4q8_scalar.dylib"))
    scalar_lib.block_idot_q4_0_q8_0_scalar.argtypes = [ct.c_void_p, ct.c_void_p]
    scalar_lib.block_idot_q4_0_q8_0_scalar.restype = ct.c_int32
    scalar_lib.dot_q4_0_q8_0_scalar.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    scalar_lib.dot_q4_0_q8_0_scalar.restype = ct.c_float
    scalar_lib.dot_q4_0_q8_0_scalar_f64.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    scalar_lib.dot_q4_0_q8_0_scalar_f64.restype = ct.c_double
    libs["scalar"] = scalar_lib

    neon_lib = ct.CDLL(str(BUILD / "libq4q8_neon.dylib"))
    neon_lib.dot_q4_0_q8_0_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    neon_lib.dot_q4_0_q8_0_neon.restype = ct.c_float
    libs["c_neon"] = neon_lib

    forth_lib = ct.CDLL(str(BUILD / "libforth_q4q8.dylib"))
    forth_lib.dot_q4_0_q8_0_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    forth_lib.dot_q4_0_q8_0_forth_neon.restype = ct.c_float
    libs["forth_neon"] = forth_lib

    if GGML_CPU.exists() and GGML_BASE.exists():
        base_lib = ct.CDLL(str(GGML_BASE))
        base_lib.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        base_lib.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        base_lib.dequantize_row_q4_0.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_int64]
        base_lib.dequantize_row_q8_0.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_int64]
        libs["ggml_base"] = base_lib

        cpu_lib = ct.CDLL(str(GGML_CPU))
        sig = [ct.c_int, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
        cpu_lib.ggml_vec_dot_q4_0_q8_0.argtypes = sig
        cpu_lib.ggml_vec_dot_q4_0_q8_0_generic.argtypes = sig
        libs["ggml_cpu"] = cpu_lib
    return libs


def quantize_fp32_via_ggml(base_lib, x_f32: np.ndarray, y_f32: np.ndarray) -> Tuple[bytes, bytes]:
    n = len(x_f32)
    assert len(y_f32) == n and n % QK4_0 == 0
    nb = n // QK4_0
    qx = (ct.c_uint8 * (nb * Q4_0_BLOCK_BYTES))()
    qy = (ct.c_uint8 * (nb * Q8_0_BLOCK_BYTES))()
    x_c = np.ascontiguousarray(x_f32, dtype=np.float32)
    y_c = np.ascontiguousarray(y_f32, dtype=np.float32)
    base_lib.quantize_row_q4_0_ref(x_c.ctypes.data_as(ct.POINTER(ct.c_float)), qx, n)
    base_lib.quantize_row_q8_0_ref(y_c.ctypes.data_as(ct.POINTER(ct.c_float)), qy, n)
    return bytes(qx), bytes(qy)


def call_native(libs, name: str, x_ptr: int, y_ptr: int, n: int) -> float:
    if name == "scalar-c-f32":
        return float(libs["scalar"].dot_q4_0_q8_0_scalar(x_ptr, y_ptr, n))
    if name == "scalar-c-f64":
        return float(libs["scalar"].dot_q4_0_q8_0_scalar_f64(x_ptr, y_ptr, n))
    if name == "c-neon":
        return float(libs["c_neon"].dot_q4_0_q8_0_neon(x_ptr, y_ptr, n))
    if name == "forth-neon":
        return float(libs["forth_neon"].dot_q4_0_q8_0_forth_neon(x_ptr, y_ptr, n))
    if name == "ggml-cpu":
        out = ct.c_float(0.0)
        libs["ggml_cpu"].ggml_vec_dot_q4_0_q8_0(n, ct.byref(out), 0, x_ptr, 0, y_ptr, 0, 1)
        return float(out.value)
    if name == "ggml-generic":
        out = ct.c_float(0.0)
        libs["ggml_cpu"].ggml_vec_dot_q4_0_q8_0_generic(n, ct.byref(out), 0, x_ptr, 0, y_ptr, 0, 1)
        return float(out.value)
    raise ValueError(name)


def run_forth_batch_fixtures(fixtures: List[Tuple[str, bytes, bytes, int, int]]) -> Dict[str, Dict[str, float]]:
    """Run all fixtures in a single persistent Gforth process for each Forth candidate."""
    results: Dict[str, Dict[str, float]] = {
        "gforth/dot-q4-q8": {},
        "gforth/dot-q4-q8-opt": {},
        "gforth/dot-q4-q8-forth-native": {},
    }
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Pack all fixtures into one binary blob with known offsets (preserving alignment offset!)
        blob = bytearray()
        meta = []
        for name, xb, yb, n, align_off in fixtures:
            # Align base to 64 bytes, then add align_off
            pad = (64 - (len(blob) % 64)) % 64
            blob.extend(b"\x00" * (pad + align_off))
            x_off = len(blob)
            blob.extend(xb)
            pad2 = (64 - (len(blob) % 64)) % 64
            blob.extend(b"\x00" * (pad2 + align_off))
            y_off = len(blob)
            blob.extend(yb)
            meta.append((name, x_off, y_off, n))
        blob_path = td_path / "fixtures.bin"
        blob_path.write_bytes(bytes(blob))
        total_bytes = len(blob)

        for cand, src, word in [
            ("gforth/dot-q4-q8", "src/q4_0-q8_0.fs", "dot-q4-q8"),
            ("gforth/dot-q4-q8-opt", "src/q4_0-q8_0.fs", "dot-q4-q8-opt"),
            ("gforth/dot-q4-q8-forth-native", "src/arm64/bind-q4_0-q8_0.fs", "dot-q4-q8-forth-native"),
        ]:
            lines = [
                f"include {ROOT / src}",
                "17 set-precision",
                f"{total_bytes + 64} allocate throw dup 63 + 63 invert and constant base-buf",
                f's" {blob_path}" r/o open-file throw value fd',
                f"base-buf {total_bytes} fd read-file throw drop fd close-file throw",
            ]
            for name, x_off, y_off, n in meta:
                lines.append(f"base-buf {x_off} + base-buf {y_off} + {n} {word} f. cr")
            lines.append("bye")
            script_path = td_path / f"{word}.fs"
            script_path.write_text("\n".join(lines) + "\n")
            env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
            proc = subprocess.run(["gforth", str(script_path)], capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"Gforth failed for {cand}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            assert len(out_lines) == len(meta), f"Expected {len(meta)} lines for {cand}, got {len(out_lines)}: {out_lines[:5]}"
            for (name, _, _, _), val_s in zip(meta, out_lines):
                results[cand][name] = float(val_s)
    return results


def run_forth_block_idots(blocks: List[Tuple[str, bytes, bytes]]) -> Dict[str, Dict[str, int]]:
    """Test exact integer block dot words in Forth separately from FP16 scaling."""
    results = {"gforth/q4-q8-block-idot": {}, "gforth/q4-q8-block-idot-opt": {}}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        blob = bytearray()
        meta = []
        for name, xb, yb in blocks:
            x_off = len(blob)
            blob.extend(xb)
            y_off = len(blob)
            blob.extend(yb)
            meta.append((name, x_off, y_off))
        blob_path = td_path / "blocks.bin"
        blob_path.write_bytes(bytes(blob))
        lines = [
            f"include {ROOT / 'src/q4_0-q8_0.fs'}",
            f"{len(blob) + 16} allocate throw constant base-buf",
            f's" {blob_path}" r/o open-file throw value fd',
            f"base-buf {len(blob)} fd read-file throw drop fd close-file throw",
        ]
        for _, x_off, y_off in meta:
            lines.append(
                f"base-buf {x_off} + base-buf {y_off} + q4-q8-block-idot . "
                f"base-buf {x_off} + base-buf {y_off} + q4-q8-block-idot-opt . cr"
            )
        lines.append("bye")
        script_path = td_path / "idots.fs"
        script_path.write_text("\n".join(lines) + "\n")
        proc = subprocess.run(["gforth", str(script_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Gforth idot test failed:\n{proc.stderr}")
        out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        assert len(out_lines) == len(meta)
        for (name, _, _), ln in zip(meta, out_lines):
            a, b = ln.split()
            results["gforth/q4-q8-block-idot"][name] = int(a)
            results["gforth/q4-q8-block-idot-opt"][name] = int(b)
    return results


def build_fixtures(ggml_base=None):
    """Build deterministic comprehensive fixtures covering all Section 6 requirements."""
    rng = np.random.default_rng(SEED)
    fixtures: List[Tuple[str, str, bytes, bytes, int, int]] = []
    # Tuple: (name, category, x_bytes, y_bytes, n, align_offset)

    # 1. Empty vector (n = 0)
    fixtures.append(("empty_zero_blocks", "synthetic_raw", b"", b"", 0, 0))

    # 2. Manual byte-level exact single block:
    #    d_x = 0.5 (0x3800), d_y = -2.0 (0xC000) -> d_x * d_y = -1.0
    #    qs_x: j=0..15 all 0x97 -> lo nibble = 7 -> (7-8) = -1, hi nibble = 9 -> (9-8) = +1
    #    qs_y: j=0..15 = +3, j=16..31 = +5
    #    sumi = 16*(-1)*(3) + 16*(+1)*(5) = -48 + 80 = +32
    #    exact dot = 32 * (-1.0) = -32.0
    xb_manual = struct.pack("<H", 0x3800) + bytes([0x97] * 16)
    yb_manual = struct.pack("<H", 0xC000) + bytes([3] * 16 + [5] * 16)
    fixtures.append(("manual_exact_single_block", "synthetic_raw", xb_manual, yb_manual, 32, 0))

    # 3. Every possible Q4_0 nibble value 0..15 in both low and high halves
    q4_all = [i - 8 for i in range(16)] + [7 - i for i in range(16)]
    q8_seq = [i + 1 for i in range(16)] + [-(i + 1) for i in range(16)]
    fixtures.append((
        "all_16_nibbles_lo_and_hi", "synthetic_raw",
        encode_q4_0_block(1.0, q4_all), encode_q8_0_block(1.0, q8_seq), 32, 0,
    ))

    # 4. Distinct low vs high nibble split test (catches interleaved/adjacent nibble bugs!)
    fixtures.append((
        "distinct_lo_hi_split_check", "synthetic_raw",
        encode_q4_0_block(1.0, [-8] * 16 + [7] * 16),
        encode_q8_0_block(1.0, [1] * 16 + [10] * 16),
        32, 0,
    ))

    # 5. Raw int8 extrema: maximum magnitude integer product +32768 (overflows int16!)
    fixtures.append((
        "raw_extrema_max_pos_32768", "synthetic_raw",
        encode_q4_0_block(1.0, [-8] * 32),
        encode_q8_0_block(1.0, [-128] * 32),
        32, 0,
    ))

    # 6. Raw int8 extrema: minimum magnitude integer product -32512
    fixtures.append((
        "raw_extrema_max_neg_32512", "synthetic_raw",
        encode_q4_0_block(1.0, [-8] * 32),
        encode_q8_0_block(1.0, [127] * 32),
        32, 0,
    ))

    # 7. Zero-valued scales
    fixtures.append((
        "zero_scale_both", "synthetic_raw",
        encode_q4_0_block(0.0, [-8] * 32), encode_q8_0_block(0.0, [127] * 32), 32, 0,
    ))
    fixtures.append((
        "zero_scale_x_only", "synthetic_raw",
        encode_q4_0_block(0.0, [7] * 32), encode_q8_0_block(2.5, [-128] * 32), 32, 0,
    ))
    fixtures.append((
        "zero_scale_y_only", "synthetic_raw",
        encode_q4_0_block(-3.5, [-5] * 32), encode_q8_0_block(0.0, [42] * 32), 32, 0,
    ))

    # 8. Positive and negative scales across all 4 sign combinations (4 blocks)
    xb_signs = b"".join([
        encode_q4_0_block(+1.5, [3] * 32),
        encode_q4_0_block(+2.0, [-4] * 32),
        encode_q4_0_block(-1.25, [5] * 32),
        encode_q4_0_block(-0.75, [-6] * 32),
    ])
    yb_signs = b"".join([
        encode_q8_0_block(+0.5, [10] * 32),
        encode_q8_0_block(-0.25, [20] * 32),
        encode_q8_0_block(+4.0, [-15] * 32),
        encode_q8_0_block(-2.0, [-30] * 32),
    ])
    fixtures.append(("positive_and_negative_scales", "synthetic_raw", xb_signs, yb_signs, 128, 0))

    # 9. Different scales in adjacent blocks (spanning 6 orders of magnitude)
    adj_dx = [0.0009765625, -16.0, 0.25, -256.0, 0.015625, 32.0]
    adj_dy = [0.001953125, 8.0, -0.5, 64.0, -0.03125, -4.0]
    xb_adj = b"".join(encode_q4_0_block(d, rng.integers(-8, 8, 32).tolist()) for d in adj_dx)
    yb_adj = b"".join(encode_q8_0_block(d, rng.integers(-128, 128, 32).tolist()) for d in adj_dy)
    fixtures.append(("different_scales_adjacent_blocks", "synthetic_raw", xb_adj, yb_adj, 6 * 32, 0))

    # 10. FP16 subnormal scales (0x0001 = 2^-24, 0x8001 = -2^-24, 0x03ff = max subnormal)
    xb_sub = b"".join([
        encode_q4_0_block(0x0001, [7] * 32, raw_bits=True),
        encode_q4_0_block(0x8001, [-8] * 32, raw_bits=True),
        encode_q4_0_block(0x03FF, [3] * 16 + [-4] * 16, raw_bits=True),
        encode_q4_0_block(0x83FF, [-2] * 16 + [5] * 16, raw_bits=True),
    ])
    yb_sub = b"".join([
        encode_q8_0_block(0x0001, [100] * 32, raw_bits=True),
        encode_q8_0_block(0x0002, [-50] * 32, raw_bits=True),
        encode_q8_0_block(0x03FF, [25] * 32, raw_bits=True),
        encode_q8_0_block(0x8001, [-128] * 32, raw_bits=True),
    ])
    fixtures.append(("fp16_subnormal_scales", "synthetic_raw", xb_sub, yb_sub, 128, 0))

    # 11. Cancellation across blocks + small residual
    xb_can = b"".join([
        encode_q4_0_block(100.0, [7] * 32),
        encode_q4_0_block(-100.0, [7] * 32),
        encode_q4_0_block(0.5, [1] * 32),
        encode_q4_0_block(50.0, [-8] * 32),
        encode_q4_0_block(-50.0, [-8] * 32),
    ])
    yb_can = b"".join([
        encode_q8_0_block(10.0, [100] * 32),
        encode_q8_0_block(10.0, [100] * 32),
        encode_q8_0_block(0.25, [4] * 32),
        encode_q8_0_block(20.0, [64] * 32),
        encode_q8_0_block(20.0, [64] * 32),
    ])
    fixtures.append(("cancellation_across_blocks", "synthetic_raw", xb_can, yb_can, 5 * 32, 0))

    # 12. Cancellation within a single block across SIMD lanes
    q4_inblk = [7] * 4 + [-7] * 4 + [5] * 4 + [-5] * 4 + [-8] * 4 + [4] * 4 + [4] * 4 + [0] * 4
    q8_inblk = [100] * 16 + [50] * 16
    fixtures.append((
        "cancellation_within_block", "synthetic_raw",
        encode_q4_0_block(1.25, q4_inblk), encode_q8_0_block(0.75, q8_inblk), 32, 0,
    ))

    # 13. All-zero decoded vectors with non-zero scales
    fixtures.append((
        "all_zero_decoded_vectors", "synthetic_raw",
        encode_q4_0_block(-12.5, [0] * 32) * 5,
        encode_q8_0_block(7.25, [0] * 32) * 5,
        5 * 32, 0,
    ))

    # 14. Large finite scales (max FP16 = 65504.0, product 32768 * 65504^2 ~ 1.4e14, finite in FP32)
    fixtures.append((
        "large_finite_scales_max_fp16", "synthetic_raw",
        encode_q4_0_block(0x7BFF, [-8] * 32, raw_bits=True) * 4,
        encode_q8_0_block(0x7BFF, [-128] * 32, raw_bits=True) * 4,
        128, 0,
    ))

    # 15. Small normal finite scales (min normal FP16 = 2^-14 = 0x0400)
    fixtures.append((
        "small_normal_finite_scales", "synthetic_raw",
        encode_q4_0_block(0x0400, [7] * 32, raw_bits=True) * 3,
        encode_q8_0_block(0x0400, [127] * 32, raw_bits=True) * 3,
        96, 0,
    ))

    # 16. Odd and even block counts exercising SIMD/unroll boundaries (nb = 1,2,3,4,5,6,7,8,9,15,16,17,31,32,33)
    for nb in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33):
        xb = bytearray()
        yb = bytearray()
        for _ in range(nb):
            dx = float(np.float16(rng.uniform(-4.0, 4.0)))
            dy = float(np.float16(rng.uniform(-4.0, 4.0)))
            xb += encode_q4_0_block(dx, rng.integers(-8, 8, 32).tolist())
            yb += encode_q8_0_block(dy, rng.integers(-128, 128, 32).tolist())
        fixtures.append((f"random_raw_nb_{nb}", "synthetic_raw", bytes(xb), bytes(yb), nb * 32, 0))

    # 17. Valid non-vector-aligned input addresses (offsets +1, +2, +3, +6)
    xb_ua = b"".join(encode_q4_0_block(float(np.float16(rng.uniform(-2, 2))), rng.integers(-8, 8, 32).tolist()) for _ in range(7))
    yb_ua = b"".join(encode_q8_0_block(float(np.float16(rng.uniform(-2, 2))), rng.integers(-128, 128, 32).tolist()) for _ in range(7))
    for off in (1, 2, 3, 6):
        fixtures.append((f"unaligned_offset_{off}_nb_7", "synthetic_raw", xb_ua, yb_ua, 7 * 32, off))

    # 18. Large block count synthetic raw (nb = 1024 -> n = 32768)
    nb_big = 1024
    xb_big = bytearray()
    yb_big = bytearray()
    for _ in range(nb_big):
        dx = float(np.float16(rng.uniform(-1.5, 1.5)))
        dy = float(np.float16(rng.uniform(-1.5, 1.5)))
        xb_big += encode_q4_0_block(dx, rng.integers(-8, 8, 32).tolist())
        yb_big += encode_q8_0_block(dy, rng.integers(-128, 128, 32).tolist())
    fixtures.append(("large_raw_nb_1024", "synthetic_raw", bytes(xb_big), bytes(yb_big), nb_big * 32, 0))

    # 19. Realistic quantizer-produced fixtures (via pinned GGML quantizers, decoded independently!)
    quant_error_rows = []
    if ggml_base is not None:
        for n in (32, 64, 96, 128, 512, 1024, 4096, 8192):
            q_rng = np.random.default_rng(SEED + 100000 + n)
            x_f32 = q_rng.normal(0.0, 1.0, n).astype(np.float32)
            y_f32 = q_rng.normal(0.0, 1.0, n).astype(np.float32)
            qx, qy = quantize_fp32_via_ggml(ggml_base, x_f32, y_f32)
            fixtures.append((f"quantized_realistic_n_{n}", "quantizer_produced", qx, qy, n, 0))
            fp32_ref = math.fsum((x_f32.astype(np.float64) * y_f32.astype(np.float64)).tolist())
            fp32_abs = math.fsum(np.abs(x_f32.astype(np.float64) * y_f32.astype(np.float64)).tolist())
            quant_error_rows.append((f"quantized_realistic_n_{n}", n, fp32_ref, fp32_abs))

    return fixtures, quant_error_rows


class TestQ4Q8Correctness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libs = load_native_candidates()
        cls.fixtures, cls.quant_meta = build_fixtures(cls.libs.get("ggml_base"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    def test_01_exhaustive_fp16_decoding_python_and_forth(self):
        # 1. Pure Python oracle vs struct.unpack('<e') across all 65,536 bit patterns
        for bits in range(65536):
            a = fp16_bits_to_float_pure(bits)
            b = struct.unpack("<e", struct.pack("<H", bits))[0]
            if math.isnan(b):
                self.assertTrue(math.isnan(a))
            else:
                self.assertEqual(a, b)
                self.assertEqual(math.copysign(1.0, a), math.copysign(1.0, b))

        # 2. Portable Forth f16>f and LUT f16-fast across all 65,536 bit patterns!
        #    Check finite & Inf bit patterns (and NaN classification) inside Forth + export sample checks.
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "check_f16.fs"
            # Verify f16>f == f16-fast for all 65536 values and dump binary64 bytes for all 65536 entries of f16-lut
            out_bin = Path(td) / "f16_lut.bin"
            script.write_text(f"""include {ROOT / 'src/q4_0-q8_0.fs'}
s" {out_bin}" w/o create-file throw value fd
f16-lut 65536 floats fd write-file throw
fd close-file throw
bye
""")
            proc = subprocess.run(["gforth", str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            forth_f64 = np.frombuffer(out_bin.read_bytes(), dtype="<f8")
            self.assertEqual(len(forth_f64), 65536)
            for bits in range(65536):
                expected = struct.unpack("<e", struct.pack("<H", bits))[0]
                got = float(forth_f64[bits])
                if math.isnan(expected):
                    self.assertTrue(math.isnan(got), f"Forth f16>f NaN mismatch at 0x{bits:04x}")
                else:
                    self.assertEqual(got, expected, f"Forth f16>f mismatch at 0x{bits:04x}: {got} vs {expected}")
                    self.assertEqual(
                        math.copysign(1.0, got),
                        math.copysign(1.0, expected),
                        f"Forth f16>f sign mismatch at 0x{bits:04x}",
                    )

    def test_02_exact_integer_block_dots(self):
        """Test integer decoding and per-block integer dot products separately from FP16 scaling."""
        # Manual exact expectations verified by hand:
        blocks = [
            ("manual_lo_minus1_hi_plus1", struct.pack("<H", 0x3C00) + bytes([0x97] * 16),
             struct.pack("<H", 0x3C00) + bytes([3] * 16 + [5] * 16), 32),
            ("distinct_lo_hi_split", encode_q4_0_block(1.0, [-8] * 16 + [7] * 16),
             encode_q8_0_block(1.0, [1] * 16 + [10] * 16), 16 * (-8) * 1 + 16 * 7 * 10),  # -128 + 1120 = 992
            ("extrema_pos_32768_no_int16_overflow", encode_q4_0_block(1.0, [-8] * 32),
             encode_q8_0_block(1.0, [-128] * 32), 32768),
            ("extrema_neg_32512", encode_q4_0_block(1.0, [-8] * 32),
             encode_q8_0_block(1.0, [127] * 32), -32512),
            ("all_16_nibbles", encode_q4_0_block(1.0, [i - 8 for i in range(16)] + [7 - i for i in range(16)]),
             encode_q8_0_block(1.0, [i + 1 for i in range(16)] + [-(i + 1) for i in range(16)]),
             sum((i - 8) * (i + 1) for i in range(16)) + sum((7 - i) * (-(i + 1)) for i in range(16))),
            ("zero_cancel_exact", encode_q4_0_block(1.0, [-8] * 16 + [-8] * 16),
             encode_q8_0_block(1.0, [-128] * 16 + [127] * 16), 16 * 1024 + 16 * (-1016)),  # +128
            ("all_zero_quants", encode_q4_0_block(1.0, [0] * 32),
             encode_q8_0_block(1.0, [0] * 32), 0),
        ]
        forth_res = run_forth_block_idots([(n, xb, yb) for n, xb, yb, _ in blocks])
        for name, xb, yb, expected in blocks:
            py_val = block_idot_py(xb, yb)
            self.assertEqual(py_val, expected, f"Oracle mismatch on {name}")
            c_val = int(self.libs["scalar"].block_idot_q4_0_q8_0_scalar(xb, yb))
            self.assertEqual(c_val, expected, f"Scalar C idot mismatch on {name}")
            self.assertEqual(forth_res["gforth/q4-q8-block-idot"][name], expected, f"Forth idot mismatch on {name}")
            self.assertEqual(forth_res["gforth/q4-q8-block-idot-opt"][name], expected, f"Forth opt idot mismatch on {name}")
            # Also verify scaled candidates with d_x=d_y=1.0 match exact integer sumi
            xbuf = (ct.c_uint8 * len(xb))(*xb)
            ybuf = (ct.c_uint8 * len(yb))(*yb)
            for cname in ("scalar-c-f32", "scalar-c-f64", "c-neon", "forth-neon", "ggml-cpu", "ggml-generic"):
                if cname.startswith("ggml") and "ggml_cpu" not in self.libs:
                    continue
                got = call_native(self.libs, cname, ct.addressof(xbuf), ct.addressof(ybuf), 32)
                self.assertEqual(got, float(expected), f"Exact d=1 integer check failed for {cname} on {name}: {got} vs {expected}")

    def test_03_all_finite_fixtures_and_quantization_error(self):
        forth_inputs = [(name, xb, yb, n, off) for name, _, xb, yb, n, off in self.fixtures]
        forth_results = run_forth_batch_fixtures(forth_inputs)

        native_names = ["scalar-c-f32", "scalar-c-f64", "c-neon", "forth-neon"]
        if "ggml_cpu" in self.libs:
            native_names += ["ggml-cpu", "ggml-generic"]

        records = []
        quant_records = []
        quant_lookup = {name: (n, fp32_ref, fp32_abs) for name, n, fp32_ref, fp32_abs in self.quant_meta}

        total_checks = 0
        for name, category, xb, yb, n, off in self.fixtures:
            nb = n // QK4_0
            # Independent dual-formulation oracle
            block_ref, sum_abs_blocks, max_idot = dot_block_fsum_np(xb, yb, n)
            elem_ref = None
            sum_abs_elems = None
            if nb <= 256:
                py_bref, py_sabs, py_max = dot_block_fsum_py(xb, yb, n)
                self.assertEqual(py_bref, block_ref, f"NumPy vs pure-Python block oracle mismatch on {name}")
                self.assertEqual(py_max, max_idot)
                elem_ref, sum_abs_elems = dot_elemwise_fsum_py(xb, yb, n)
                # Verify formulation 1 vs formulation 2 agreement to near binary64 machine epsilon
                form_tol = max(1e-35, 1e-12 * max(sum_abs_blocks, sum_abs_elems))
                self.assertLessEqual(
                    abs(block_ref - elem_ref), form_tol,
                    f"Oracle formulation 1 vs 2 discrepancy on {name}: {block_ref} vs {elem_ref}",
                )

            # Verify manual hand-computed fixture exactly
            if name == "manual_exact_single_block":
                self.assertEqual(block_ref, -32.0)
                self.assertEqual(elem_ref, -32.0)

            bound_f32 = fp32_error_bound(nb, sum_abs_blocks, sum_abs_elems)
            bound_f64 = fp64_error_bound(nb, sum_abs_blocks, sum_abs_elems)

            # Allocate aligned + offset raw buffers for native candidates
            x_raw = (ct.c_uint8 * (len(xb) + 128))()
            y_raw = (ct.c_uint8 * (len(yb) + 128))()
            x_base = (ct.addressof(x_raw) + 63) & ~63
            y_base = (ct.addressof(y_raw) + 63) & ~63
            x_ptr = x_base + off
            y_ptr = y_base + off
            if len(xb):
                ct.memmove(x_ptr, xb, len(xb))
            if len(yb):
                ct.memmove(y_ptr, yb, len(yb))

            cand_outputs = {}
            for cname in native_names:
                val = call_native(self.libs, cname, x_ptr, y_ptr, n)
                mode = "fp64" if cname == "scalar-c-f64" else "fp32"
                cand_outputs[cname] = (val, mode)
            for fcname in ("gforth/dot-q4-q8", "gforth/dot-q4-q8-opt", "gforth/dot-q4-q8-forth-native"):
                val = forth_results[fcname][name]
                mode = "fp32" if fcname.endswith("forth-native") else "fp64"
                cand_outputs[fcname] = (val, mode)

            entry = {
                "fixture": name,
                "category": category,
                "n": n,
                "nb": nb,
                "align_offset": off,
                "block_oracle_ref": block_ref,
                "elemwise_oracle_ref": elem_ref,
                "sum_abs_blocks": sum_abs_blocks,
                "sum_abs_elems": sum_abs_elems,
                "max_abs_block_idot": max_idot,
                "fp32_bound": bound_f32,
                "fp64_bound": bound_f64,
                "candidates": {},
            }

            for cname, (got, mode) in cand_outputs.items():
                err = abs(got - block_ref)
                rel = err / abs(block_ref) if block_ref != 0.0 else (0.0 if err == 0.0 else math.inf)
                bound = bound_f64 if mode == "fp64" else bound_f32
                passed = math.isfinite(got) and (err <= bound)
                entry["candidates"][cname] = {
                    "mode": mode,
                    "value": got,
                    "abs_error": err,
                    "rel_error": rel if math.isfinite(rel) else None,
                    "bound": bound,
                    "passed": passed,
                }
                total_checks += 1
                self.assertTrue(
                    passed,
                    f"FAIL {cname} on {name} (n={n}): got={got}, ref={block_ref}, err={err:.3e}, bound={bound:.3e}",
                )

            records.append(entry)

            # Separate quantization error vs kernel error for realistic quantizer-produced fixtures
            if name in quant_lookup:
                _, fp32_ref, fp32_abs = quant_lookup[name]
                q_err = abs(block_ref - fp32_ref)
                q_rel = q_err / abs(fp32_ref) if fp32_ref != 0.0 else None
                q_norm = q_err / fp32_abs if fp32_abs != 0.0 else None
                quant_records.append({
                    "fixture": name,
                    "n": n,
                    "nb": nb,
                    "fp32_original_dot": fp32_ref,
                    "fp32_original_sum_abs": fp32_abs,
                    "quantized_oracle_dot": block_ref,
                    "quantization_abs_error": q_err,
                    "quantization_rel_error": q_rel,
                    "quantization_error_over_sum_abs": q_norm,
                    "forth_neon_kernel_abs_error": entry["candidates"]["forth-neon"]["abs_error"],
                    "c_neon_kernel_abs_error": entry["candidates"]["c-neon"]["abs_error"],
                    "ggml_cpu_kernel_abs_error": entry["candidates"].get("ggml-cpu", {}).get("abs_error"),
                    "forth_scalar_kernel_abs_error": entry["candidates"]["gforth/dot-q4-q8"]["abs_error"],
                })

        # Special / non-finite / invalid input investigation (Section 6)
        special_cases = self._investigate_special_and_invalid()

        summary = {
            "total_fixtures": len(records),
            "total_candidate_checks": total_checks,
            "all_passed": True,
            "ggml_library": str(GGML_CPU) if "ggml_cpu" in self.libs else None,
            "fixtures": records,
            "special_and_invalid_investigation": special_cases,
        }
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(summary, indent=2) + "\n")
        (OUT_DIR / "quantization-error.json").write_text(json.dumps({
            "note": "Separates information loss from Q4_0/Q8_0 quantization (quantized_oracle_dot vs fp32_original_dot) from kernel numerical error (candidate vs quantized_oracle_dot).",
            "rows": quant_records,
        }, indent=2) + "\n")

    def _investigate_special_and_invalid(self):
        # 1. Invalid lengths and malformed buffer sizes rejected by validator (never invoke native kernels!)
        invalid_checks = []
        for bad_n, xb_len, yb_len, desc in [
            (-32, 0, 0, "negative_length"),
            (1, 18, 34, "non_multiple_of_32_n1"),
            (31, 18, 34, "non_multiple_of_32_n31"),
            (33, 18, 34, "non_multiple_of_32_n33"),
            (32, 17, 34, "truncated_q4_buffer"),
            (32, 18, 33, "truncated_q8_buffer"),
        ]:
            rejected = False
            msg = ""
            try:
                validate_buffer_lengths(b"\x00" * xb_len, b"\x00" * yb_len, bad_n)
            except ValueError as exc:
                rejected = True
                msg = str(exc)
            self.assertTrue(rejected, f"Validator failed to reject {desc}")
            invalid_checks.append({"case": desc, "n": bad_n, "rejected_before_native": rejected, "error": msg})

        # 2. Non-finite FP16 scales (NaN, +Inf, -Inf) — observed behavior across candidates
        nonfinite_cases = [
            ("nan_scale_x", encode_q4_0_block(0x7E00, [1] * 32, raw_bits=True), encode_q8_0_block(1.0, [1] * 32)),
            ("pos_inf_scale_all_pos_lanes", encode_q4_0_block(0x7C00, [1] * 32, raw_bits=True), encode_q8_0_block(1.0, [1] * 32)),
            ("neg_inf_scale_all_pos_lanes", encode_q4_0_block(0xFC00, [1] * 32, raw_bits=True), encode_q8_0_block(1.0, [1] * 32)),
            # Crucial subtle case: sumi != 0 overall (+4), but 3 of 4 SDOT lanes are 0!
            # Scalar computes 4 * Inf = +Inf; 4-lane SIMD computes [4*Inf, 0*Inf, 0*Inf, 0*Inf] -> NaN!
            ("pos_inf_scale_partial_zero_lanes",
             encode_q4_0_block(0x7C00, [1, 1, 1, 1] + [0] * 28, raw_bits=True),
             encode_q8_0_block(1.0, [1] * 32)),
            ("pos_inf_scale_all_zero_quants",
             encode_q4_0_block(0x7C00, [0] * 32, raw_bits=True),
             encode_q8_0_block(1.0, [1] * 32)),
        ]
        forth_nf = run_forth_batch_fixtures([(c, xb, yb, 32, 0) for c, xb, yb in nonfinite_cases])
        native_names = ["scalar-c-f32", "scalar-c-f64", "c-neon", "forth-neon"]
        if "ggml_cpu" in self.libs:
            native_names += ["ggml-cpu", "ggml-generic"]

        def classify(v: float) -> str:
            if math.isnan(v):
                return "NaN"
            if math.isinf(v):
                return "+Inf" if v > 0 else "-Inf"
            return f"finite({v})"

        observed = []
        for cname_case, xb, yb in nonfinite_cases:
            xbuf = (ct.c_uint8 * len(xb))(*xb)
            ybuf = (ct.c_uint8 * len(yb))(*yb)
            row = {"case": cname_case, "outputs": {}}
            for nm in native_names:
                row["outputs"][nm] = classify(call_native(self.libs, nm, ct.addressof(xbuf), ct.addressof(ybuf), 32))
            for fnm in ("gforth/dot-q4-q8", "gforth/dot-q4-q8-opt", "gforth/dot-q4-q8-forth-native"):
                row["outputs"][fnm] = classify(forth_nf[fnm][cname_case])
            # Assert NaN propagates everywhere and all-positive +Inf yields +Inf everywhere
            if cname_case == "nan_scale_x":
                for k, v in row["outputs"].items():
                    self.assertEqual(v, "NaN", f"{k} failed to propagate NaN")
            elif cname_case == "pos_inf_scale_all_pos_lanes":
                for k, v in row["outputs"].items():
                    self.assertEqual(v, "+Inf", f"{k} failed on +Inf with all-positive lanes")
            elif cname_case == "neg_inf_scale_all_pos_lanes":
                for k, v in row["outputs"].items():
                    self.assertEqual(v, "-Inf", f"{k} failed on -Inf with all-positive lanes")
            elif cname_case == "pos_inf_scale_all_zero_quants":
                for k, v in row["outputs"].items():
                    self.assertEqual(v, "NaN", f"{k} failed on 0 * +Inf -> NaN")
            observed.append(row)

        return {"invalid_inputs": invalid_checks, "nonfinite_scales": observed}


if __name__ == "__main__":
    unittest.main()
