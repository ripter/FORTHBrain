"""Experiment 003 independent correctness test suite for Q4_0 x Q8_0 GEMV (y = W x).

Validates every Forth, C, and pinned GGML candidate against the independent
Python/NumPy oracle (tests/oracle_gemv_q4_0_q8_0.py) across:
  - Zero rows (M=0) and zero columns (K=0)
  - Single-row, single-block, odd row counts, odd block counts, 2/4-row grouping boundaries
  - Distinct adjacent-row patterns (catches row-stride or lane-swap bugs)
  - Negative scales, FP16 subnormal scales, raw integer extrema (+32768, -32512), cancellation
  - Valid unaligned input addresses (+1, +2, +3 bytes)
  - Large synthetic and realistic GGML-quantized matrices
  - Sentinel guard bytes before and after output buffer y (no out-of-bounds writes)
  - Input immutability (W and x SHA256 unchanged after execution)
  - Invalid dimension rejection prior to native invocation

Writes:
  experiments/003-matrix-vector/correctness-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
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
    encode_q4_0_block,
    encode_q8_0_block,
)
from tests.oracle_gemv_q4_0_q8_0 import (
    gemv_oracle_np,
    gemv_oracle_py,
    gemv_row_fp32_bounds,
    gemv_row_fp64_to_fp32_bounds,
    validate_gemv_dimensions,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/003-matrix-vector") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/003-matrix-vector")
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B003
GUARD_BYTES = 64
GUARD_BYTE = 0xA5


def load_gemv_libraries():
    libs = {}
    sig_gemv = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t]

    forth_lib = ct.CDLL(str(BUILD / "libforth_gemv_q4q8.dylib"))
    for fn in ("gemv_q4_0_q8_0_forth_rowloop", "gemv_q4_0_q8_0_forth_fused2", "gemv_q4_0_q8_0_forth_fused4"):
        getattr(forth_lib, fn).argtypes = sig_gemv
        getattr(forth_lib, fn).restype = None
    libs["forth"] = forth_lib

    c_lib = ct.CDLL(str(BUILD / "libc_gemv_q4q8.dylib"))
    for fn in ("gemv_q4_0_q8_0_c_dot_loop", "gemv_q4_0_q8_0_c_rowloop", "gemv_q4_0_q8_0_c_fused4"):
        getattr(c_lib, fn).argtypes = sig_gemv
        getattr(c_lib, fn).restype = None
    libs["c"] = c_lib

    ggml_drv_path = BUILD / "libggml_gemv_driver.dylib"
    if ggml_drv_path.exists() and GGML_BASE.exists():
        base_lib = ct.CDLL(str(GGML_BASE))
        base_lib.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        base_lib.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        libs["ggml_base"] = base_lib

        drv = ct.CDLL(str(ggml_drv_path))
        drv.ggml_gemv_vecdot_loop.argtypes = sig_gemv
        drv.ggml_gemv_vecdot_loop.restype = None
        drv.ggml_gemv_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int]
        drv.ggml_gemv_plan_create.restype = ct.c_void_p
        drv.ggml_gemv_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float)]
        drv.ggml_gemv_plan_run.restype = None
        drv.ggml_gemv_plan_destroy.argtypes = [ct.c_void_p]
        drv.ggml_gemv_plan_destroy.restype = None
        drv.ggml_quantize_x_q8_0.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
        drv.ggml_quantize_x_q8_0.restype = None
        libs["ggml_drv"] = drv

    return libs


def quantize_matrix_via_ggml(base_lib, W_f32: np.ndarray, x_f32: np.ndarray) -> Tuple[bytes, bytes]:
    M, K = W_f32.shape
    assert K % QK4_0 == 0 and len(x_f32) == K
    nb = K // QK4_0
    qw = (ct.c_uint8 * (M * nb * Q4_0_BLOCK_BYTES))()
    qx = (ct.c_uint8 * (nb * Q8_0_BLOCK_BYTES))()
    wc = np.ascontiguousarray(W_f32, dtype=np.float32)
    xc = np.ascontiguousarray(x_f32, dtype=np.float32)
    if M * K > 0:
        base_lib.quantize_row_q4_0_ref(wc.ctypes.data_as(ct.POINTER(ct.c_float)), qw, M * K)
    if K > 0:
        base_lib.quantize_row_q8_0_ref(xc.ctypes.data_as(ct.POINTER(ct.c_float)), qx, K)
    return bytes(qw), bytes(qx)


def call_native_guarded(libs, cname: str, w_bytes: bytes, x_bytes: bytes, M: int, K: int, align_off: int) -> np.ndarray:
    """Invoke a native GEMV candidate with sentinel guards around y and immutability check on W/x."""
    w_raw = (ct.c_uint8 * (len(w_bytes) + 128))()
    x_raw = (ct.c_uint8 * (len(x_bytes) + 128))()
    w_ptr = ((ct.addressof(w_raw) + 63) & ~63) + align_off
    x_ptr = ((ct.addressof(x_raw) + 63) & ~63) + align_off
    if len(w_bytes):
        ct.memmove(w_ptr, w_bytes, len(w_bytes))
    if len(x_bytes):
        ct.memmove(x_ptr, x_bytes, len(x_bytes))

    w_sha_before = hashlib.sha256(ct.string_at(w_ptr, len(w_bytes))).hexdigest()
    x_sha_before = hashlib.sha256(ct.string_at(x_ptr, len(x_bytes))).hexdigest()

    # Guarded output buffer: [64 guard bytes][4*M output bytes][64 guard bytes]
    out_bytes = 4 * M
    y_raw = (ct.c_uint8 * (GUARD_BYTES + out_bytes + GUARD_BYTES))()
    ct.memset(y_raw, GUARD_BYTE, len(y_raw))
    y_ptr = ct.cast(ct.addressof(y_raw) + GUARD_BYTES, ct.POINTER(ct.c_float))

    if cname == "forth-rowloop":
        libs["forth"].gemv_q4_0_q8_0_forth_rowloop(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "forth-fused2":
        libs["forth"].gemv_q4_0_q8_0_forth_fused2(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "forth-fused4":
        libs["forth"].gemv_q4_0_q8_0_forth_fused4(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "c-dot-loop":
        libs["c"].gemv_q4_0_q8_0_c_dot_loop(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "c-rowloop":
        libs["c"].gemv_q4_0_q8_0_c_rowloop(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "c-fused4":
        libs["c"].gemv_q4_0_q8_0_c_fused4(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "ggml-vecdot-loop":
        libs["ggml_drv"].ggml_gemv_vecdot_loop(w_ptr, x_ptr, y_ptr, M, K)
    elif cname == "ggml-mulmat-q8":
        if M == 0 or K == 0:
            # GGML does not support zero-dimension tensors in ggml_new_tensor_2d
            return np.zeros(M, dtype=np.float32)
        plan = libs["ggml_drv"].ggml_gemv_plan_create(M, K, 0)
        assert plan is not None
        try:
            libs["ggml_drv"].ggml_gemv_plan_run(plan, w_ptr, x_ptr, y_ptr)
        finally:
            libs["ggml_drv"].ggml_gemv_plan_destroy(plan)
    else:
        raise ValueError(cname)

    # Verify sentinel guards untouched (no out-of-bounds write before or after y)
    pre_guard = bytes(y_raw[:GUARD_BYTES])
    post_guard = bytes(y_raw[GUARD_BYTES + out_bytes :])
    assert pre_guard == bytes([GUARD_BYTE] * GUARD_BYTES), f"{cname}: pre-guard corrupted!"
    assert post_guard == bytes([GUARD_BYTE] * GUARD_BYTES), f"{cname}: post-guard corrupted!"

    # Verify W and x were not mutated
    assert hashlib.sha256(ct.string_at(w_ptr, len(w_bytes))).hexdigest() == w_sha_before, f"{cname}: W mutated!"
    assert hashlib.sha256(ct.string_at(x_ptr, len(x_bytes))).hexdigest() == x_sha_before, f"{cname}: x mutated!"

    if M == 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(bytes(y_raw[GUARD_BYTES : GUARD_BYTES + out_bytes]), dtype="<f4").copy()


def run_forth_gemv_fixtures(fixtures: List[Tuple[str, bytes, bytes, int, int, int]]) -> Dict[str, Dict[str, np.ndarray]]:
    """Run all fixtures in persistent Gforth processes with sentinel guard checks."""
    cand_defs = [
        ("gforth/gemv-scalar", "gemv-q4-q8-scalar", False),
        ("gforth/gemv-opt", "gemv-q4-q8-opt", False),
        ("gforth/gemv-forth-orch", "gemv-q4-q8-forth-orch", True),
        ("gforth/gemv-forth-rowloop", "gemv-q4-q8-forth-rowloop", True),
        ("gforth/gemv-forth-fused2", "gemv-q4-q8-forth-fused2", True),
        ("gforth/gemv-forth-fused4", "gemv-q4-q8-forth-fused4", True),
    ]
    results: Dict[str, Dict[str, np.ndarray]] = {c[0]: {} for c in cand_defs}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_blob = bytearray()
        meta = []
        total_out_bytes = 0
        for name, wb, xb, M, K, align_off in fixtures:
            pad1 = (64 - (len(in_blob) % 64)) % 64
            in_blob.extend(b"\x00" * (pad1 + align_off))
            w_off = len(in_blob)
            in_blob.extend(wb)
            pad2 = (64 - (len(in_blob) % 64)) % 64
            in_blob.extend(b"\x00" * (pad2 + align_off))
            x_off = len(in_blob)
            in_blob.extend(xb)
            y_off = total_out_bytes + GUARD_BYTES
            total_out_bytes += GUARD_BYTES + 4 * M + GUARD_BYTES
            meta.append((name, w_off, x_off, y_off, M, K))

        in_path = td_path / "in.bin"
        in_path.write_bytes(bytes(in_blob))

        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        for cname, word, run_large in cand_defs:
            out_path = td_path / f"{word}.out"
            lines = [
                f"include {ROOT / 'src/gemv-q4_0-q8_0.fs'}",
                f"include {ROOT / 'src/arm64/bind-gemv-q4_0-q8_0.fs'}",
                f"{len(in_blob) + 64} allocate throw dup 63 + 63 invert and constant in-buf",
                f's" {in_path}" r/o open-file throw value fd-in',
                f"in-buf {len(in_blob)} fd-in read-file throw drop fd-in close-file throw",
                f"{total_out_bytes + 64} allocate throw dup 63 + 63 invert and constant out-buf",
                f"out-buf {total_out_bytes} {GUARD_BYTE} fill",
            ]
            active_meta = []
            for name, w_off, x_off, y_off, M, K in meta:
                if (not run_large) and (M * K > 131072):
                    continue
                active_meta.append((name, y_off, M))
                lines.append(f"in-buf {w_off} + in-buf {x_off} + out-buf {y_off} + {M} {K} {word}")
            lines += [
                f's" {out_path}" w/o create-file throw value fd-out',
                f"out-buf {total_out_bytes} fd-out write-file throw fd-out close-file throw",
                "bye",
            ]
            sc = td_path / f"{word}.fs"
            sc.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(["gforth", str(sc)], capture_output=True, text=True, env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"Gforth failed for {cname}:\n{proc.stderr}")
            raw_out = out_path.read_bytes()
            for name, y_off, M in active_meta:
                pre = raw_out[y_off - GUARD_BYTES : y_off]
                post = raw_out[y_off + 4 * M : y_off + 4 * M + GUARD_BYTES]
                assert pre == bytes([GUARD_BYTE] * GUARD_BYTES), f"{cname} pre-guard corrupted on {name}"
                assert post == bytes([GUARD_BYTE] * GUARD_BYTES), f"{cname} post-guard corrupted on {name}"
                if M == 0:
                    results[cname][name] = np.zeros(0, dtype=np.float32)
                else:
                    results[cname][name] = np.frombuffer(raw_out[y_off : y_off + 4 * M], dtype="<f4").copy()
    return results


def build_gemv_fixtures(ggml_base=None):
    rng = np.random.default_rng(SEED)
    # Tuple: (name, category, W_bytes, x_bytes, M, K, align_offset)
    fixtures: List[Tuple[str, str, bytes, bytes, int, int, int]] = []

    # 1. Zero rows (M=0, K=64) and zero columns (M=5, K=0)
    fixtures.append(("zero_rows_0x64", "synthetic_raw", b"", encode_q8_0_block(1.0, [1] * 32) * 2, 0, 64, 0))
    fixtures.append(("zero_cols_5x0", "synthetic_raw", b"", b"", 5, 0, 0))

    # 2. Single row, single block (1 x 32) — exact manual values
    xb_man = struct.pack("<H", 0xC000) + bytes([3] * 16 + [5] * 16)  # d=-2.0
    wb_man = struct.pack("<H", 0x3800) + bytes([0x97] * 16)          # d=0.5, lo=-1, hi=+1 -> sumi=32 -> -32.0
    fixtures.append(("single_row_single_block_1x32", "synthetic_raw", wb_man, xb_man, 1, 32, 0))

    # 3. Distinct adjacent rows across 4-row group + 3-row tail (7 x 64)
    #    Catches row stride bugs, lane swaps in zip1/addp, or tail pointer bugs!
    x_7x64 = encode_q8_0_block(0.5, list(range(1, 33))) + encode_q8_0_block(-0.25, [-((j % 17) + 1) for j in range(32)])
    w_rows = []
    for r in range(7):
        q4_a = [((r + j) % 16) - 8 for j in range(32)]
        q4_b = [((3 * r + 2 * j) % 16) - 8 for j in range(32)]
        dw_a = float(np.float16((-1.0 if r % 2 else 1.0) * (0.25 * (r + 1))))
        dw_b = float(np.float16((1.0 if r % 3 else -1.0) * (0.5 * (r + 2))))
        w_rows.append(encode_q4_0_block(dw_a, q4_a) + encode_q4_0_block(dw_b, q4_b))
    fixtures.append(("distinct_adjacent_rows_7x64", "synthetic_raw", b"".join(w_rows), x_7x64, 7, 64, 0))

    # 4. Raw integer extrema (+32768 and -32512) + negative & subnormal scales across 5 rows x 32
    x_ext = encode_q8_0_block(0x0001, [-128] * 32, raw_bits=True)  # subnormal 2^-24, q8=-128
    w_ext = b"".join([
        encode_q4_0_block(0x3C00, [-8] * 32, raw_bits=True),   # +32768 * 2^-24
        encode_q4_0_block(0xBC00, [-8] * 32, raw_bits=True),   # -32768 * 2^-24
        encode_q4_0_block(0x0001, [-8] * 32, raw_bits=True),   # +32768 * 2^-48 (subnormal * subnormal)
        encode_q4_0_block(0x83FF, [7] * 32, raw_bits=True),    # neg max subnormal
        encode_q4_0_block(0x0000, [-8] * 32, raw_bits=True),   # zero scale
    ])
    fixtures.append(("extrema_and_subnormals_5x32", "synthetic_raw", w_ext, x_ext, 5, 32, 0))

    # 5. Cancellation across blocks within rows (6 x 160 -> 5 blocks: 2-blk loop + 1-blk tail!)
    x_can = encode_q8_0_block(10.0, [100] * 32) * 5
    w_can_rows = []
    for r in range(6):
        sign = 1.0 if r % 2 == 0 else -1.0
        row_b = (
            encode_q4_0_block(sign * 100.0, [7] * 32)
            + encode_q4_0_block(-sign * 100.0, [7] * 32)
            + encode_q4_0_block(sign * 50.0, [-8] * 32)
            + encode_q4_0_block(-sign * 50.0, [-8] * 32)
            + encode_q4_0_block(0.25 * (r + 1), [1] * 32)
        )
        w_can_rows.append(row_b)
    fixtures.append(("cancellation_odd_blocks_6x160", "synthetic_raw", b"".join(w_can_rows), x_can, 6, 160, 0))

    # 6. Multi-row and block-count grouping boundaries:
    #    M in {1, 2, 3, 4, 5, 7, 8, 9, 15, 17} x various odd/even K
    boundary_shapes = [
        (2, 32), (3, 96), (4, 32), (4, 96), (5, 128),
        (7, 128), (8, 160), (9, 224), (15, 256), (17, 96),
    ]
    for M, K in boundary_shapes:
        nb = K // 32
        xb = b"".join(
            encode_q8_0_block(float(np.float16(rng.uniform(-3.0, 3.0))), rng.integers(-128, 128, 32).tolist())
            for _ in range(nb)
        )
        wb = bytearray()
        for _ in range(M):
            for _ in range(nb):
                wb += encode_q4_0_block(float(np.float16(rng.uniform(-3.0, 3.0))), rng.integers(-8, 8, 32).tolist())
        fixtures.append((f"boundary_raw_{M}x{K}", "synthetic_raw", bytes(wb), xb, M, K, 0))

    # 7. Valid unaligned input addresses (+1, +2, +3 bytes) on odd M=9, odd nb=3 (9 x 96)
    nb_ua = 3
    xb_ua = b"".join(encode_q8_0_block(float(np.float16(rng.uniform(-2, 2))), rng.integers(-128, 128, 32).tolist()) for _ in range(nb_ua))
    wb_ua = b"".join(
        encode_q4_0_block(float(np.float16(rng.uniform(-2, 2))), rng.integers(-8, 8, 32).tolist())
        for _ in range(9 * nb_ua)
    )
    for off in (1, 2, 3):
        fixtures.append((f"unaligned_off{off}_9x96", "synthetic_raw", wb_ua, xb_ua, 9, 96, off))

    # 8. Large realistic quantizer-produced matrices (via pinned GGML quantizers, decoded independently)
    if ggml_base is not None:
        for M, K in [(17, 512), (64, 512), (129, 256), (256, 1024)]:
            qrng = np.random.default_rng(SEED + M * 10000 + K)
            W_f32 = qrng.normal(0.0, 1.0, (M, K)).astype(np.float32)
            x_f32 = qrng.normal(0.0, 1.0, K).astype(np.float32)
            qw, qx = quantize_matrix_via_ggml(ggml_base, W_f32, x_f32)
            fixtures.append((f"quantized_realistic_{M}x{K}", "quantizer_produced", qw, qx, M, K, 0))

    return fixtures


class TestGemvQ4Q8Correctness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libs = load_gemv_libraries()
        cls.fixtures = build_gemv_fixtures(cls.libs.get("ggml_base"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)

    def test_01_invalid_dimensions_rejected(self):
        cases = [
            (-1, 32, 0, 34, "negative_M"),
            (1, -32, 0, 0, "negative_K"),
            (2, 1, 36, 34, "non_multiple_32_K1"),
            (2, 31, 36, 34, "non_multiple_32_K31"),
            (2, 33, 36, 34, "non_multiple_32_K33"),
            (2, 32, 35, 34, "truncated_W"),
            (2, 32, 36, 33, "truncated_x"),
        ]
        for M, K, wl, xl, desc in cases:
            with self.assertRaises(ValueError, msg=f"Failed to reject {desc}"):
                validate_gemv_dimensions(b"\x00" * wl, b"\x00" * xl, M, K)

    def test_02_all_fixtures_all_candidates(self):
        forth_inputs = [(n, wb, xb, M, K, off) for n, _, wb, xb, M, K, off in self.fixtures]
        forth_results = run_forth_gemv_fixtures(forth_inputs)

        native_names = ["forth-rowloop", "forth-fused2", "forth-fused4", "c-dot-loop", "c-rowloop", "c-fused4"]
        if "ggml_drv" in self.libs:
            native_names += ["ggml-vecdot-loop", "ggml-mulmat-q8"]

        records = []
        total_row_checks = 0
        total_fixture_candidate_checks = 0

        for name, category, wb, xb, M, K, off in self.fixtures:
            nb = K // QK4_0
            refs_np, sab_np, sae_np = gemv_oracle_np(wb, xb, M, K)

            # Cross-check pure-Python dual-formulation oracle on small/medium fixtures
            if M * K <= 4096:
                refs_py, sab_py, sae_py = gemv_oracle_py(wb, xb, M, K, check_elemwise=True)
                self.assertTrue(np.array_equal(refs_np, np.array(refs_py, dtype=np.float64)), f"NumPy vs Py ref mismatch on {name}")
                self.assertTrue(np.array_equal(sab_np, np.array(sab_py, dtype=np.float64)))
                assert sae_py is not None
                self.assertTrue(np.allclose(sae_np, np.array(sae_py, dtype=np.float64), rtol=1e-13, atol=1e-35))

            if name == "single_row_single_block_1x32":
                self.assertEqual(float(refs_np[0]), -32.0)

            bounds_f32 = gemv_row_fp32_bounds(nb, sab_np, sae_np)
            bounds_f64_f32 = gemv_row_fp64_to_fp32_bounds(nb, sab_np, sae_np)

            entry = {
                "fixture": name,
                "category": category,
                "M": M,
                "K": K,
                "nb": nb,
                "align_offset": off,
                "candidates": {},
            }

            # Evaluate native candidates
            for cname in native_names:
                if cname == "ggml-mulmat-q8" and (M == 0 or K == 0):
                    entry["candidates"][cname] = {"skipped": "GGML rejects zero-dimension tensors"}
                    continue
                got = call_native_guarded(self.libs, cname, wb, xb, M, K, off)
                self.assertEqual(len(got), M)
                errs = np.abs(got.astype(np.float64) - refs_np)
                finite_ok = bool(np.all(np.isfinite(got)))
                passed = finite_ok and bool(np.all(errs <= bounds_f32))
                max_err = float(np.max(errs)) if M > 0 else 0.0
                max_ratio = float(np.max(errs / bounds_f32)) if M > 0 else 0.0
                entry["candidates"][cname] = {
                    "mode": "fp32",
                    "rows_checked": M,
                    "max_abs_error": max_err,
                    "max_error_over_bound": max_ratio,
                    "passed": passed,
                }
                total_row_checks += M
                total_fixture_candidate_checks += 1
                self.assertTrue(passed, f"FAIL {cname} on {name} ({M}x{K}): max_err={max_err:.3e}, max_ratio={max_ratio:.3f}")

            # Evaluate Forth candidates
            for fcname, fmap in forth_results.items():
                if name not in fmap:
                    continue
                got = fmap[name]
                self.assertEqual(len(got), M)
                is_fp64_accum = fcname in ("gforth/gemv-scalar", "gforth/gemv-opt")
                b = bounds_f64_f32 if is_fp64_accum else bounds_f32
                errs = np.abs(got.astype(np.float64) - refs_np)
                finite_ok = bool(np.all(np.isfinite(got)))
                passed = finite_ok and bool(np.all(errs <= b))
                max_err = float(np.max(errs)) if M > 0 else 0.0
                max_ratio = float(np.max(errs / b)) if M > 0 else 0.0
                entry["candidates"][fcname] = {
                    "mode": "fp64->fp32" if is_fp64_accum else "fp32",
                    "rows_checked": M,
                    "max_abs_error": max_err,
                    "max_error_over_bound": max_ratio,
                    "passed": passed,
                }
                total_row_checks += M
                total_fixture_candidate_checks += 1
                self.assertTrue(passed, f"FAIL {fcname} on {name} ({M}x{K}): max_err={max_err:.3e}, max_ratio={max_ratio:.3f}")

            records.append(entry)

        # Also validate GGML end-to-end FP32 activation path against independent oracle
        # (decoding the exact Q8_0 bytes produced by GGML's quantize_row_q8_0)
        e2e_check = None
        if "ggml_drv" in self.libs:
            M, K = 65, 512
            erng = np.random.default_rng(SEED + 9999)
            W_f32 = erng.normal(0.0, 1.0, (M, K)).astype(np.float32)
            x_f32 = erng.normal(0.0, 1.0, K).astype(np.float32)
            qw, _ = quantize_matrix_via_ggml(self.libs["ggml_base"], W_f32, x_f32)
            qx_neon = (ct.c_uint8 * ((K // 32) * Q8_0_BLOCK_BYTES))()
            self.libs["ggml_drv"].ggml_quantize_x_q8_0(x_f32.ctypes.data_as(ct.POINTER(ct.c_float)), qx_neon, K)
            refs_e2e, sab_e2e, sae_e2e = gemv_oracle_np(qw, bytes(qx_neon), M, K)
            b_e2e = gemv_row_fp32_bounds(K // 32, sab_e2e, sae_e2e)
            y_e2e = np.empty(M, dtype=np.float32)
            plan = self.libs["ggml_drv"].ggml_gemv_plan_create(M, K, 1)
            try:
                self.libs["ggml_drv"].ggml_gemv_plan_run(
                    plan, qw, x_f32.ctypes.data, y_e2e.ctypes.data_as(ct.POINTER(ct.c_float))
                )
            finally:
                self.libs["ggml_drv"].ggml_gemv_plan_destroy(plan)
            errs = np.abs(y_e2e.astype(np.float64) - refs_e2e)
            passed = bool(np.all(np.isfinite(y_e2e)) and np.all(errs <= b_e2e))
            self.assertTrue(passed, f"GGML end-to-end F32->Q8_0 mul_mat check failed: max_err={np.max(errs):.3e}")
            e2e_check = {
                "shape": [M, K],
                "max_abs_error": float(np.max(errs)),
                "max_error_over_bound": float(np.max(errs / b_e2e)),
                "passed": passed,
            }

        summary = {
            "total_fixtures": len(records),
            "total_fixture_candidate_checks": total_fixture_candidate_checks,
            "total_output_row_checks": total_row_checks,
            "all_passed": True,
            "sentinel_guard_bytes": GUARD_BYTES,
            "input_immutability_verified": True,
            "ggml_e2e_f32_check": e2e_check,
            "fixtures": records,
        }
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
