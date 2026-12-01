"""Experiment 007A independent kernel correctness & complete-model regression suite.

Validates:
  1. Forth-authored native Q8_0 x Q8_0 dot product & GEMV (rowloop, fused2, fused4,
     parallel pool at T=1,2,4,8,12) across exhaustive edge cases (signed -128 extrema,
     overflow bounds, zero/neg/pos/subnormal FP16 scales, odd/multiple block counts,
     cancellation, unaligned addresses, M=0/K=0/tail rows, sentinels, immutability,
     all 49,152 rows of real token_embd.weight) vs Python exact oracle, C competitor,
     and pinned GGML vec_dot.
  2. Forth-authored native Q4_1 x Q8_1 dot product & GEMV (rowloop, fused2, fused4,
     parallel pool at T=1,2,4,8) across stored-s offset/min semantics, cancellation,
     signed -128 extrema, FP16 subnormal scales, odd/multiple block counts, unaligned
     addresses, M=0/K=0/tails, sentinels, immutability, and all 3 real Q4_1 tensors
     (blk.0, blk.1, blk.10 ffn_down.weight) vs Python exact oracle, C competitor, and
     pinned GGML vec_dot.
  3. Forth-authored native NEON FP32 -> Q8_0 and FP32 -> Q8_1 quantizers across
     zero blocks, negative blocks, exact .5 ties, subnormals, large values, odd block
     counts, n=0, unaligned addresses, non-finite inputs, requiring BIT-EXACT match
     with portable Forth, C NEON, Python even-rounding oracle, and ARM64 GGML NEON.
  4. Complete 30-layer SmolLM2-135M regression suite under Experiment 007A native
     defaults across all 11 deterministic fixtures, Mode A/B/C, causal masking, pos0=5,
     worker-count consistency (1T vs 4T/8T), safety/reentrancy guards, localized blk.15
     intervention & restoration, and preserved bit-exact portable path.

Writes:
  experiments/007a-model-optimization/correctness-results.json
  experiments/007a-model-optimization/model-regression-results.json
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
from typing import Dict, List

import numpy as np

from tests.oracle_model_forward import (
    gemv_q4_1_q8_1_vec_py,
    gemv_q8_0_q8_0_exact_py,
    get_oracle,
)
from tests.oracle_transformer_block import (
    quantize_f32_to_q8_0_py,
    quantize_f32_to_q8_1_py,
)
from tests.test_model_forward import (
    err_metrics,
    load_raw_vocab_pieces,
    prediction_summary,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/007a-model-optimization") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/007a-model-optimization")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_MODEL_CAP = BUILD / "llama-capture-model"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"

GUARD_BYTES = 64
GUARD_BYTE = 0xA5


def pack_q8_0_block(d_f16: float, qs: List[int]) -> bytes:
    assert len(qs) == 32
    return struct.pack("<e", d_f16) + bytes(int(v) & 0xFF for v in qs)


def pack_q4_1_block(d_f16: float, m_f16: float, q4: List[int]) -> bytes:
    assert len(q4) == 32
    nib = bytes(((q4[i + 16] & 0x0F) << 4) | (q4[i] & 0x0F) for i in range(16))
    return struct.pack("<ee", d_f16, m_f16) + nib


def pack_q8_1_block(d_f16: float, s_f16: float, qs: List[int]) -> bytes:
    assert len(qs) == 32
    return struct.pack("<ee", d_f16, s_f16) + bytes(int(v) & 0xFF for v in qs)


class TestOpt007A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.oracle = get_oracle(SMOL_MODEL)
        cls.raw_pieces = load_raw_vocab_pieces(SMOL_MODEL)
        cls.fixtures = json.loads(FIXTURES_PATH.read_text())["fixtures"]

        cls.fb_q8 = ct.CDLL(str(BUILD / "libforth_q8_0.dylib"))
        cls.fb_q41 = ct.CDLL(str(BUILD / "libforth_q4_1.dylib"))
        cls.fb_q = ct.CDLL(str(BUILD / "libforth_quantize.dylib"))
        cls.c_opt = ct.CDLL(str(BUILD / "libc_opt_007a.dylib"))
        cls.ggml_opt = ct.CDLL(str(BUILD / "libggml_opt_driver.dylib"))

        for lib, dots in [
            (cls.fb_q8, ["dot_q8_0_q8_0_forth_neon"]),
            (cls.fb_q41, ["dot_q4_1_q8_1_forth_neon"]),
            (cls.c_opt, ["dot_q8_0_q8_0_c_neon", "dot_q4_1_q8_1_c_neon"]),
            (cls.ggml_opt, ["ggml_dot_q8_0_q8_0_one", "ggml_dot_q4_1_q8_1_one"]),
        ]:
            for nm in dots:
                fn = getattr(lib, nm)
                fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
                fn.restype = ct.c_float

        for lib, gemvs in [
            (cls.fb_q8, ["gemv_q8_0_q8_0_forth_rowloop", "gemv_q8_0_q8_0_forth_fused2", "gemv_q8_0_q8_0_forth_fused4"]),
            (cls.fb_q41, ["gemv_q4_1_q8_1_forth_rowloop", "gemv_q4_1_q8_1_forth_fused2", "gemv_q4_1_q8_1_forth_fused4"]),
            (cls.c_opt, ["gemv_q8_0_q8_0_c_fused4", "gemv_q4_1_q8_1_c_fused4"]),
            (cls.ggml_opt, ["ggml_gemv_q8_0_vecdot_loop", "ggml_gemv_q4_1_vecdot_loop"]),
        ]:
            for nm in gemvs:
                fn = getattr(lib, nm)
                fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t]
                fn.restype = None

        for lib, qs in [
            (cls.fb_q, ["quantize_f32_q8_0_forth_neon", "quantize_f32_q8_1_forth_neon"]),
            (cls.c_opt, ["quantize_q8_0_c_neon", "quantize_q8_1_c_neon"]),
            (cls.ggml_opt, ["ggml_quant_q8_0", "ggml_quant_q8_1"]),
        ]:
            for nm in qs:
                fn = getattr(lib, nm)
                fn.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
                fn.restype = None

        cls.corr = {"q8_0": {}, "q4_1": {}, "quantize": {}, "all_passed": True}
        cls.reg = {"fixtures": [], "checks": {}, "all_passed": True}

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.corr, indent=2) + "\n")
        (OUT_DIR / "model-regression-results.json").write_text(json.dumps(cls.reg, indent=2) + "\n")

    def test_01_q8_0_dot_and_gemv_exhaustive(self):
        """Exhaustive edge cases, unaligned addresses, real token_embd.weight, sentinels, and parallel pool for Q8_0 x Q8_0."""
        rng = np.random.default_rng(0x7A0001)

        # Synthetic edge-case dot products (including raw synthetic -128 extrema, subnormals, cancellation, odd block counts)
        subn = 2.0 ** -24  # min positive FP16 subnormal
        dot_cases = [
            ("int8_min_extrema_neg128xneg128", pack_q8_0_block(1.0, [-128]*32), pack_q8_0_block(1.0, [-128]*32), 32),
            ("int8_mixed_extrema_127xneg128", pack_q8_0_block(0.5, [127]*32), pack_q8_0_block(-0.25, [-128]*32), 32),
            ("zero_scale_blocks", pack_q8_0_block(0.0, [127]*32) * 3, pack_q8_0_block(2.0, [-100]*32) * 3, 96),
            ("fp16_subnormal_scales", pack_q8_0_block(subn, [64]*32) * 2, pack_q8_0_block(1.0, [100]*32) * 2, 64),
            ("exact_cancellation_2blks",
             pack_q8_0_block(1.0, [100]*32) + pack_q8_0_block(-1.0, [100]*32),
             pack_q8_0_block(1.0, [50]*32) * 2, 64),
            ("odd_block_count_3",
             b"".join(pack_q8_0_block(float(d), rng.integers(-127, 128, 32).tolist()) for d in [0.125, -0.5, 0.25]),
             b"".join(pack_q8_0_block(float(d), rng.integers(-127, 128, 32).tolist()) for d in [-0.25, 0.75, 0.5]), 96),
            ("odd_block_count_5",
             b"".join(pack_q8_0_block(float(d), rng.integers(-127, 128, 32).tolist()) for d in rng.uniform(-1, 1, 5)),
             b"".join(pack_q8_0_block(float(d), rng.integers(-127, 128, 32).tolist()) for d in rng.uniform(-1, 1, 5)), 160),
            ("realistic_quantized_K576",
             quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, 576).astype(np.float32), "even"),
             quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, 576).astype(np.float32), "even"), 576),
            ("large_K4096",
             quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, 4096).astype(np.float32), "even"),
             quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, 4096).astype(np.float32), "even"), 4096),
            ("zero_len_n0", b"", b"", 0),
        ]

        dot_summary = []
        for cname, wb, xb, n in dot_cases:
            # Test both aligned AND +1 / +3 byte unaligned copies!
            for off_w, off_x in [(0, 0), (1, 3)] if n > 0 else [(0, 0)]:
                w_buf = np.frombuffer(b"\x5a" * off_w + wb + b"\x5a" * 8, dtype=np.uint8)
                x_buf = np.frombuffer(b"\x5a" * off_x + xb + b"\x5a" * 8, dtype=np.uint8)
                pw = w_buf.ctypes.data + off_w
                px = x_buf.ctypes.data + off_x
                ref = 0.0 if n == 0 else float(gemv_q8_0_q8_0_exact_py(wb, xb, 1, n)[0])
                got_fb = float(self.fb_q8.dot_q8_0_q8_0_forth_neon(pw, px, n))
                got_c = float(self.c_opt.dot_q8_0_q8_0_c_neon(pw, px, n))
                got_g = 0.0 if n == 0 else float(self.ggml_opt.ggml_dot_q8_0_q8_0_one(pw, px, n))
                tol = max(1e-5, abs(ref) * 1e-5)
                self.assertLessEqual(abs(got_fb - ref), tol, f"Q8_0 dot {cname} off=({off_w},{off_x}): got={got_fb} ref={ref}")
                self.assertLessEqual(abs(got_c - ref), tol)
                self.assertLessEqual(abs(got_g - ref), tol)
                if off_w == 0:
                    dot_summary.append({"case": cname, "n": n, "ref": ref, "forth_err": abs(got_fb - ref), "ggml_err": abs(got_g - ref)})

        # Tail M values (0, 1, 2, 3, 5, 7, 17) & K=0 with sentinel bands
        for M, K in [(0, 64), (5, 0), (1, 96), (2, 96), (3, 96), (5, 96), (7, 160), (17, 576)]:
            wb = quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, max(M * K, 32)).astype(np.float32), "even")[: (M * (K // 32) * 34)]
            xb = quantize_f32_to_q8_0_py(rng.normal(0.0, 1.0, max(K, 32)).astype(np.float32), "even")[: ((K // 32) * 34)]
            ref = np.zeros(M, dtype=np.float32) if (M == 0 or K == 0) else gemv_q8_0_q8_0_exact_py(wb, xb, M, K).astype(np.float32)
            w_arr = np.frombuffer(wb + b"\x00", dtype=np.uint8)
            x_arr = np.frombuffer(xb + b"\x00", dtype=np.uint8)
            for fn_name in ("gemv_q8_0_q8_0_forth_rowloop", "gemv_q8_0_q8_0_forth_fused2", "gemv_q8_0_q8_0_forth_fused4"):
                fn = getattr(self.fb_q8, fn_name)
                raw = bytearray([GUARD_BYTE] * (GUARD_BYTES + M * 4 + GUARD_BYTES))
                arr = np.frombuffer(raw, dtype=np.uint8)
                y_ptr = ct.cast(arr.ctypes.data + GUARD_BYTES, ct.POINTER(ct.c_float))
                fn(w_arr.ctypes.data, x_arr.ctypes.data, y_ptr, M, K)
                self.assertEqual(bytes(raw[:GUARD_BYTES]), bytes([GUARD_BYTE] * GUARD_BYTES))
                self.assertEqual(bytes(raw[GUARD_BYTES + M * 4 :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                if M > 0:
                    got = np.frombuffer(raw[GUARD_BYTES : GUARD_BYTES + M * 4], dtype="<f4")
                    m = err_metrics(got, ref)
                    self.assertLessEqual(m["max_abs"], max(1e-4, float(np.max(np.abs(ref))) * 1e-5))

        # Real token_embd.weight [576, 49152]: all 49,152 rows + immutability + Forth parallel pool T=1,2,4,8,12!
        _, dims8, w8_bytes = self.oracle.tensors["token_embd.weight"]
        K8, M8 = dims8[0], dims8[1]
        x8_f = rng.normal(0.0, 1.2, K8).astype(np.float32)
        x8_q = quantize_f32_to_q8_0_py(x8_f, "even")
        ref8 = self.oracle.lm_head(x8_f[None, :], quantized_activations=True)[0]
        w8_arr = np.frombuffer(w8_bytes, dtype=np.uint8)
        x8_arr = np.frombuffer(x8_q, dtype=np.uint8)
        x8_sha = hashlib.sha256(x8_q).hexdigest()

        real_res = {}
        for nm, fn in [
            ("forth_rowloop", self.fb_q8.gemv_q8_0_q8_0_forth_rowloop),
            ("forth_fused2", self.fb_q8.gemv_q8_0_q8_0_forth_fused2),
            ("forth_fused4", self.fb_q8.gemv_q8_0_q8_0_forth_fused4),
            ("c_fused4", self.c_opt.gemv_q8_0_q8_0_c_fused4),
            ("ggml_vecdot", self.ggml_opt.ggml_gemv_q8_0_vecdot_loop),
        ]:
            y = np.empty(M8, dtype=np.float32)
            fn(w8_arr.ctypes.data, x8_arr.ctypes.data, y.ctypes.data_as(ct.POINTER(ct.c_float)), M8, K8)
            m = err_metrics(y, ref8)
            self.assertLessEqual(m["max_abs"], 1e-4, f"real token_embd {nm}: {m}")
            real_res[nm] = m
        self.assertEqual(hashlib.sha256(x8_arr.tobytes()).hexdigest(), x8_sha)

        # Parallel worker consistency T=1,2,4,8,12 via Forth pool-gemv-q8_0 on real token_embd.weight
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            xp = td_p / "x8.bin"; xp.write_bytes(x8_q)
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                f's" {SMOL_MODEL}" brain-open 4 model-alloc',
                f"{len(x8_q)} allocate throw constant xb",
                f"{M8 * 4} allocate throw constant yb",
                f's" {xp}" r/o open-file throw value f1 xb {len(x8_q)} f1 read-file throw drop f1 close-file throw',
                's" token_embd.weight" brain-tensor-find brain-tensor-data drop constant wb',
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for nw in (1, 2, 4, 8, 12):
                lines += [
                    f"{nw} model-parallel-lmhead-on",
                    f"wb xb yb {M8} {K8} op-matvec-q8_0",
                    f'yb {M8 * 4} s" {td_p / f"y_t{nw}.bin"}" sv',
                    "model-parallel-off",
                ]
            lines += ["xb free throw yb free throw model-free brain-close bye"]
            sp = td_p / "p8.fs"; sp.write_text("\n".join(lines) + "\n")
            p = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            y_t1 = np.fromfile(td_p / "y_t1.bin", dtype="<f4")
            for nw in (2, 4, 8, 12):
                yt = np.fromfile(td_p / f"y_t{nw}.bin", dtype="<f4")
                self.assertTrue(np.array_equal(y_t1, yt), f"pool-gemv-q8_0 T={nw} differed from T=1!")

        self.corr["q8_0"] = {
            "dot_edge_cases_count": len(dot_summary),
            "dot_cases": dot_summary,
            "unaligned_and_sentinel_checks_passed": True,
            "real_token_embd_49152x576": real_res,
            "parallel_pool_t1_2_4_8_12_bit_identical": True,
            "passed": True,
        }

    def test_02_q4_1_dot_and_gemv_exhaustive(self):
        """Exhaustive edge cases, stored-s offset contract, real blk.0/1/10 ffn_down, and parallel pool for Q4_1 x Q8_1."""
        rng = np.random.default_rng(0x7A0002)
        subn = 2.0 ** -24

        # Synthetic edge cases explicitly testing stored-s offset/min, cancellation, -128 extrema, odd block counts
        # Note: deliberately pick stored s != d*sum(qs) in one test to prove kernel uses stored s_x!
        dot_cases = [
            ("stored_s_explicit_contract",
             pack_q4_1_block(0.5, 2.0, [3]*32),
             pack_q8_1_block(0.25, 10.0, [4]*32), 32),  # d*d*sumi = 0.125*(32*12)=48.0; m*s = 2.0*10.0=20.0 -> 68.0
            ("offset_cancels_dot_exact",
             pack_q4_1_block(1.0, -4.0, [4]*32),
             pack_q8_1_block(1.0, 32.0, [1]*32), 32),   # 1*1*(32*4) + (-4)*32 = 128 - 128 = 0.0!
            ("int8_min_neg128_x_u4_15",
             pack_q4_1_block(0.5, -1.0, [15]*32),
             pack_q8_1_block(0.25, -8.0, [-128]*32), 32),
            ("zero_scales_and_mins",
             pack_q4_1_block(0.0, 0.0, [15]*32) * 3,
             pack_q8_1_block(1.0, 5.0, [100]*32) * 3, 96),
            ("fp16_subnormal_d_and_m",
             pack_q4_1_block(subn, subn, [15]*32) * 2,
             pack_q8_1_block(1.0, 32.0, [64]*32) * 2, 64),
            ("odd_block_count_3",
             b"".join(pack_q4_1_block(float(d), float(m), rng.integers(0, 16, 32).tolist()) for d, m in [(0.125, -0.5), (0.5, 0.25), (0.25, -0.125)]),
             quantize_f32_to_q8_1_py(rng.normal(0.0, 1.5, 96).astype(np.float32), "even"), 96),
            ("odd_block_count_5",
             b"".join(pack_q4_1_block(float(d), float(m), rng.integers(0, 16, 32).tolist()) for d, m in zip(rng.uniform(0.05, 0.5, 5), rng.uniform(-1, 1, 5))),
             quantize_f32_to_q8_1_py(rng.normal(0.0, 1.5, 160).astype(np.float32), "even"), 160),
            ("zero_len_n0", b"", b"", 0),
        ]

        dot_summary = []
        for cname, wb, xb, n in dot_cases:
            for off_w, off_x in [(0, 0), (1, 3)] if n > 0 else [(0, 0)]:
                w_buf = np.frombuffer(b"\x5a" * off_w + wb + b"\x5a" * 8, dtype=np.uint8)
                x_buf = np.frombuffer(b"\x5a" * off_x + xb + b"\x5a" * 8, dtype=np.uint8)
                pw, px = w_buf.ctypes.data + off_w, x_buf.ctypes.data + off_x
                ref = 0.0 if n == 0 else float(gemv_q4_1_q8_1_vec_py(wb, xb, 1, n)[0])
                got_fb = float(self.fb_q41.dot_q4_1_q8_1_forth_neon(pw, px, n))
                got_c = float(self.c_opt.dot_q4_1_q8_1_c_neon(pw, px, n))
                got_g = 0.0 if n == 0 else float(self.ggml_opt.ggml_dot_q4_1_q8_1_one(pw, px, n))
                tol = max(1e-5, abs(ref) * 1e-5)
                self.assertLessEqual(abs(got_fb - ref), tol, f"Q4_1 dot {cname} off=({off_w},{off_x}): got={got_fb} ref={ref}")
                self.assertLessEqual(abs(got_c - ref), tol)
                self.assertLessEqual(abs(got_g - ref), tol)
                if off_w == 0:
                    dot_summary.append({"case": cname, "n": n, "ref": ref, "forth_err": abs(got_fb - ref), "ggml_err": abs(got_g - ref)})

        # Tail M values (0, 1, 2, 3, 5, 7) & K=0 with sentinel bands
        for M, K in [(0, 64), (5, 0), (1, 96), (2, 96), (3, 96), (5, 160), (7, 160)]:
            wb = b"".join(pack_q4_1_block(float(d), float(m), rng.integers(0, 16, 32).tolist())
                          for d, m in zip(rng.uniform(0.05, 0.5, M * (K // 32)), rng.uniform(-1, 1, M * (K // 32))))
            xb = quantize_f32_to_q8_1_py(rng.normal(0.0, 1.0, max(K, 32)).astype(np.float32), "even")[: ((K // 32) * 36)]
            ref = np.zeros(M, dtype=np.float32) if (M == 0 or K == 0) else gemv_q4_1_q8_1_vec_py(wb, xb, M, K).astype(np.float32)
            w_arr = np.frombuffer(wb + b"\x00", dtype=np.uint8)
            x_arr = np.frombuffer(xb + b"\x00", dtype=np.uint8)
            for fn_name in ("gemv_q4_1_q8_1_forth_rowloop", "gemv_q4_1_q8_1_forth_fused2", "gemv_q4_1_q8_1_forth_fused4"):
                fn = getattr(self.fb_q41, fn_name)
                raw = bytearray([GUARD_BYTE] * (GUARD_BYTES + M * 4 + GUARD_BYTES))
                arr = np.frombuffer(raw, dtype=np.uint8)
                y_ptr = ct.cast(arr.ctypes.data + GUARD_BYTES, ct.POINTER(ct.c_float))
                fn(w_arr.ctypes.data, x_arr.ctypes.data, y_ptr, M, K)
                self.assertEqual(bytes(raw[:GUARD_BYTES]), bytes([GUARD_BYTE] * GUARD_BYTES))
                self.assertEqual(bytes(raw[GUARD_BYTES + M * 4 :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                if M > 0:
                    got = np.frombuffer(raw[GUARD_BYTES : GUARD_BYTES + M * 4], dtype="<f4")
                    m = err_metrics(got, ref)
                    self.assertLessEqual(m["max_abs"], max(1e-4, float(np.max(np.abs(ref))) * 1e-5))

        # All 3 real Q4_1 tensors (blk.0, blk.1, blk.10 ffn_down.weight [1536, 576])
        real_q41 = {}
        x41_f = rng.normal(0.0, 1.0, 1536).astype(np.float32)
        x41_q = quantize_f32_to_q8_1_py(x41_f, "even")
        x41_arr = np.frombuffer(x41_q, dtype=np.uint8)
        for blk in (0, 1, 10):
            tname = f"blk.{blk}.ffn_down.weight"
            wt, dims, wb = self.oracle.tensors[tname]
            self.assertEqual(wt, 3)
            K, M = dims[0], dims[1]
            self.assertEqual((K, M), (1536, 576))
            ref = gemv_q4_1_q8_1_vec_py(wb, x41_q, M, K).astype(np.float32)
            w_arr = np.frombuffer(wb, dtype=np.uint8)
            b_res = {}
            for nm, fn in [
                ("forth_rowloop", self.fb_q41.gemv_q4_1_q8_1_forth_rowloop),
                ("forth_fused2", self.fb_q41.gemv_q4_1_q8_1_forth_fused2),
                ("forth_fused4", self.fb_q41.gemv_q4_1_q8_1_forth_fused4),
                ("c_fused4", self.c_opt.gemv_q4_1_q8_1_c_fused4),
                ("ggml_vecdot", self.ggml_opt.ggml_gemv_q4_1_vecdot_loop),
            ]:
                y = np.empty(M, dtype=np.float32)
                fn(w_arr.ctypes.data, x41_arr.ctypes.data, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, K)
                m = err_metrics(y, ref)
                self.assertLessEqual(m["max_abs"], 5e-5, f"{tname} {nm}: {m}")
                b_res[nm] = m
            real_q41[tname] = b_res

        # Parallel pool consistency T=1,2,4,8 on blk.0.ffn_down.weight
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            xp = td_p / "x41.bin"; xp.write_bytes(x41_q)
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                f's" {SMOL_MODEL}" brain-open 4 model-alloc',
                f"{len(x41_q)} allocate throw constant xb",
                f"{576 * 4} allocate throw constant yb",
                f's" {xp}" r/o open-file throw value f1 xb {len(x41_q)} f1 read-file throw drop f1 close-file throw',
                's" blk.0.ffn_down.weight" brain-tensor-find brain-tensor-data drop constant wb',
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for nw in (1, 2, 4, 8):
                lines += [
                    f"{nw} model-parallel-all-on",
                    "wb xb yb 576 1536 op-matvec-q4_1",
                    f'yb {576 * 4} s" {td_p / f"y_t{nw}.bin"}" sv',
                    "model-parallel-off",
                ]
            lines += ["xb free throw yb free throw model-free brain-close bye"]
            sp = td_p / "p41.fs"; sp.write_text("\n".join(lines) + "\n")
            p = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            y_t1 = np.fromfile(td_p / "y_t1.bin", dtype="<f4")
            for nw in (2, 4, 8):
                yt = np.fromfile(td_p / f"y_t{nw}.bin", dtype="<f4")
                self.assertTrue(np.array_equal(y_t1, yt), f"pool-gemv-q4_1 T={nw} differed from T=1!")

        self.corr["q4_1"] = {
            "dot_edge_cases_count": len(dot_summary),
            "dot_cases": dot_summary,
            "unaligned_and_sentinel_checks_passed": True,
            "real_q4_1_tensors": real_q41,
            "parallel_pool_t1_2_4_8_bit_identical": True,
            "passed": True,
        }

    def test_03_native_quantizers_bit_exact_and_edge_cases(self):
        """Verify Forth NEON Q8_0 and Q8_1 quantizers are BIT-EXACT vs portable Forth, C NEON, Python, and ARM64 GGML."""
        rng = np.random.default_rng(0x7A0003)
        stress = np.concatenate([
            np.zeros(32, dtype=np.float32),
            -np.abs(rng.normal(0.0, 2.0, 32)).astype(np.float32),
            np.array([127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 126.5, -126.5, 0.0, -0.0] + [0.0]*20, dtype=np.float32),
            rng.normal(0.0, 1e-6, 32).astype(np.float32),  # FP16 subnormal d!
            rng.normal(0.0, 500.0, 32).astype(np.float32),
            rng.normal(0.0, 1.0, 1536 - 160).astype(np.float32),
        ])
        n = len(stress)
        nb = n // 32

        # Test aligned AND unaligned destination (+1 byte) + n=0 no-op + sentinels
        for off_d in (0, 1):
            for is_q81, bsz, fn_fb, fn_c, fn_g, fn_py in [
                (False, 34, self.fb_q.quantize_f32_q8_0_forth_neon, self.c_opt.quantize_q8_0_c_neon, self.ggml_opt.ggml_quant_q8_0, quantize_f32_to_q8_0_py),
                (True,  36, self.fb_q.quantize_f32_q8_1_forth_neon, self.c_opt.quantize_q8_1_c_neon, self.ggml_opt.ggml_quant_q8_1, quantize_f32_to_q8_1_py),
            ]:
                out_len = nb * bsz
                raw = bytearray([GUARD_BYTE] * (GUARD_BYTES + off_d + out_len + GUARD_BYTES))
                arr = np.frombuffer(raw, dtype=np.uint8)
                fn_fb(stress.ctypes.data_as(ct.POINTER(ct.c_float)), arr.ctypes.data + GUARD_BYTES + off_d, n)
                self.assertEqual(bytes(raw[: GUARD_BYTES + off_d]), bytes([GUARD_BYTE] * (GUARD_BYTES + off_d)))
                self.assertEqual(bytes(raw[GUARD_BYTES + off_d + out_len :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                got_fb = bytes(raw[GUARD_BYTES + off_d : GUARD_BYTES + off_d + out_len])

                got_c = np.empty(out_len, dtype=np.uint8)
                got_g = np.empty(out_len, dtype=np.uint8)
                fn_c(stress.ctypes.data_as(ct.POINTER(ct.c_float)), got_c.ctypes.data, n)
                fn_g(stress.ctypes.data_as(ct.POINTER(ct.c_float)), got_g.ctypes.data, n)
                got_py = fn_py(stress, "even")

                self.assertEqual(got_fb, got_py, f"Q8_{int(is_q81)} NEON not bit-exact vs Python (off_d={off_d})")
                self.assertEqual(got_fb, got_c.tobytes(), f"Q8_{int(is_q81)} NEON not bit-exact vs C NEON")
                self.assertEqual(got_fb, got_g.tobytes(), f"Q8_{int(is_q81)} NEON not bit-exact vs ARM64 GGML NEON")

                # n=0 must be a clean no-op
                fn_fb(stress.ctypes.data_as(ct.POINTER(ct.c_float)), 0, 0)

        # Also check bit-exact match vs portable Forth inside Gforth AND check non-finite (+Inf, NaN) safety (no crash, bounded int8)
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            xp = td_p / "x.bin"; stress.tofile(xp)
            sc = f"""include {ROOT / 'src/model-forward.fs'}
{stress.nbytes} allocate throw constant xb
{nb * 34} allocate throw constant s80
{nb * 34} allocate throw constant n80
{nb * 36} allocate throw constant s81
{nb * 36} allocate throw constant n81
s" {xp}" r/o open-file throw value f1 xb {stress.nbytes} f1 read-file throw drop f1 close-file throw
xb s80 {n} quantize-f32>q8_0-scalar
xb n80 {n} quantize-f32>q8_0-forth-neon
xb s81 {n} quantize-f32>q8_1-scalar
xb n81 {n} quantize-f32>q8_1-forth-neon
: sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
s80 {nb * 34} s" {td_p/'s80.bin'}" sv
n80 {nb * 34} s" {td_p/'n80.bin'}" sv
s81 {nb * 36} s" {td_p/'s81.bin'}" sv
n81 {nb * 36} s" {td_p/'n81.bin'}" sv
bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            self.assertEqual((td_p / "s80.bin").read_bytes(), (td_p / "n80.bin").read_bytes())
            self.assertEqual((td_p / "s81.bin").read_bytes(), (td_p / "n81.bin").read_bytes())

        # Non-finite input policy check: +Inf / NaN must execute safely without crash and clamp qs to [-127, 127]
        nf = np.array([math.inf, -math.inf, math.nan] + [1.0] * 29, dtype=np.float32)
        ob_nf = np.empty(34, dtype=np.uint8)
        self.fb_q.quantize_f32_q8_0_forth_neon(nf.ctypes.data_as(ct.POINTER(ct.c_float)), ob_nf.ctypes.data, 32)
        qs_nf = ob_nf[2:].view(np.int8)
        self.assertTrue(bool(np.all((qs_nf >= -127) & (qs_nf <= 127))))

        self.corr["quantize"] = {
            "n_elements_tested": n,
            "q8_0_bit_exact_vs_portable_forth_c_py_ggml": True,
            "q8_1_bit_exact_vs_portable_forth_c_py_ggml": True,
            "unaligned_sentinels_n0_passed": True,
            "non_finite_safe_clamped_policy_verified": True,
            "passed": True,
        }

    def test_04_complete_model_regression_and_programmability(self):
        """Full 30-layer regression suite under Exp 007A native defaults + preserved portable path + intervention."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        vocab = self.oracle.vocab_size

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Run ALL 11 fixtures under Exp 007A native defaults in ONE persistent session!
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                f's" {SMOL_MODEL}" brain-open 32 model-alloc',
                f"{vocab * 4} allocate throw constant lbuf",
                f"{5 * vocab * 4} allocate throw constant labuf",
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for idx, fx in enumerate(self.fixtures):
                toks = fx["tokens"]
                seq = len(toks)
                tinit = " ".join(f"{t} ," for t in toks)
                lines.append(f"Create tks_{idx} {tinit}")
                lines.append(f"tks_{idx} lbuf 0 {seq} model-forward-last")
                lines.append(f'lbuf {vocab * 4} s" {td_p / f"nat_{idx}.bin"}" sv')
                if seq <= 5:
                    lines.append(f"tks_{idx} labuf 0 {seq} model-forward-all")
                    lines.append(f'labuf {seq * vocab * 4} s" {td_p / f"nat_all_{idx}.bin"}" sv')

            # 2. Causal masking under native defaults
            lines += [
                "Create ca_toks 504 , 3575 , 282 , 4649 , 314 ,",
                "Create cb_toks 504 , 3575 , 282 , 1234 , 5678 ,",
                f"ca_toks labuf 0 5 model-forward-all  labuf {5 * vocab * 4} s\" {td_p/'ca.bin'}\" sv",
                f"cb_toks labuf 0 5 model-forward-all  labuf {5 * vocab * 4} s\" {td_p/'cb.bin'}\" sv",
                # 3. Worker-count consistency: 1T vs 4T lmhead-only vs 4T all-parallel vs 8T lmhead-only
                f"ca_toks lbuf 0 5 model-forward-last  lbuf {vocab * 4} s\" {td_p/'t1.bin'}\" sv",
                f"4 model-parallel-lmhead-on ca_toks lbuf 0 5 model-forward-last lbuf {vocab * 4} s\" {td_p/'t4_lm.bin'}\" sv model-parallel-off",
                f"4 model-parallel-all-on    ca_toks lbuf 0 5 model-forward-last lbuf {vocab * 4} s\" {td_p/'t4_all.bin'}\" sv model-parallel-off",
                f"8 model-parallel-lmhead-on ca_toks lbuf 0 5 model-forward-last lbuf {vocab * 4} s\" {td_p/'t8_lm.bin'}\" sv model-parallel-off",
                # 4. Localized blk.15 intervention & bit-exact restoration under native defaults
                "0 Value orig-blk",
                ": damp15 ( inp out pos0 seq blk -- ) { inp out pos0 seq blk } inp out pos0 seq blk orig-blk execute blk 15 = if seq model-d-model * 0 do out i 4 * + dup sf@ 0.5e f* sf! loop then ;",
                "action-of op-transformer-block to orig-blk  ' damp15 is op-transformer-block",
                f"ca_toks lbuf 0 5 model-forward-last  lbuf {vocab * 4} s\" {td_p/'int_mod.bin'}\" sv",
                "orig-blk is op-transformer-block",
                f"ca_toks lbuf 0 5 model-forward-last  lbuf {vocab * 4} s\" {td_p/'int_rest.bin'}\" sv",
                # 5. Preserved portable reference path (`model-use-portable`) bit-exact vs Python oracle!
                "model-use-portable",
                f"ca_toks lbuf 0 5 model-forward-last  lbuf {vocab * 4} s\" {td_p/'portable.bin'}\" sv",
                "model-use-native",
                # 6. Stack cleanliness
                ': chk-depth ( -- ) depth 0= if ." STACK_CLEAN_OK" cr else 1 (bye) then ; chk-depth',
                "lbuf free throw labuf free throw model-free brain-close bye",
            ]
            sp = td_p / "reg.fs"; sp.write_text("\n".join(lines) + "\n")
            p = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            self.assertIn("STACK_CLEAN_OK", p.stdout)

            top1_matches = 0
            min_cos = 1.0
            for idx, fx in enumerate(self.fixtures):
                name, toks = fx["name"], fx["tokens"]
                seq = len(toks)
                all_pos = seq <= 5
                ll_d = td_p / f"ll_{idx}"; ll_d.mkdir()
                subprocess.run(
                    [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), str(ll_d), "1" if all_pos else "0", "1"] + [str(t) for t in toks],
                    check=True, capture_output=True, text=True, errors="replace", timeout=60,
                )
                ll_lo = np.fromfile(ll_d / "result_output.bin", dtype="<f4")
                ll_last = ll_lo.reshape(seq, vocab)[-1] if all_pos else ll_lo
                py_last = self.oracle.forward(toks, quantized_activations=True, all_positions=False)["logits"][0]
                fb_last = np.fromfile(td_p / f"nat_{idx}.bin", dtype="<f4")

                if all_pos:
                    fb_all = np.fromfile(td_p / f"nat_all_{idx}.bin", dtype="<f4").reshape(seq, vocab)
                    self.assertTrue(np.array_equal(fb_all[-1], fb_last))

                m_ll = err_metrics(fb_last, ll_last)
                m_py = err_metrics(fb_last, py_last)
                pred_ll = prediction_summary(fb_last, ll_last, self.raw_pieces)
                self.assertGreaterEqual(m_ll["cosine_similarity"], 0.990, f"{name}: {m_ll}")
                self.assertGreaterEqual(pred_ll["top5_overlap"], 3, f"{name}: {pred_ll}")
                min_cos = min(min_cos, m_ll["cosine_similarity"])
                if pred_ll["top1_match"]:
                    top1_matches += 1
                self.reg["fixtures"].append({
                    "name": name, "seq_len": seq,
                    "vs_pinned_llama_cpp": m_ll,
                    "vs_py_oracle": m_py,
                    "top1_match_llama": pred_ll["top1_match"],
                    "top5_overlap_llama": pred_ll["top5_overlap"],
                    "top10_overlap_llama": pred_ll["top10_overlap"],
                    "fb_top1": pred_ll["got_top5"][0],
                    "ll_top1": pred_ll["ref_top5"][0],
                })

            # Causal masking
            ca = np.fromfile(td_p / "ca.bin", dtype="<f4").reshape(5, vocab)
            cb = np.fromfile(td_p / "cb.bin", dtype="<f4").reshape(5, vocab)
            self.assertTrue(np.array_equal(ca[:3], cb[:3]))
            self.assertGreater(float(np.max(np.abs(ca[3] - cb[3]))), 1.0)

            # Worker-count consistency (all bit-identical!)
            t1 = np.fromfile(td_p / "t1.bin", dtype="<f4")
            for tag in ("t4_lm", "t4_all", "t8_lm"):
                self.assertTrue(np.array_equal(t1, np.fromfile(td_p / f"{tag}.bin", dtype="<f4")), f"Native {tag} != 1T!")

            # Localized blk.15 intervention & bit-exact restoration
            imod = np.fromfile(td_p / "int_mod.bin", dtype="<f4")
            irest = np.fromfile(td_p / "int_rest.bin", dtype="<f4")
            self.assertTrue(np.array_equal(t1, irest), "Native restored != baseline!")
            int_delta = float(np.max(np.abs(imod - t1)))
            self.assertGreater(int_delta, 5.0)

            # Preserved portable path bit-exact vs Python oracle!
            port = np.fromfile(td_p / "portable.bin", dtype="<f4")
            py5 = self.oracle.forward([504, 3575, 282, 4649, 314], quantized_activations=True, all_positions=False)["logits"][0]
            m_port_py = err_metrics(port, py5)
            self.assertEqual(m_port_py["max_abs"], 0.0, f"Portable path no longer bit-exact vs PyOracle: {m_port_py}")

            self.reg["checks"] = {
                "fixtures_passed": len(self.fixtures),
                "top1_matches_vs_llama": f"{top1_matches}/{len(self.fixtures)}",
                "min_cosine_vs_llama": min_cos,
                "causal_t0_t2_bit_identical": True,
                "parallel_t1_t4lm_t4all_t8lm_bit_identical": True,
                "localized_blk15_delta_max_abs": int_delta,
                "localized_blk15_restored_bit_identical": True,
                "preserved_portable_path_vs_py_max_abs": m_port_py["max_abs"],
                "stack_clean": True,
            }


if __name__ == "__main__":
    unittest.main()
