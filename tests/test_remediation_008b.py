"""Experiment 008B independent remediation regression suite.

Validates:
  1. Q8_1 representability contract (F03):
     - Exact reproduction of reviewer's finite 2048.0 overflow case (status=3, exception)
     - Exact FP16 s boundary: +-2047.0 / +-2047.4 accepted (bit-exact vs GGML & Python),
       +-2047.5 / +-2048.0 rejected (status=3)
     - Finite inputs whose derived fp16(d) overflows (status=2) vs nearby representable
       large mixed-sign inputs (status=0, bit-exact vs GGML & Python)
     - Non-finite inputs (NaN in any lane, +Inf, -Inf) rejected identically (status=1)
       by both portable Forth and native ARM64 NEON
     - Multi-block failure in non-zero block index and zero-length no-op (n=0)
     - Ordinary model activation distributions and downstream Q4_1 x Q8_1 dots (finite, exact)
  2. Fully portable execution configuration & cache validity (F04):
     - `forthbrain-use-portable` selects every expected portable Forth operation
     - `forthbrain-use-portable` / `forthbrain-use-native` invalidate active KV caches
       and reject stale cached steps until `kv-reset` or `kv-rebuild`
     - Narrower selectors (`model-use-portable`, `attn-use-portable`) preserve unrelated
       user-defined deferred operations
     - Full cached forward pass after `forthbrain-use-portable` matches independent Python
       cached oracle bit-for-bit (`max_abs == 0.0`).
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

import numpy as np

from tests.oracle_model_forward import gemv_q4_1_q8_1_vec_py, get_oracle
from tests.oracle_transformer_block import quantize_f32_to_q8_1_py

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"

Q8_1_OK = 0
Q8_1_ERR_NONFINITE = 1
Q8_1_ERR_D_OVERFLOW = 2
Q8_1_ERR_S_OVERFLOW = 3


def pack_q4_1_block(d_f16: float, m_f16: float, q4: list[int]) -> bytes:
    assert len(q4) == 32
    nib = bytes(((q4[i + 16] & 0x0F) << 4) | (q4[i] & 0x0F) for i in range(16))
    return struct.pack("<ee", d_f16, m_f16) + nib


class TestRemediation008B(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fb_q = ct.CDLL(str(BUILD / "libforth_quantize.dylib"))
        cls.fb_q41 = ct.CDLL(str(BUILD / "libforth_q4_1.dylib"))
        cls.ggml_opt = ct.CDLL(str(BUILD / "libggml_opt_driver.dylib"))

        cls.q81_native = cls.fb_q.quantize_f32_q8_1_forth_neon
        cls.q81_native.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
        cls.q81_native.restype = ct.c_int

        cls.q81_ggml = cls.ggml_opt.ggml_quant_q8_1
        cls.q81_ggml.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
        cls.q81_ggml.restype = None

        cls.dot_q41_native = cls.fb_q41.dot_q4_1_q8_1_forth_neon
        cls.dot_q41_native.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        cls.dot_q41_native.restype = ct.c_float

    def test_01_q8_1_boundary_contract_native_and_portable(self):
        """Verify portable and native Q8_1 enforce identical representability contracts."""
        rng = np.random.default_rng(0x008B0001)

        # (name, input_f32, expected_status)
        cases = [
            # Reviewer's exact reproduction & nearby representable inputs
            ("reviewer_finite_2048", np.full(32, 2048.0, dtype=np.float32), Q8_1_ERR_S_OVERFLOW),
            ("nearby_pos_2047", np.full(32, 2047.0, dtype=np.float32), Q8_1_OK),
            ("nearby_pos_2047_4", np.full(32, 2047.4, dtype=np.float32), Q8_1_OK),
            ("boundary_pos_2047_5", np.full(32, 2047.5, dtype=np.float32), Q8_1_ERR_S_OVERFLOW),
            # Negative boundary cases
            ("nearby_neg_2047", np.full(32, -2047.0, dtype=np.float32), Q8_1_OK),
            ("nearby_neg_2047_4", np.full(32, -2047.4, dtype=np.float32), Q8_1_OK),
            ("boundary_neg_2047_5", np.full(32, -2047.5, dtype=np.float32), Q8_1_ERR_S_OVERFLOW),
            ("neg_2048", np.full(32, -2048.0, dtype=np.float32), Q8_1_ERR_S_OVERFLOW),
            # Finite inputs with large magnitude: d-overflow vs cancelling representable
            ("finite_d_overflow_pos", np.array([8.4e6, -8.4e6] + [0.0] * 30, dtype=np.float32), Q8_1_ERR_D_OVERFLOW),
            ("finite_d_overflow_fltmax", np.array([3.4e38] + [0.0] * 31, dtype=np.float32), Q8_1_ERR_D_OVERFLOW),
            ("finite_d_near_max_cancelling", np.array([8.3e6, -8.3e6] + [0.0] * 30, dtype=np.float32), Q8_1_OK),
            ("mixed_sign_3000_cancelling", np.array([3000.0] * 16 + [-3000.0] * 16, dtype=np.float32), Q8_1_OK),
            # Non-finite inputs (including reviewer's NaN-in-ones block)
            ("reviewer_nan_in_ones", np.array([np.nan] + [1.0] * 31, dtype=np.float32), Q8_1_ERR_NONFINITE),
            ("nan_last_lane", np.array([1.0] * 31 + [np.nan], dtype=np.float32), Q8_1_ERR_NONFINITE),
            ("pos_inf_first_lane", np.array([np.inf] + [1.0] * 31, dtype=np.float32), Q8_1_ERR_NONFINITE),
            ("neg_inf_mid_lane", np.array([1.0] * 17 + [-np.inf] + [1.0] * 14, dtype=np.float32), Q8_1_ERR_NONFINITE),
            # Multi-block: valid block 0 + overflowing block 1
            ("multiblock_blk1_s_overflow", np.concatenate([
                rng.normal(0.0, 1.0, 32).astype(np.float32),
                np.full(32, 2048.0, dtype=np.float32),
            ]), Q8_1_ERR_S_OVERFLOW),
            ("multiblock_blk1_nan", np.concatenate([
                rng.normal(0.0, 1.0, 32).astype(np.float32),
                np.array([0.0] * 15 + [np.nan] + [0.0] * 16, dtype=np.float32),
            ]), Q8_1_ERR_NONFINITE),
            # Ordinary model activation distributions and zeros
            ("all_zeros", np.zeros(32, dtype=np.float32), Q8_1_OK),
            ("neg_zeros", np.full(32, -0.0, dtype=np.float32), Q8_1_OK),
            ("ordinary_model_K1536", rng.normal(0.0, 1.5, 1536).astype(np.float32), Q8_1_OK),
            ("heavy_tail_ordinary_K1536", rng.normal(0.0, 25.0, 1536).astype(np.float32), Q8_1_OK),
        ]

        # Test C ABI directly + compare valid cases bit-for-bit vs GGML and Python
        w_zero_m = pack_q4_1_block(1.0, 0.0, [1] * 32)  # matches reviewer's zero-m Q4_1 weight block
        w_nonzero_m = pack_q4_1_block(0.5, -0.25, [i % 16 for i in range(32)])

        for name, arr, expected in cases:
            nb = len(arr) // 32
            sentinel = bytes([0xA5] * (nb * 36))
            out_buf = bytearray(sentinel)
            out_np = np.frombuffer(out_buf, dtype=np.uint8)
            rc = self.q81_native(arr.ctypes.data_as(ct.POINTER(ct.c_float)), out_np.ctypes.data, len(arr))
            self.assertEqual(rc, expected, f"C native status mismatch on {name}: got={rc} exp={expected}")

            if expected == Q8_1_OK:
                got_bytes = bytes(out_buf)
                ref_py = quantize_f32_to_q8_1_py(arr, "even")
                ref_ggml = np.empty(nb * 36, dtype=np.uint8)
                self.q81_ggml(arr.ctypes.data_as(ct.POINTER(ct.c_float)), ref_ggml.ctypes.data, len(arr))
                self.assertEqual(got_bytes, ref_py, f"Valid case {name} not bit-exact vs Python")
                self.assertEqual(got_bytes, ref_ggml.tobytes(), f"Valid case {name} not bit-exact vs GGML")

                # Verify every produced block has finite fp16 d and s and yields finite Q4_1 dot
                for b in range(nb):
                    d_u16, s_u16 = struct.unpack_from("<HH", got_bytes, b * 36)
                    self.assertNotEqual(d_u16 & 0x7C00, 0x7C00, f"{name} blk {b} non-finite d")
                    self.assertNotEqual(s_u16 & 0x7C00, 0x7C00, f"{name} blk {b} non-finite s")

                if nb == 1:
                    for w_blk in (w_zero_m, w_nonzero_m):
                        w_arr = np.frombuffer(w_blk, dtype=np.uint8)
                        dot_val = float(self.dot_q41_native(w_arr.ctypes.data, out_np.ctypes.data, 32))
                        ref_dot = float(gemv_q4_1_q8_1_vec_py(w_blk, got_bytes, 1, 32)[0])
                        self.assertTrue(math.isfinite(dot_val), f"{name} produced non-finite dot {dot_val}")
                        self.assertLessEqual(abs(dot_val - ref_dot), max(1e-3, abs(ref_dot) * 1e-5))
            elif nb == 1:
                # Single-block failure must not clobber destination with +Inf/NaN header
                self.assertEqual(bytes(out_buf), sentinel, f"Failed single block {name} unexpectedly wrote dst")

        # Zero-length call must return OK
        self.assertEqual(self.q81_native(None, 0, 0), Q8_1_OK)

        # Now verify portable Forth AND native Forth inside Gforth agree identically on every case
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
                ": catch-q ( x q n xt -- ior ) catch dup if >r 2drop drop r> then ;",
                "create wblk 20 allot  wblk 20 $11 fill  $3c00 wblk u16!  0 wblk 2 + u16!",
            ]
            for idx, (name, arr, expected) in enumerate(cases):
                in_p = td_p / f"in_{idx}.bin"
                arr.tofile(in_p)
                nb = len(arr) // 32
                lines.append(f"{arr.nbytes} allocate throw constant x_{idx}")
                lines.append(f"{nb * 36} allocate throw constant qp_{idx}")
                lines.append(f"{nb * 36} allocate throw constant qn_{idx}")
                lines.append(f's" {in_p}" r/o open-file throw value fd_{idx} x_{idx} {arr.nbytes} fd_{idx} read-file throw drop fd_{idx} close-file throw')
                lines.append(f'x_{idx} qp_{idx} {len(arr)} quantize-f32>q8_1-scalar-checked')
                lines.append(f'x_{idx} qn_{idx} {len(arr)} quantize-f32>q8_1-forth-neon-checked')
                lines.append(f'." CASE={name} " swap 0 .r ." ," 0 .r')
                lines.append(f"x_{idx} qp_{idx} {len(arr)} ' quantize-f32>q8_1-scalar catch-q")
                lines.append(f"x_{idx} qn_{idx} {len(arr)} ' quantize-f32>q8_1-forth-neon catch-q")
                lines.append(f'."  EX=" swap 0 .r ." ," 0 .r cr')
                if expected == Q8_1_OK:
                    lines.append(f'qp_{idx} {nb * 36} s" {td_p / f"p_{idx}.bin"}" sv')
                    lines.append(f'qn_{idx} {nb * 36} s" {td_p / f"n_{idx}.bin"}" sv')
                    if nb == 1:
                        lines.append(f'." DOT={name} " wblk qp_{idx} 32 dot-q4_1-q8_1 f. cr')
            lines.append("bye")
            sp = td_p / "q81_contract.fs"
            sp.write_text("\n".join(lines) + "\n")
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)

            parsed = {}
            dots = {}
            for ln in pr.stdout.splitlines():
                if ln.startswith("CASE="):
                    parts = ln.split()
                    cname = parts[0].split("=", 1)[1]
                    sp_rc, sn_rc = [int(v) for v in parts[1].split(",")]
                    ep_ex, en_ex = [int(v) for v in parts[2].split("=", 1)[1].split(",")]
                    parsed[cname] = (sp_rc, sn_rc, ep_ex, en_ex)
                elif ln.startswith("DOT="):
                    parts = ln.split()
                    dots[parts[0].split("=", 1)[1]] = float(parts[1])

            for idx, (name, arr, expected) in enumerate(cases):
                self.assertIn(name, parsed, f"Missing Gforth result for {name}")
                sp_rc, sn_rc, ep_ex, en_ex = parsed[name]
                self.assertEqual(sp_rc, expected, f"Portable status mismatch on {name}")
                self.assertEqual(sn_rc, expected, f"Native status mismatch on {name}")
                self.assertEqual(ep_ex, en_ex, f"Portable vs native exception ID mismatch on {name}")
                if expected == Q8_1_OK:
                    self.assertEqual(ep_ex, 0, f"Valid case {name} threw unexpectedly")
                    pb = (td_p / f"p_{idx}.bin").read_bytes()
                    nb_bytes = (td_p / f"n_{idx}.bin").read_bytes()
                    self.assertEqual(pb, nb_bytes, f"Portable vs native bytes differ on {name}")
                    if len(arr) == 32:
                        self.assertTrue(math.isfinite(dots[name]), f"Portable dot non-finite on {name}")
                else:
                    self.assertNotEqual(ep_ex, 0, f"Invalid case {name} did not throw")

    def test_02_fully_portable_selector_and_cache_validity(self):
        """Verify `forthbrain-use-portable` selects every portable op, invalidates KV cache, and matches Python oracle bit-for-bit."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        toks = [504, 3575, 282, 4649, 314]
        seq = len(toks)
        vocab = 49152
        tinit = " ".join(f"{t} ," for t in toks)

        oracle = get_oracle(SMOL_MODEL)
        ref = oracle.forward_cached(toks, quantized_activations=True)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sc = f"""include {ROOT / 'src/kv-cache.fs'}
s" {SMOL_MODEL}" brain-open
1 model-alloc  {seq} kv-alloc
Create toks {tinit}
{vocab * 4} allocate throw constant lo
: sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
: chk-xt ( xt1 xt2 ca u -- )
  2swap = if ." XT_OK=" type cr else ." XT_FAIL=" type cr 1 (bye) then ;
: custom-silu ( g u d n -- ) silu-mul-f32 ;

: run-all ( -- )
  forthbrain-use-native kv-reset
  toks {seq} lo model-cached-prefill
  kv-valid? if ." NATIVE_VALID_OK" cr else 1 (bye) then

  forthbrain-use-portable
  kv-valid? 0= if ." PORTABLE_SWITCH_INVALIDATED_OK" cr else 1 (bye) then
  504 lo ['] model-cached-step catch 0<> if 2drop ." STALE_AFTER_PORTABLE_REJ_OK" cr else 1 (bye) then

  action-of matvec-q4-q8                ['] gemv-q4-q8-scalar           s" matvec-q4-q8" chk-xt
  action-of op-matvec-q4_1              ['] gemv-q4_1-q8_1-scalar       s" op-matvec-q4_1" chk-xt
  action-of op-matvec-q8_0              ['] gemv-q8_0-q8_0-scalar       s" op-matvec-q8_0" chk-xt
  action-of op-quant-q8_0               ['] quantize-f32>q8_0-scalar    s" op-quant-q8_0" chk-xt
  action-of op-quant-q8_1               ['] quantize-f32>q8_1-scalar    s" op-quant-q8_1" chk-xt
  action-of op-attn-cached              ['] causal-gqa-attn-cached-f32  s" op-attn-cached" chk-xt
  action-of op-attn                     ['] causal-gqa-attn-f32         s" op-attn" chk-xt
  action-of op-rmsnorm                  ['] rms-norm-f32                s" op-rmsnorm" chk-xt
  action-of op-rope                     ['] rope-norm-f32               s" op-rope" chk-xt
  action-of op-silu-mul                 ['] silu-mul-f32                s" op-silu-mul" chk-xt
  action-of op-transformer-block        ['] transformer-block-forward   s" op-transformer-block" chk-xt
  action-of op-transformer-block-cached ['] transformer-block-cached    s" op-transformer-block-cached" chk-xt
  action-of op-lm-head                  ['] model-lm-head-one           s" op-lm-head" chk-xt

  lo kv-rebuild
  kv-valid? if ." PORTABLE_REBUILD_VALID_OK" cr else 1 (bye) then
  lo {vocab * 4} s" {td_p / 'portable_logits.bin'}" sv

  forthbrain-use-native
  kv-valid? 0= if ." NATIVE_SWITCH_INVALIDATED_OK" cr else 1 (bye) then
  lo kv-rebuild
  kv-valid? if ." NATIVE_REBUILD_VALID_OK" cr else 1 (bye) then

  ['] custom-silu is op-silu-mul
  model-use-portable
  action-of op-silu-mul ['] custom-silu = if ." NARROW_MODEL_PRESERVED_OK" cr else 1 (bye) then
  attn-use-portable
  action-of op-silu-mul ['] custom-silu = if ." NARROW_ATTN_PRESERVED_OK" cr else 1 (bye) then
  forthbrain-use-portable
  action-of op-silu-mul ['] silu-mul-f32 = if ." FULL_PORTABLE_RESTORED_SILU_OK" cr else 1 (bye) then ;

run-all
lo free throw kv-free model-free brain-close bye
"""
            sp = td_p / "portable_cfg.fs"
            sp.write_text(sc)
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)

            required_tags = [
                "NATIVE_VALID_OK",
                "PORTABLE_SWITCH_INVALIDATED_OK",
                "STALE_AFTER_PORTABLE_REJ_OK",
                "PORTABLE_REBUILD_VALID_OK",
                "NATIVE_SWITCH_INVALIDATED_OK",
                "NATIVE_REBUILD_VALID_OK",
                "NARROW_MODEL_PRESERVED_OK",
                "NARROW_ATTN_PRESERVED_OK",
                "FULL_PORTABLE_RESTORED_SILU_OK",
            ]
            for tag in required_tags:
                self.assertIn(tag, pr.stdout, f"Missing check {tag}\n{pr.stdout}")

            got_l = np.fromfile(td_p / "portable_logits.bin", dtype="<f4")
            max_abs = float(np.max(np.abs(got_l - ref["logits"][-1])))
            self.assertEqual(max_abs, 0.0, f"forthbrain-use-portable logits max_abs={max_abs} != 0.0")


if __name__ == "__main__":
    unittest.main()
