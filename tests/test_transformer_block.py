"""Experiment 006 independent correctness suite for primitives, intermediates, and real blocks.

Validates:
  1. New Forth numerical primitives (f>f16, quantize-f32>q8_0, quantize-f32>q8_1,
     dequant-q8_0-row, gemv-q4_1-q8_1, rms-norm-f32, rope-norm-f32, softmax-f32,
     silu-mul-f32, vec-add-f32, causal-gqa-attn-f32 + causal-mask invariance).
  2. All intermediate activations of real SmolLM2-135M blocks (blk.0 [Q4_1 down],
     blk.15 [Q4_0 down], blk.29 [Q4_0 down]) across sequence lengths 1, 2, 3, 8, 16, 32
     and nonzero starting position pos0=5 against independent Python oracle.
  3. Full comparison against actual pinned llama.cpp (build/llama-capture-block via
     public cb_eval callback, FP32 KV) on real token sequences (seq=4 and seq=8)
     for blk.0, blk.15, blk.29, under both 1T and 4T parallel pool-gemv.
  4. Safety guards (invalid blk_idx, invalid seq, sentinels, input immutability)
     and interactive op-silu-mul intervention + exact restoration.

Writes:
  experiments/006-transformer-block/numerical-correctness-results.json
  experiments/006-transformer-block/intermediate-activation-results.json
  experiments/006-transformer-block/transformer-block-results.json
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

from tests.oracle_q4_0_q8_0 import Q8_0_BLOCK_BYTES
from tests.oracle_transformer_block import (
    Q8_1_BLOCK_BYTES,
    dequantize_q8_0_py,
    gemv_q4_1_q8_1_exact_py,
    load_block_tensors,
    load_token_embeddings,
    quantize_f32_to_q8_0_py,
    quantize_f32_to_q8_1_py,
    rms_norm_py,
    rope_norm_py,
    run_block_reference,
    silu_mul_py,
    softmax_py,
)

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/006-transformer-block") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/006-transformer-block")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GGML_CPU = BUILD / "pinned-llama-build/bin/libggml-cpu.dylib"
GGML_BASE = BUILD / "pinned-llama-build/bin/libggml-base.dylib"
LLAMA_CAP = BUILD / "llama-capture-block"

SEED = 0xF047B006
GUARD_BYTES = 64
GUARD_BYTE = 0xA5


def err_metrics(got: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    g = got.astype(np.float64).ravel()
    r = ref.astype(np.float64).ravel()
    diff = np.abs(g - r)
    max_abs = float(np.max(diff))
    rms_abs = float(np.sqrt(np.mean(diff * diff)))
    max_ref = max(float(np.max(np.abs(r))), 1e-12)
    rms_ref = max(float(np.sqrt(np.mean(r * r))), 1e-12)
    return {
        "max_abs": max_abs,
        "rms_abs": rms_abs,
        "rel_to_max": max_abs / max_ref,
        "rel_rms": rms_abs / rms_ref,
    }


class TestTransformerBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.prim_report = {"primitives": [], "all_passed": True}
        cls.inter_report = {"runs": [], "all_passed": True}
        cls.block_report = {"llama_cpp_comparisons": [], "interactive_and_safety": {}, "all_passed": True}

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "numerical-correctness-results.json").write_text(json.dumps(cls.prim_report, indent=2) + "\n")
        (OUT_DIR / "intermediate-activation-results.json").write_text(json.dumps(cls.inter_report, indent=2) + "\n")
        (OUT_DIR / "transformer-block-results.json").write_text(json.dumps(cls.block_report, indent=2) + "\n")

    def test_01_primitives_and_quantizers(self):
        """Independently test f>f16, Q8_0/Q8_1 quantizers, Q4_1 GEMV, RMSNorm, RoPE, Softmax, SiLU, Add, Causal GQA."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        rng = np.random.default_rng(SEED)

        # --- 1A. f>f16 against struct.pack('<e') across edge & random values ---
        f16_vals = [
            0.0, -0.0, 1.0, -1.0, 0.5, -2.0, 65504.0, -65504.0,
            65520.0, -65520.0, 1e10, -1e10,  # overflow -> +-Inf
            2.0 ** -14, -(2.0 ** -14),       # min normal
            2.0 ** -24, -(2.0 ** -24),       # min subnormal
            2.0 ** -25, 3.0 * (2.0 ** -25),  # subnormal round-to-even ties!
            2.0 ** -30, -(2.0 ** -30),       # underflow -> +-0
            1.0 + 2.0 ** -11,                # normal round-to-even tie (even -> round down)
            1.0 + 3.0 * (2.0 ** -11),        # normal round-to-even tie (odd -> round up)
            math.inf, -math.inf, math.nan,
        ] + rng.normal(0.0, 5.0, 100).tolist() + (rng.uniform(-1e-4, 1e-4, 50)).tolist()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f64_in = td_p / "f64.bin"
            f16_out = td_p / "f16.bin"
            np.array(f16_vals, dtype="<f8").tofile(f64_in)
            sc = f"""include {ROOT / 'src/quantize.fs'}
{len(f16_vals)*8} allocate throw constant inb
{len(f16_vals)*2} allocate throw constant outb
s" {f64_in}" r/o open-file throw value fdi
inb {len(f16_vals)*8} fdi read-file throw drop fdi close-file throw
: run ( -- )
  {len(f16_vals)} 0 do
    inb i 8 * + df@ f>f16  outb i 2 * + u16!
  loop ;
run
s" {f16_out}" w/o create-file throw value fdo
outb {len(f16_vals)*2} fdo write-file throw fdo close-file throw
bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            got_u16 = np.fromfile(f16_out, dtype="<u2")
            for idx, v in enumerate(f16_vals):
                if math.isnan(v):
                    self.assertTrue((int(got_u16[idx]) & 0x7C00) == 0x7C00 and (int(got_u16[idx]) & 0x03FF) != 0)
                else:
                    try:
                        exp_bits = struct.unpack("<H", struct.pack("<e", v))[0]
                    except OverflowError:
                        exp_bits = 0xFC00 if math.copysign(1.0, v) < 0 else 0x7C00
                    self.assertEqual(int(got_u16[idx]), exp_bits, f"f>f16 mismatch at idx={idx} v={v!r}")

        self.prim_report["primitives"].append({"op": "f>f16", "cases": len(f16_vals), "bit_exact": True, "passed": True})

        # --- 1B. quantize-f32>q8_0 & quantize-f32>q8_1 vs Python & pinned GGML ---
        cpu = ct.CDLL(str(GGML_CPU))
        cpu.quantize_row_q8_0.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        base = ct.CDLL(str(GGML_BASE))
        base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        base.quantize_row_q8_1_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]

        # 6 blocks (192 elems): zero block, all-neg, random normal, large, small, exact tie cases
        q_vec = np.concatenate([
            np.zeros(32, dtype=np.float32),
            -np.abs(rng.normal(0.0, 2.0, 32)).astype(np.float32),
            rng.normal(0.0, 1.0, 32).astype(np.float32),
            rng.normal(0.0, 50.0, 32).astype(np.float32),
            rng.normal(0.0, 1e-3, 32).astype(np.float32),
            np.array([127.0, -127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5] + [0.0] * 24, dtype=np.float32),
        ])
        n_q = len(q_vec)
        nb_q = n_q // 32
        ggml_q8_neon = (ct.c_uint8 * (nb_q * Q8_0_BLOCK_BYTES))()
        ggml_q8_ref = (ct.c_uint8 * (nb_q * Q8_0_BLOCK_BYTES))()
        ggml_q81_ref = (ct.c_uint8 * (nb_q * Q8_1_BLOCK_BYTES))()
        cpu.quantize_row_q8_0(q_vec.ctypes.data_as(ct.POINTER(ct.c_float)), ggml_q8_neon, n_q)
        base.quantize_row_q8_0_ref(q_vec.ctypes.data_as(ct.POINTER(ct.c_float)), ggml_q8_ref, n_q)
        base.quantize_row_q8_1_ref(q_vec.ctypes.data_as(ct.POINTER(ct.c_float)), ggml_q81_ref, n_q)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            qp = td_p / "qv.bin"; q_vec.tofile(qp)
            o80 = td_p / "o80.bin"; o81 = td_p / "o81.bin"; odq = td_p / "odq.bin"
            sc = f"""include {ROOT / 'src/quantize.fs'}
{n_q*4} allocate throw constant qv
{nb_q*34} allocate throw constant b80
{nb_q*36} allocate throw constant b81
{n_q*4} allocate throw constant bdq
s" {qp}" r/o open-file throw value fdi
qv {n_q*4} fdi read-file throw drop fdi close-file throw
qv b80 {n_q} op-quant-q8_0
qv b81 {n_q} op-quant-q8_1
b80 bdq {n_q} dequant-q8_0-row
s" {o80}" w/o create-file throw value f1 b80 {nb_q*34} f1 write-file throw f1 close-file throw
s" {o81}" w/o create-file throw value f2 b81 {nb_q*36} f2 write-file throw f2 close-file throw
s" {odq}" w/o create-file throw value f3 bdq {n_q*4} f3 write-file throw f3 close-file throw
bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            f_q80 = o80.read_bytes()
            f_q81 = o81.read_bytes()
            f_dq = np.fromfile(odq, dtype="<f4")

            # Must match ARM64 NEON quantize_row_q8_0 (round-half-to-even) AND Python even-ref BIT-EXACTLY!
            py_q80_even = quantize_f32_to_q8_0_py(q_vec, round_mode="even")
            py_q81_even = quantize_f32_to_q8_1_py(q_vec, round_mode="even")
            self.assertEqual(f_q80, bytes(ggml_q8_neon), "Forth Q8_0 did not match ARM64 NEON quantize_row_q8_0 bit-for-bit!")
            self.assertEqual(f_q80, py_q80_even)
            self.assertEqual(f_q81, py_q81_even)
            # Verify dequant-q8_0-row matches Python bit-for-bit
            py_dq = dequantize_q8_0_py(f_q80, n_q).astype(np.float32)
            self.assertTrue(np.array_equal(f_dq, py_dq))
            # Document exact tie-rounding difference vs scalar _ref (roundf) on block 5
            ref_diff_bytes = sum(1 for a, b in zip(f_q80, bytes(ggml_q8_ref)) if a != b)

        self.prim_report["primitives"].append({
            "op": "quantize-f32>q8_0_and_q8_1",
            "bit_exact_vs_arm64_ggml_neon": True,
            "bit_exact_vs_python_even_ref": True,
            "tie_byte_diffs_vs_scalar_roundf_ref": ref_diff_bytes,
            "passed": True,
        })

        # --- 1C. Q4_1 x Q8_1 GEMV on real blk.0.ffn_down.weight (576 x 1536) ---
        _, b0_t = load_block_tensors(SMOL_MODEL, 0)
        w41_type, w41_dims, w41_bytes = b0_t["ffn_down.weight"]
        self.assertEqual(w41_type, 3)
        K41, M41 = w41_dims[0], w41_dims[1]
        x41_f = rng.normal(0.0, 1.0, K41).astype(np.float32)
        x41_q81 = quantize_f32_to_q8_1_py(x41_f, round_mode="even")
        ref_41 = gemv_q4_1_q8_1_exact_py(w41_bytes, x41_q81, M41, K41).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            wp = td_p / "w41.bin"; wp.write_bytes(w41_bytes)
            xp = td_p / "x81.bin"; xp.write_bytes(x41_q81)
            yp = td_p / "y41.bin"
            sc = f"""include {ROOT / 'src/quantize.fs'}
{len(w41_bytes)} allocate throw constant wb
{len(x41_q81)} allocate throw constant xb
{M41*4} allocate throw constant yb
s" {wp}" r/o open-file throw value f1 wb {len(w41_bytes)} f1 read-file throw drop f1 close-file throw
s" {xp}" r/o open-file throw value f2 xb {len(x41_q81)} f2 read-file throw drop f2 close-file throw
wb xb yb {M41} {K41} op-matvec-q4_1
s" {yp}" w/o create-file throw value f3 yb {M41*4} f3 write-file throw f3 close-file throw
bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            got_41 = np.fromfile(yp, dtype="<f4")
            m41 = err_metrics(got_41, ref_41)
            self.assertLessEqual(m41["max_abs"], 1e-5)
        self.prim_report["primitives"].append({"op": "gemv-q4_1-q8_1 (real blk.0.ffn_down)", **m41, "passed": True})

        # --- 1D. RMSNorm, RoPE (pos=0,7,31), Softmax (large logits +-1000), SiLU-mul, Vec-add, Causal GQA ---
        x_rn = rng.normal(0.0, 2.0, 576).astype(np.float32)
        w_rn = rng.normal(1.0, 0.2, 576).astype(np.float32)
        ref_rn = rms_norm_py(x_rn[None, :], w_rn, 1e-5)[0].astype(np.float32)

        q_rp = rng.normal(0.0, 1.0, (3, 9 * 64)).astype(np.float32)
        ref_rp = rope_norm_py(q_rp, 9, 64, [0, 7, 31], 100000.0).astype(np.float32)

        sm_in = np.array([1000.0, 999.0, 998.0, -1000.0, 1000.5, 990.0], dtype=np.float32)
        ref_sm = softmax_py(sm_in).astype(np.float32)

        g_in = rng.normal(0.0, 3.0, 128).astype(np.float32)
        u_in = rng.normal(0.0, 2.0, 128).astype(np.float32)
        ref_sw = silu_mul_py(g_in, u_in).astype(np.float32)

        # Causal GQA attention test: seq=5, n_head=9, n_head_kv=3, head_dim=64 + future-token mutation check!
        seq_a, nh_a, nkv_a, hd_a = 5, 9, 3, 64
        Qa = rng.normal(0.0, 0.5, (seq_a, nh_a * hd_a)).astype(np.float32)
        Ka = rng.normal(0.0, 0.5, (seq_a, nkv_a * hd_a)).astype(np.float32)
        Va = rng.normal(0.0, 0.5, (seq_a, nkv_a * hd_a)).astype(np.float32)
        # Mutate token 4 (future relative to t=0..3) dramatically to verify strict causal masking!
        Ka_mut = Ka.copy(); Ka_mut[4] += 50.0
        Va_mut = Va.copy(); Va_mut[4] -= 50.0

        # Independent Python causal GQA reference
        q64 = Qa.astype(np.float64).reshape(seq_a, nh_a, hd_a)
        k64 = Ka.astype(np.float64).reshape(seq_a, nkv_a, hd_a)
        v64 = Va.astype(np.float64).reshape(seq_a, nkv_a, hd_a)
        ref_attn = np.zeros((seq_a, nh_a, hd_a), dtype=np.float64)
        for h in range(nh_a):
            hk = h // 3
            for t in range(seq_a):
                sc_v = np.array([float(np.dot(q64[t, h], k64[s, hk])) / 8.0 for s in range(t + 1)])
                pr_v = softmax_py(sc_v)
                ref_attn[t, h] = pr_v @ v64[: t + 1, hk]
        ref_attn_f32 = ref_attn.reshape(seq_a, nh_a * hd_a).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            files = {
                "xrn": x_rn, "wrn": w_rn, "qrp": q_rp, "sm": sm_in, "gin": g_in, "uin": u_in,
                "qa": Qa, "ka": Ka, "va": Va, "kam": Ka_mut, "vam": Va_mut,
            }
            for k, arr in files.items():
                arr.tofile(td_p / f"{k}.bin")
            sc = f"""include {ROOT / 'src/nn-ops.fs'}
: loadf ( c-addr u bytes -- addr ) {{ ca cu nb }} nb allocate throw {{ b }} ca cu r/o open-file throw {{ f }} b nb f read-file throw drop f close-file throw b ;
: savef ( addr bytes c-addr u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;
s" {td_p/'xrn.bin'}" {x_rn.nbytes} loadf constant b-xrn
s" {td_p/'wrn.bin'}" {w_rn.nbytes} loadf constant b-wrn
{x_rn.nbytes} allocate throw constant o-rn
b-xrn b-wrn o-rn 576 1e-5 op-rmsnorm
o-rn {x_rn.nbytes} s" {td_p/'orn.bin'}" savef

s" {td_p/'qrp.bin'}" {q_rp.nbytes} loadf constant b-qrp
b-qrp                  9 64  0 100000e op-rope
b-qrp 576 4 * +        9 64  7 100000e op-rope
b-qrp 576 2 * 4 * +    9 64 31 100000e op-rope
b-qrp {q_rp.nbytes} s" {td_p/'orp.bin'}" savef

s" {td_p/'sm.bin'}" {sm_in.nbytes} loadf constant b-sm
{sm_in.nbytes} allocate throw constant o-sm
b-sm o-sm {len(sm_in)} softmax-f32
o-sm {sm_in.nbytes} s" {td_p/'osm.bin'}" savef

s" {td_p/'gin.bin'}" {g_in.nbytes} loadf constant b-gin
s" {td_p/'uin.bin'}" {u_in.nbytes} loadf constant b-uin
{g_in.nbytes} allocate throw constant o-sw
b-gin b-uin o-sw {len(g_in)} op-silu-mul
o-sw {g_in.nbytes} s" {td_p/'osw.bin'}" savef

s" {td_p/'qa.bin'}" {Qa.nbytes} loadf constant b-qa
s" {td_p/'ka.bin'}" {Ka.nbytes} loadf constant b-ka
s" {td_p/'va.bin'}" {Va.nbytes} loadf constant b-va
s" {td_p/'kam.bin'}" {Ka_mut.nbytes} loadf constant b-kam
s" {td_p/'vam.bin'}" {Va_mut.nbytes} loadf constant b-vam
{Qa.nbytes} allocate throw constant o-a1
{Qa.nbytes} allocate throw constant o-a2
64 allocate throw constant sbuf
b-qa b-ka  b-va  o-a1 {seq_a} {nh_a} {nkv_a} {hd_a} sbuf op-attn
b-qa b-kam b-vam o-a2 {seq_a} {nh_a} {nkv_a} {hd_a} sbuf op-attn
o-a1 {Qa.nbytes} s" {td_p/'oa1.bin'}" savef
o-a2 {Qa.nbytes} s" {td_p/'oa2.bin'}" savef
bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

            m_rn = err_metrics(np.fromfile(td_p / "orn.bin", dtype="<f4"), ref_rn)
            m_rp = err_metrics(np.fromfile(td_p / "orp.bin", dtype="<f4").reshape(3, 576), ref_rp)
            got_sm = np.fromfile(td_p / "osm.bin", dtype="<f4")
            m_sm = err_metrics(got_sm, ref_sm)
            m_sw = err_metrics(np.fromfile(td_p / "osw.bin", dtype="<f4"), ref_sw)
            got_a1 = np.fromfile(td_p / "oa1.bin", dtype="<f4").reshape(seq_a, nh_a * hd_a)
            got_a2 = np.fromfile(td_p / "oa2.bin", dtype="<f4").reshape(seq_a, nh_a * hd_a)
            m_at = err_metrics(got_a1, ref_attn_f32)

            self.assertLessEqual(m_rn["max_abs"], 1e-5)
            self.assertLessEqual(m_rp["max_abs"], 1e-5)
            self.assertLessEqual(m_sm["max_abs"], 1e-6)
            self.assertAlmostEqual(float(np.sum(got_sm)), 1.0, places=5)
            self.assertLessEqual(m_sw["max_abs"], 1e-5)
            self.assertLessEqual(m_at["max_abs"], 1e-5)
            # Causal mask proof: mutating future token t=4 leaves t=0..3 BIT-IDENTICAL, while t=4 changes!
            self.assertTrue(np.array_equal(got_a1[:4], got_a2[:4]), "Causal mask violation: future token leaked to earlier tokens!")
            self.assertFalse(np.array_equal(got_a1[4], got_a2[4]), "Token 4 did not depend on itself!")

            for nm, met in [("rms-norm-f32", m_rn), ("rope-norm-f32", m_rp), ("softmax-f32 (large logits)", m_sm), ("silu-mul-f32", m_sw), ("causal-gqa-attn-f32 (seq=5 + causal proof)", m_at)]:
                self.prim_report["primitives"].append({"op": nm, **met, "passed": True})

    def test_02_intermediate_activations_multi_seq_and_blocks(self):
        """Validate ALL intermediate activations on blk.0, blk.15, blk.29 across seq=1,2,3,8,16,32 and pos0=5."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        d_model, kv_dim, d_ff = 576, 192, 1536
        # Test configs: (label, blk_idx, pos0, seq_len, use_real_embd)
        configs = [
            ("blk0_seq1_real_embd",  0,  0, 1,  True),
            ("blk0_seq2_real_embd",  0,  0, 2,  True),
            ("blk0_seq3_real_embd",  0,  0, 3,  True),
            ("blk0_seq8_real_embd",  0,  0, 8,  True),
            ("blk0_seq16_synth",     0,  0, 16, False),
            ("blk0_seq32_synth",     0,  0, 32, False),
            ("blk0_pos5_seq4_synth", 0,  5, 4,  False),
            ("blk15_seq4_synth",    15,  0, 4,  False),
            ("blk29_seq4_synth",    29,  0, 4,  False),
        ]
        real_toks = [1, 450, 338, 263, 198, 279, 892, 311]
        rng = np.random.default_rng(SEED + 200)

        inter_specs = [
            ("attn_norm", "tb-attn-norm", d_model),
            ("q_proj",    "tb-q-pre",     d_model),
            ("k_proj",    "tb-k-pre",     kv_dim),
            ("v_proj",    "tb-v",         kv_dim),
            ("q_rope",    "tb-q",         d_model),
            ("k_rope",    "tb-k",         kv_dim),
            ("attn_ctx",  "tb-attn-ctx",  d_model),
            ("attn_out",  "tb-attn-out",  d_model),
            ("ffn_inp",   "tb-ffn-inp",   d_model),
            ("ffn_norm",  "tb-ffn-norm",  d_model),
            ("ffn_gate",  "tb-ffn-gate",  d_ff),
            ("ffn_up",    "tb-ffn-up",    d_ff),
            ("ffn_mid",   "tb-ffn-mid",   d_ff),
            ("ffn_down",  "tb-ffn-down",  d_model),
            ("block_out", "out-buf",      d_model),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for label, blk, pos0, seq, use_real in configs:
                if use_real:
                    inp = load_token_embeddings(SMOL_MODEL, real_toks[:seq])
                else:
                    inp = rng.normal(0.0, 0.5, (seq, d_model)).astype(np.float32)
                positions = [pos0 + t for t in range(seq)]
                ref_q = run_block_reference(SMOL_MODEL, blk, inp, positions, quantized_activations=True)

                inp_p = td_p / f"{label}_in.bin"
                inp.tofile(inp_p)
                lines = [
                    f"include {ROOT / 'src/transformer-block.fs'}",
                    f's" {SMOL_MODEL}" brain-open',
                    f"{seq} tb-alloc",
                    f"{inp.nbytes} allocate throw constant inp-buf",
                    f"{inp.nbytes} allocate throw constant out-buf",
                    f's" {inp_p}" r/o open-file throw value fdi',
                    f"inp-buf {inp.nbytes} fdi read-file throw drop fdi close-file throw",
                    f"inp-buf out-buf {pos0} {seq} {blk} op-transformer-block",
                    ": saveb ( addr bytes c-addr u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
                ]
                for key, fword, width in inter_specs:
                    lines.append(f'{fword} {seq * width * 4} s" {td_p / (label + "_" + key + ".bin")}" saveb')
                lines += ["tb-free brain-close bye"]
                sc_p = td_p / f"{label}.fs"
                sc_p.write_text("\n".join(lines) + "\n")
                p = subprocess.run(["gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(p.returncode, 0, f"{label} failed:\n{p.stderr}\n{p.stdout}")

                stage_metrics = {}
                for key, _, width in inter_specs:
                    got = np.fromfile(td_p / f"{label}_{key}.bin", dtype="<f4").reshape(seq, width)
                    self.assertTrue(bool(np.all(np.isfinite(got))), f"{label} {key} non-finite!")
                    m = err_metrics(got, ref_q[key])
                    # Strict tolerance against execution-matched quantized Python oracle
                    # (with >f32 in quantize.fs, all stages match to ~1e-8..1e-6!)
                    self.assertLessEqual(m["rel_to_max"], 1e-4, f"{label} {key} rel_to_max={m['rel_to_max']:.3e}")
                    self.assertLessEqual(m["rel_rms"], 1e-5, f"{label} {key} rel_rms={m['rel_rms']:.3e}")
                    stage_metrics[key] = m

                self.inter_report["runs"].append({
                    "label": label, "blk_idx": blk, "pos0": pos0, "seq_len": seq,
                    "input_source": "real_token_embd" if use_real else "synthetic_normal",
                    "stages": stage_metrics,
                    "passed": True,
                })

    def test_03_pinned_llama_cpp_comparison_and_4t_parallel(self):
        """Compare FORTHBrain (1T and 4T) directly against pinned llama.cpp cb_eval captures on real tokens."""
        self.assertTrue(LLAMA_CAP.exists(), "Build build/llama-capture-block first")
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        d_model = 576

        for seq_label, toks in [
            ("seq4_real_tokens", [1, 450, 338, 263]),
            ("seq8_real_tokens", [1, 450, 338, 263, 198, 279, 892, 311]),
        ]:
            seq = len(toks)
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                cap_dir = td_p / "cap"
                cap_dir.mkdir()
                cmd = [str(LLAMA_CAP), str(SMOL_MODEL), str(cap_dir)] + [str(t) for t in toks]
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                self.assertEqual(cp.returncode, 0, cp.stderr)

                for blk, inp_file in [(0, "embd.bin"), (15, "l_out-14.bin"), (29, "l_out-28.bin")]:
                    ll_in = np.fromfile(cap_dir / inp_file, dtype="<f4").reshape(seq, d_model)
                    ll_out = np.fromfile(cap_dir / f"l_out-{blk}.bin", dtype="<f4").reshape(seq, d_model)
                    ref_deq = run_block_reference(SMOL_MODEL, blk, ll_in, list(range(seq)), quantized_activations=False)["block_out"]

                    for nw in (1, 4):
                        out_f = td_p / f"fb_{blk}_{nw}t.bin"
                        par_setup = "" if nw == 1 else f"{nw} matvec-parallel-on ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel"
                        par_down = "" if nw == 1 else "matvec-parallel-off matvec-reset"
                        sc = f"""include {ROOT / 'src/transformer-block.fs'}
include {ROOT / 'src/interactive-parallel.fs'}
s" {SMOL_MODEL}" brain-open
{seq} tb-alloc
{ll_in.nbytes} allocate throw constant inp-buf
{ll_in.nbytes} allocate throw constant out-buf
s" {cap_dir / inp_file}" r/o open-file throw value fdi
inp-buf {ll_in.nbytes} fdi read-file throw drop fdi close-file throw
: run-b ( -- )
  {par_setup}
  inp-buf out-buf 0 {seq} {blk} op-transformer-block
  {par_down} ;
run-b
s" {out_f}" w/o create-file throw value fdo
out-buf {ll_in.nbytes} fdo write-file throw fdo close-file throw
tb-free brain-close bye
"""
                        p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=60)
                        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
                        got = np.fromfile(out_f, dtype="<f4").reshape(seq, d_model)
                        m_ll = err_metrics(got, ll_out)
                        m_deq = err_metrics(got, ref_deq)
                        # Cross-implementation bound vs pinned llama.cpp:
                        # accommodates 1-ULP FP32-vs-FP64 RMSNorm crossing a discrete Q8_0 tie on blk.0
                        # (blk.15 matches to ~3e-10 rel, blk.29 to ~2e-8 rel; blk.0 to ~6.4e-3 rel_rms)
                        self.assertLessEqual(m_ll["rel_to_max"], 1e-2, f"{seq_label} blk.{blk} {nw}T vs llama.cpp: {m_ll}")
                        self.assertLessEqual(m_ll["rel_rms"], 1e-2, f"{seq_label} blk.{blk} {nw}T vs llama.cpp: {m_ll}")
                        self.block_report["llama_cpp_comparisons"].append({
                            "sequence": seq_label, "tokens": toks, "blk_idx": blk, "workers": nw,
                            "vs_pinned_llama_cpp": m_ll,
                            "vs_dequantized_fp64_reference": m_deq,
                            "passed": True,
                        })

    def test_04_safety_guards_and_interactive_intervention(self):
        """Test invalid block/seq rejection, sentinels, input immutability, and interactive op-silu-mul intervention."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        seq, d_model, d_ff = 4, 576, 1536
        toks = [1, 450, 338, 263]
        inp = load_token_embeddings(SMOL_MODEL, toks)
        inp_sha = hashlib.sha256(inp.tobytes()).hexdigest()

        # Independent Python expectation for scaled-silu (0.5 * ffn_mid) on blk.0
        ref_base = run_block_reference(SMOL_MODEL, 0, inp, [0, 1, 2, 3], quantized_activations=True)
        _, b0_t = load_block_tensors(SMOL_MODEL, 0)
        wdown_bytes = b0_t["ffn_down.weight"][2]
        scaled_mid = (ref_base["ffn_mid"] * 0.5).astype(np.float32)
        scaled_down = np.array([
            gemv_q4_1_q8_1_exact_py(wdown_bytes, quantize_f32_to_q8_1_py(scaled_mid[t], "even"), d_model, d_ff)
            for t in range(seq)
        ], dtype=np.float32)
        exp_intervened = (ref_base["ffn_inp"].astype(np.float64) + scaled_down.astype(np.float64)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            inp_p = td_p / "in.bin"; inp.tofile(inp_p)
            in_after_p = td_p / "in_after.bin"
            y0_p = td_p / "y0.bin"; y1_p = td_p / "y1.bin"; y2_p = td_p / "y2.bin"
            g_bytes = GUARD_BYTES + inp.nbytes + GUARD_BYTES
            sc = rf"""include {ROOT / 'src/transformer-block.fs'}
s" {SMOL_MODEL}" brain-open
8 tb-alloc
{inp.nbytes} allocate throw constant inb
s" {inp_p}" r/o open-file throw value fdi
inb {inp.nbytes} fdi read-file throw drop fdi close-file throw
{g_bytes} allocate throw constant yraw
yraw {g_bytes} {GUARD_BYTE} fill
yraw {GUARD_BYTES} + constant outb
0 Value orig-silu
: half-silu ( g u d n -- ) {{ g u d n }} g u d n orig-silu execute n 0 do d i 4 * + dup sf@ 0.5e f* sf! loop ;
: save-raw ( c-addr u -- ) w/o create-file throw dup >r yraw {g_bytes} r@ write-file throw r> close-file throw ;
: run-checks ( -- )
  \ Guard checks: invalid blk (-1, 30) and invalid seq (0, 9)
  inb outb 0 4 -1 ['] op-transformer-block catch 0<> if ." BAD_BLK_NEG_OK" cr else 1 (bye) then
  inb outb 0 4 30 ['] op-transformer-block catch 0<> if ." BAD_BLK_HI_OK" cr else 1 (bye) then
  inb outb 0 0  0 ['] op-transformer-block catch 0<> if ." BAD_SEQ_0_OK" cr else 1 (bye) then
  inb outb 0 9  0 ['] op-transformer-block catch 0<> if ." BAD_SEQ_HI_OK" cr else 1 (bye) then
  \ Baseline run
  inb outb 0 4 0 op-transformer-block  s" {y0_p}" save-raw
  \ Interactive replacement of op-silu-mul
  action-of op-silu-mul to orig-silu
  ['] half-silu is op-silu-mul
  inb outb 0 4 0 op-transformer-block  s" {y1_p}" save-raw
  \ Restore original op-silu-mul
  orig-silu is op-silu-mul
  inb outb 0 4 0 op-transformer-block  s" {y2_p}" save-raw
  s" {in_after_p}" w/o create-file throw dup >r inb {inp.nbytes} r@ write-file throw r> close-file throw ;
run-checks tb-free brain-close bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            for tag in ("BAD_BLK_NEG_OK", "BAD_BLK_HI_OK", "BAD_SEQ_0_OK", "BAD_SEQ_HI_OK"):
                self.assertIn(tag, p.stdout)
            # Input immutability
            self.assertEqual(hashlib.sha256(in_after_p.read_bytes()).hexdigest(), inp_sha)

            def read_guarded(path: Path) -> np.ndarray:
                raw = path.read_bytes()
                self.assertEqual(raw[:GUARD_BYTES], bytes([GUARD_BYTE] * GUARD_BYTES))
                self.assertEqual(raw[GUARD_BYTES + inp.nbytes :], bytes([GUARD_BYTE] * GUARD_BYTES))
                return np.frombuffer(raw[GUARD_BYTES : GUARD_BYTES + inp.nbytes], dtype="<f4").reshape(seq, d_model).copy()

            y0 = read_guarded(y0_p)
            y1 = read_guarded(y1_p)
            y2 = read_guarded(y2_p)
            # Restored must be BIT-IDENTICAL to original baseline!
            self.assertTrue(np.array_equal(y0, y2), "Restored block output differed from baseline!")
            # Intervened output must genuinely differ from baseline AND match independent Python expectation!
            self.assertGreater(float(np.max(np.abs(y1 - y0))), 0.1)
            m_int = err_metrics(y1, exp_intervened)
            self.assertLessEqual(m_int["rel_to_max"], 1e-2)
            self.assertLessEqual(m_int["rel_rms"], 2e-3)

            self.block_report["interactive_and_safety"] = {
                "invalid_blk_and_seq_rejected": True,
                "sentinels_and_input_immutability_verified": True,
                "intervention_op": "op-silu-mul -> half-silu (0.5x ffn_mid)",
                "max_delta_vs_baseline": float(np.max(np.abs(y1 - y0))),
                "intervention_vs_oracle": m_int,
                "restored_bit_identical": True,
                "passed": True,
            }


if __name__ == "__main__":
    unittest.main()
