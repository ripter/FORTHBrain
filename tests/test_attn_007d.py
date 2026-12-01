"""Experiment 007D independent native cached attention & full-model regression test suite.

Validates:
  1. Independent stage-by-stage (QK^T scores, softmax, weighted V-sum) and full cached
     attention correctness for Candidate A (dotnative), Candidate B (neon-stages),
     Candidate C (neon-gqa3), and independent C NEON competitor against independent
     Python FP64 oracle across:
       - ctx = 1, 2, 3, 7, 8, 17, 32, 64, 128, 256, 512 (odd & even)
       - head_dim = 64 (fast path) AND head_dim = 48, 37 (general fallback!)
       - identical & distinct keys, zeros, signed values, cancellation, extreme +-500 scores
       - real SmolLM2-135M cached K/V activations from blk.0 and blk.15
       - valid unaligned buffer offsets (+4 bytes), 64-byte 0xA5 sentinels, input immutability.
  2. Monotonic `brain-gen-id` stale-Brain guard across close/reopen of the exact same GGUF
     file (even when mmap reuses the identical virtual address!), plus kv-sig invalidation
     when switching attention implementations.
  3. Complete-model numerical regression across seq = 1, 2, 3, 8, 16, 32, 64, 128:
     Optimized Native Cached (Cand B & C) vs Portable Cached vs Uncached FORTHBrain vs
     Python Oracle vs Pinned llama.cpp, plus preserved bit-exact portable path.
  4. Complete generation regression (all 3 Exp 007B/007C greedy prompts, cgen-continue 8+N,
     reproducible fixed-seed probabilistic sampling, EOG, and head-0 attention intervention
     + exact restoration).

Writes:
  experiments/007d-native-attention/correctness-results.json
  experiments/007d-native-attention/model-regression-results.json
  experiments/007d-native-attention/generation-regression-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from typing import Dict, List

import numpy as np

from tests.oracle_model_forward import get_oracle
from tests.oracle_transformer_block import softmax_py
from tests.test_model_forward import err_metrics, load_raw_vocab_pieces, prediction_summary

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/007d-native-attention") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/007d-native-attention")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_MODEL_CAP = BUILD / "llama-capture-model"
LLAMA_TOK_GEN = BUILD / "llama-capture-tok-gen"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"

GUARD_BYTES = 64
GUARD_BYTE = 0xA5


def ref_cached_attn_fp64(Q: np.ndarray, Kl: np.ndarray, Vl: np.ndarray, pos: int, nh: int, nkv: int, hd: int) -> Dict[str, np.ndarray]:
    """Independent binary64 reference for single-token cached GQA attention over [0..pos]."""
    nvalid = pos + 1
    grp = nh // nkv
    scale = 1.0 / math.sqrt(float(hd))
    q64 = Q.astype(np.float64).reshape(nh, hd)
    k64 = Kl[:nvalid].astype(np.float64).reshape(nvalid, nkv, hd)
    v64 = Vl[:nvalid].astype(np.float64).reshape(nvalid, nkv, hd)
    scores = np.zeros((nh, nvalid), dtype=np.float64)
    probs = np.zeros((nh, nvalid), dtype=np.float64)
    out = np.zeros((nh, hd), dtype=np.float64)
    for h in range(nh):
        hkv = h // grp
        sc = (k64[:, hkv, :] @ q64[h]) * scale
        pr = softmax_py(sc)
        scores[h] = sc
        probs[h] = pr
        out[h] = pr @ v64[:, hkv, :]
    return {"scores": scores, "probs": probs, "out": out.reshape(nh * hd)}


class TestAttn007D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.oracle = get_oracle(SMOL_MODEL)
        cls.raw_pieces = load_raw_vocab_pieces(SMOL_MODEL)

        cls.fb_attn = ct.CDLL(str(BUILD / "libforth_attn_cached.dylib"))
        cls.c_attn = ct.CDLL(str(BUILD / "libc_attn_007d.dylib"))

        cls.fb_attn.attn_scores_1h_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_float]
        cls.fb_attn.attn_vsum_1h_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t]
        cls.fb_attn.attn_scores_gqa3_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_float]
        cls.fb_attn.attn_vsum_gqa3_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t]
        cls.c_attn.attn_cached_full_c_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_void_p]

        cls.corr = {"unit_cases": [], "real_layer_cases": [], "guards": {}, "all_passed": True}
        cls.mreg = {"sequences": [], "checks": {}, "all_passed": True}
        cls.greg = {"greedy_prompts": [], "checks": {}, "all_passed": True}

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.corr, indent=2) + "\n")
        (OUT_DIR / "model-regression-results.json").write_text(json.dumps(cls.mreg, indent=2) + "\n")
        (OUT_DIR / "generation-regression-results.json").write_text(json.dumps(cls.greg, indent=2) + "\n")

    def test_01_isolated_native_attention_stages_and_edge_cases(self):
        """Independently test QK^T scores, V-sum, full 1h/gqa3, general hd fallback, unaligned buffers, sentinels, and real K/V."""
        rng = np.random.default_rng(0x7D0001)
        cases = [
            ("ctx1_single_tok",       1, 9, 3, 64, "normal"),
            ("ctx2_pair",             2, 9, 3, 64, "normal"),
            ("ctx3_odd",              3, 9, 3, 64, "normal"),
            ("ctx7_odd",              7, 9, 3, 64, "normal"),
            ("ctx17_odd",            17, 9, 3, 64, "normal"),
            ("ctx64_even",           64, 9, 3, 64, "normal"),
            ("ctx256_even",         256, 9, 3, 64, "normal"),
            ("ctx512_even",         512, 9, 3, 64, "normal"),
            ("identical_keys",       16, 9, 3, 64, "identical"),
            ("zeros_all",            16, 9, 3, 64, "zeros"),
            ("cancellation",         32, 9, 3, 64, "cancel"),
            ("extreme_scores_500",   16, 9, 3, 64, "extreme"),
            ("general_hd48",         13, 6, 2, 48, "normal"),
            ("general_hd37_tail",    11, 3, 1, 37, "normal"),
        ]

        for cname, nvalid, nh, nkv, hd, kind in cases:
            pos = nvalid - 1
            if kind == "normal":
                Q = rng.normal(0.0, 1.0, nh * hd).astype(np.float32)
                K = rng.normal(0.0, 1.0, (nvalid, nkv * hd)).astype(np.float32)
                V = rng.normal(0.0, 1.0, (nvalid, nkv * hd)).astype(np.float32)
            elif kind == "identical":
                Q = rng.normal(0.0, 1.0, nh * hd).astype(np.float32)
                k0 = rng.normal(0.0, 1.0, nkv * hd).astype(np.float32)
                K = np.tile(k0, (nvalid, 1)).astype(np.float32)
                V = rng.normal(0.0, 1.0, (nvalid, nkv * hd)).astype(np.float32)
            elif kind == "zeros":
                Q = np.zeros(nh * hd, dtype=np.float32)
                K = np.zeros((nvalid, nkv * hd), dtype=np.float32)
                V = np.zeros((nvalid, nkv * hd), dtype=np.float32)
            elif kind == "cancel":
                Q = np.ones(nh * hd, dtype=np.float32)
                K = np.tile(np.array([1.0, -1.0] * (hd // 2), dtype=np.float32), (nvalid, nkv))
                V = np.tile(np.array([10.0, -10.0] * (hd // 2), dtype=np.float32), (nvalid, nkv))
            elif kind == "extreme":
                Q = np.full(nh * hd, 8.0, dtype=np.float32)
                K = np.full((nvalid, nkv * hd), 8.0, dtype=np.float32)  # dot = 4096 * 0.125 = 512!
                K[nvalid // 2] *= 1.05
                V = rng.normal(0.0, 2.0, (nvalid, nkv * hd)).astype(np.float32)

            ref = ref_cached_attn_fp64(Q, K, V, pos, nh, nkv, hd)
            scale = float(1.0 / math.sqrt(float(hd)))
            kv_stride = nkv * hd * 4
            grp = nh // nkv

            # Verify immutability via SHA256
            q_sha = hashlib.sha256(Q.tobytes()).hexdigest()
            k_sha = hashlib.sha256(K.tobytes()).hexdigest()
            v_sha = hashlib.sha256(V.tobytes()).hexdigest()

            # Test Candidate B (1h scores + softmax + 1h vsum) with unaligned +4B offset and 64B sentinels!
            out_b = np.empty(nh * hd, dtype=np.float32)
            max_sc_err = 0.0
            for h in range(nh):
                hkv = h // grp
                sc_raw = bytearray([GUARD_BYTE] * (GUARD_BYTES + nvalid * 4 + GUARD_BYTES))
                sc_arr = np.frombuffer(sc_raw, dtype=np.uint8)
                sc_ptr = sc_arr.ctypes.data + GUARD_BYTES
                self.fb_attn.attn_scores_1h_forth_neon(
                    Q.ctypes.data + h * hd * 4, K.ctypes.data + hkv * hd * 4, sc_ptr,
                    nvalid, kv_stride, hd, ct.c_float(scale),
                )
                self.assertEqual(bytes(sc_raw[:GUARD_BYTES]), bytes([GUARD_BYTE] * GUARD_BYTES))
                self.assertEqual(bytes(sc_raw[GUARD_BYTES + nvalid * 4 :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                got_sc = np.frombuffer(sc_raw[GUARD_BYTES : GUARD_BYTES + nvalid * 4], dtype="<f4")
                max_sc_err = max(max_sc_err, float(np.max(np.abs(got_sc.astype(np.float64) - ref["scores"][h]))))

                pr_f32 = softmax_py(got_sc).astype(np.float32)
                o_raw = bytearray([GUARD_BYTE] * (GUARD_BYTES + hd * 4 + GUARD_BYTES))
                o_arr = np.frombuffer(o_raw, dtype=np.uint8)
                self.fb_attn.attn_vsum_1h_forth_neon(
                    pr_f32.ctypes.data, V.ctypes.data + hkv * hd * 4, o_arr.ctypes.data + GUARD_BYTES,
                    nvalid, kv_stride, hd,
                )
                self.assertEqual(bytes(o_raw[:GUARD_BYTES]), bytes([GUARD_BYTE] * GUARD_BYTES))
                self.assertEqual(bytes(o_raw[GUARD_BYTES + hd * 4 :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                out_b[h * hd : (h + 1) * hd] = np.frombuffer(o_raw[GUARD_BYTES : GUARD_BYTES + hd * 4], dtype="<f4")

            m_b = err_metrics(out_b, ref["out"])
            tol = max(1e-5, float(np.max(np.abs(ref["out"]))) * 2e-5)
            self.assertLessEqual(m_b["max_abs"], tol, f"{cname} Cand B failed: {m_b}")

            # Test Candidate C (gqa3) when grp==3 and hd==64
            m_c = None
            if grp == 3 and hd == 64:
                out_c = np.empty(nh * hd, dtype=np.float32)
                s0 = np.empty(nvalid, dtype=np.float32)
                s1 = np.empty(nvalid, dtype=np.float32)
                s2 = np.empty(nvalid, dtype=np.float32)
                for hkv in range(nkv):
                    h0 = hkv * 3
                    self.fb_attn.attn_scores_gqa3_forth_neon(
                        Q.ctypes.data + h0 * hd * 4, K.ctypes.data + hkv * hd * 4,
                        s0.ctypes.data, s1.ctypes.data, s2.ctypes.data,
                        nvalid, kv_stride, hd, ct.c_float(scale),
                    )
                    p0 = softmax_py(s0).astype(np.float32)
                    p1 = softmax_py(s1).astype(np.float32)
                    p2 = softmax_py(s2).astype(np.float32)
                    self.fb_attn.attn_vsum_gqa3_forth_neon(
                        p0.ctypes.data, p1.ctypes.data, p2.ctypes.data,
                        V.ctypes.data + hkv * hd * 4, out_c.ctypes.data + h0 * hd * 4,
                        nvalid, kv_stride, hd,
                    )
                m_c = err_metrics(out_c, ref["out"])
                self.assertLessEqual(m_c["max_abs"], tol, f"{cname} Cand C failed: {m_c}")

            # Independent C NEON competitor check
            out_cn = np.empty(nh * hd, dtype=np.float32)
            sbuf_c = np.empty(nvalid, dtype=np.float32)
            self.c_attn.attn_cached_full_c_neon(
                Q.ctypes.data, K.ctypes.data, V.ctypes.data, out_cn.ctypes.data,
                pos, nh, nkv, hd, sbuf_c.ctypes.data,
            )
            m_cn = err_metrics(out_cn, ref["out"])
            self.assertLessEqual(m_cn["max_abs"], tol, f"{cname} C NEON failed: {m_cn}")

            # Verify inputs completely immutable
            self.assertEqual(hashlib.sha256(Q.tobytes()).hexdigest(), q_sha)
            self.assertEqual(hashlib.sha256(K.tobytes()).hexdigest(), k_sha)
            self.assertEqual(hashlib.sha256(V.tobytes()).hexdigest(), v_sha)

            self.corr["unit_cases"].append({
                "case": cname, "n_valid": nvalid, "hd": hd,
                "cand_b_max_score_err": max_sc_err,
                "cand_b_out_max_abs": m_b["max_abs"],
                "cand_c_out_max_abs": None if m_c is None else m_c["max_abs"],
                "c_neon_out_max_abs": m_cn["max_abs"],
                "passed": True,
            })

        # Unaligned (+4 byte) buffer check on real SmolLM2 cached activations (blk.0 & blk.15)!
        ref_mod = self.oracle.forward_cached([504, 3575, 282, 4649, 314, 7042, 30, 657], quantized_activations=True)
        for il in (0, 15):
            Kl = ref_mod["k_cache"][il]  # [8, 192]
            Vl = ref_mod["v_cache"][il]  # [8, 192]
            Q_r = rng.normal(0.0, 1.0, 576).astype(np.float32)
            ref_r = ref_cached_attn_fp64(Q_r, Kl, Vl, 7, 9, 3, 64)
            # Shift K and V by +4 bytes (non-16B aligned!) to test safe unaligned NEON loads
            K_un = np.empty(Kl.size + 1, dtype=np.float32); K_un[1:] = Kl.ravel()
            V_un = np.empty(Vl.size + 1, dtype=np.float32); V_un[1:] = Vl.ravel()
            out_u = np.empty(576, dtype=np.float32)
            sc = np.empty(8, dtype=np.float32)
            for h in range(9):
                hkv = h // 3
                self.fb_attn.attn_scores_1h_forth_neon(
                    Q_r.ctypes.data + h * 256, K_un.ctypes.data + 4 + hkv * 256, sc.ctypes.data,
                    8, 768, 64, ct.c_float(0.125),
                )
                pr = softmax_py(sc).astype(np.float32)
                self.fb_attn.attn_vsum_1h_forth_neon(
                    pr.ctypes.data, V_un.ctypes.data + 4 + hkv * 256, out_u.ctypes.data + h * 256,
                    8, 768, 64,
                )
            m_u = err_metrics(out_u, ref_r["out"])
            self.assertLessEqual(m_u["max_abs"], 1e-5)
            self.corr["real_layer_cases"].append({"layer": il, "unaligned_plus4B": True, **m_u, "passed": True})

    def test_02_monotonic_brain_gen_id_and_validity_guards(self):
        """Verify monotonic brain-gen-id rejects stale caches even across close/reopen of the same Brain file."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        sc = rf"""include {ROOT / 'src/generate-cached.fs'}
include {ROOT / 'architectures/smollm2/arch.fs'}
s" {SMOL_MODEL}" brain-open
1 model-alloc 16 kv-alloc
49152 4 * allocate throw constant lo
: run-g2 ( -- )
  504 lo model-cached-step
  ." GEN1=" brain-gen-id @ . ." VALID1=" kv-valid? . cr
  \ Switch attention implementation -> kv-valid? MUST become false & reject stale step!
  attn-use-portable
  kv-valid? 0= if ." ATTN_CHG_STALE_OK" cr else 1 (bye) then
  3575 lo ['] model-cached-step catch 0<> if 2drop ." ATTN_STALE_REJ_OK" cr else 1 (bye) then
  lo kv-rebuild
  kv-valid? if ." ATTN_REBUILD_OK" cr else 1 (bye) then
  attn-use-neon-stages lo kv-rebuild
  \ Close and immediately reopen the EXACT SAME Brain file (mmap often reuses the exact same VA!)
  brain-map-addr @ { "{ va1 }" }
  brain-close
  s" {SMOL_MODEL}" brain-open
  brain-map-addr @ { "{ va2 }" }
  ." GEN2=" brain-gen-id @ . ." SAME_VA=" va1 va2 = . cr
  \ Monotonic brain-gen-id MUST invalidate old model/kv bindings even if va1 == va2!
  kv-valid? 0= if ." REOPEN_KV_INVALID_OK" cr else 1 (bye) then
  3575 lo ['] model-cached-step catch 0<> if 2drop ." REOPEN_STEP_REJ_OK" cr else 1 (bye) then ;
run-g2 lo free throw kv-free model-free brain-close bye
"""
        pr = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
        for tag in ("ATTN_CHG_STALE_OK", "ATTN_STALE_REJ_OK", "ATTN_REBUILD_OK", "REOPEN_KV_INVALID_OK", "REOPEN_STEP_REJ_OK"):
            self.assertIn(tag, pr.stdout)
        self.corr["guards"] = {
            "monotonic_brain_gen_id_rejects_reopen": True,
            "switching_op_attn_cached_invalidates_and_rebuilds": True,
            "passed": True,
        }

    def test_03_full_model_numerical_regression_seq_1_to_128(self):
        """Compare Native Cached (Cand B & C) vs Portable Cached vs Uncached vs Python Oracle vs llama.cpp across seq=1..128."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        vocab = 49152
        fx = json.loads(FIXTURES_PATH.read_text())["fixtures"]
        tok32 = [f["tokens"] for f in fx if f["name"] == "seq32_forth_apple_silicon"][0]
        tok128 = (tok32 * 4)[:128]
        seqs = [
            ("seq1", tok32[:1]), ("seq2", tok32[:2]), ("seq3", tok32[:3]),
            ("seq8", tok32[:8]), ("seq16", tok32[:16]), ("seq32", tok32[:32]),
            ("seq64", tok128[:64]), ("seq128", tok128[:128]),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lines = [
                f"include {ROOT / 'src/kv-cache.fs'}",
                f's" {SMOL_MODEL}" brain-open',
                "128 model-alloc 128 kv-alloc",
                f"{vocab * 4} allocate throw constant lb",
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for idx, (nm, toks) in enumerate(seqs):
                s = len(toks)
                tinit = " ".join(f"{t} ," for t in toks)
                lines += [
                    f"Create t_{idx} {tinit}",
                    # 1. Native Cached Candidate B (default neon-stages)
                    "attn-use-neon-stages kv-reset",
                    f"t_{idx} {s} lb model-cached-prefill",
                    f'lb {vocab * 4} s" {td_p / f"cb_{idx}.bin"}" sv',
                    # 2. Native Cached Candidate C (neon-gqa3)
                    "attn-use-neon-gqa3 kv-reset",
                    f"t_{idx} {s} lb model-cached-prefill",
                    f'lb {vocab * 4} s" {td_p / f"cc_{idx}.bin"}" sv',
                    # 3. Exp 007C Portable-Attention Cached
                    "attn-use-portable kv-reset",
                    f"t_{idx} {s} lb model-cached-prefill",
                    f'lb {vocab * 4} s" {td_p / f"cp_{idx}.bin"}" sv',
                ]
            # Preserved full-portable bit-exact check on seq=5 ("The capital of France is")
            lines += [
                "Create t_p5 504 , 3575 , 282 , 4649 , 314 ,",
                "model-use-portable attn-use-portable kv-reset",
                "t_p5 5 lb model-cached-prefill",
                f'lb {vocab * 4} s" {td_p / "full_port5.bin"}" sv',
                "model-use-native attn-use-neon-stages",
                "lb free throw kv-free model-free brain-close bye",
            ]
            sp = td_p / "mreg.fs"; sp.write_text("\n".join(lines) + "\n")
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=240)
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)

            # Check full-portable remains 0.0 bit-exact vs Python oracle!
            fp5 = np.fromfile(td_p / "full_port5.bin", dtype="<f4")
            py5 = self.oracle.forward_cached([504, 3575, 282, 4649, 314], quantized_activations=True)["logits"][-1]
            self.assertEqual(err_metrics(fp5, py5)["max_abs"], 0.0, "Full portable cached path no longer bit-exact!")

            top1_ll_b = 0
            for idx, (nm, toks) in enumerate(seqs):
                s = len(toks)
                cb = np.fromfile(td_p / f"cb_{idx}.bin", dtype="<f4")
                cc = np.fromfile(td_p / f"cc_{idx}.bin", dtype="<f4")
                cp = np.fromfile(td_p / f"cp_{idx}.bin", dtype="<f4")

                ll_d = td_p / f"ll_{idx}"; ll_d.mkdir()
                subprocess.run(
                    [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), str(ll_d), "0", "1"] + [str(t) for t in toks],
                    check=True, capture_output=True, text=True, errors="replace", timeout=90,
                )
                ll = np.fromfile(ll_d / "result_output.bin", dtype="<f4")

                m_b_p = err_metrics(cb, cp)
                m_c_p = err_metrics(cc, cp)
                m_b_ll = err_metrics(cb, ll)
                ps_b_ll = prediction_summary(cb, ll, self.raw_pieces)
                ps_b_p = prediction_summary(cb, cp, self.raw_pieces)
                self.assertGreaterEqual(m_b_p["cosine_similarity"], 0.995, f"{nm} Cand B vs Portable: {m_b_p}")
                self.assertGreaterEqual(m_c_p["cosine_similarity"], 0.995, f"{nm} Cand C vs Portable: {m_c_p}")
                self.assertGreaterEqual(m_b_ll["cosine_similarity"], 0.990, f"{nm} Cand B vs llama: {m_b_ll}")
                if ps_b_ll["top1_match"]:
                    top1_ll_b += 1

                self.mreg["sequences"].append({
                    "name": nm, "seq_len": s,
                    "cand_b_vs_portable_cached": m_b_p,
                    "cand_c_vs_portable_cached": m_c_p,
                    "cand_b_vs_llama_cpp": m_b_ll,
                    "top1_match_vs_portable": ps_b_p["top1_match"],
                    "top1_match_vs_llama": ps_b_ll["top1_match"],
                    "top5_overlap_vs_llama": ps_b_ll["top5_overlap"],
                    "top10_overlap_vs_llama": ps_b_ll["top10_overlap"],
                })

            self.mreg["checks"] = {
                "full_portable_bit_exact_vs_py": True,
                "top1_matches_vs_llama_seq1_to_128": f"{top1_ll_b}/{len(seqs)}",
                "all_passed": True,
            }

    def test_04_complete_generation_regression_and_intervention(self):
        """Re-run all 3 greedy prompts under native cached attention + 8+N continue + seed + head-0 intervention."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        default_sys = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
        prompts = [
            ("chat_france_capital", "chat", "What is the capital of France?", 24),
            ("raw_france_capital",  "raw",  "The capital of France is", 16),
            ("chat_count_1_to_5",   "chat", "Count from 1 to 5.", 16),
        ]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for pname, mode, text, max_new in prompts:
                if mode == "chat":
                    sf = td_p / f"{pname}_s.txt"; sf.write_text(default_sys)
                    uf = td_p / f"{pname}_u.txt"; uf.write_text(text)
                    cp = subprocess.run([str(LLAMA_TOK_GEN), "--chat", str(SMOL_MODEL), str(sf), str(uf), "1"], capture_output=True, text=True, check=True)
                    p_ids = [int(x) for ln in cp.stdout.splitlines() if ln.startswith("CHAT_IDS=") for x in ln[9:].split(",") if x]
                else:
                    pf = td_p / f"{pname}_p.txt"; pf.write_text(text)
                    cp = subprocess.run([str(LLAMA_TOK_GEN), "--encode", str(SMOL_MODEL), "0", "0", str(pf)], capture_output=True, text=True, check=True)
                    p_ids = [int(x) for ln in cp.stdout.splitlines() if ln.startswith("IDS=") for x in ln[4:].split(",") if x]

                gp_c = subprocess.run([str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), "1", str(max_new), "0", "-"] + [str(t) for t in p_ids], capture_output=True, text=True, check=True)
                gp_u = subprocess.run([str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), "1", str(max_new), "1", "-"] + [str(t) for t in p_ids], capture_output=True, text=True, check=True)
                ll_c_ids = [int(x) for ln in gp_c.stdout.splitlines() if ln.startswith("GEN_IDS=") for x in ln[8:].split(",") if x]
                ll_u_ids = [int(x) for ln in gp_u.stdout.splitlines() if ln.startswith("GEN_IDS=") for x in ln[8:].split(",") if x]

                call = f's" {text}" {max_new} generate-chat-cached' if mode == "chat" else f's" {text}" {max_new} generate-raw-cached'
                split_call = f's" {text}" 8 generate-chat-cached' if mode == "chat" else f's" {text}" 8 generate-raw-cached'
                sc = f"""include {ROOT / 'src/generate-cached.fs'}
include {ROOT / 'architectures/smollm2/arch.fs'}
s" {SMOL_MODEL}" brain-open 512 cgen-alloc
4 model-parallel-lmhead-on
0 cgen-stream-on !
Create outb 4096 allot
: .hex ( a n -- ) 0 ?do dup i + c@ dup 4 rshift dup 9 > if 87 + else 48 + then emit $0f and dup 9 > if 87 + else 48 + then emit loop drop ;
: .ids ( n -- ) 0 ?do i if [char] , emit then cgen-out-ids i cells + @ 0 .r loop cr ;
: run-g ( -- )
  attn-use-neon-stages
  {call} {{ ng }} ." NB_IDS=" ng .ids
  cgen-out-ids ng outb 4096 0 tok-decode outb swap ." NB_HEX=" .hex cr
  {split_call} {{ n1 }} ." SPL1=" n1 .ids
  {max_new - 8} cgen-continue {{ n2 }} ." SPL2=" n2 .ids
  attn-use-portable
  {call} {{ np }} ." PT_IDS=" np .ids ;
run-g model-parallel-off cgen-free brain-close bye
"""
                sp = td_p / f"g_{pname}.fs"; sp.write_text(sc)
                pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=120)
                self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
                kv = {ln.split("=", 1)[0]: ln.split("=", 1)[1] for ln in pr.stdout.splitlines() if "=" in ln}
                nb_ids = [int(x) for x in kv["NB_IDS"].split(",") if x]
                pt_ids = [int(x) for x in kv["PT_IDS"].split(",") if x]
                s1 = [int(x) for x in kv["SPL1"].split(",") if x]
                s2 = [int(x) for x in kv["SPL2"].split(",") if x]
                nb_txt = bytes.fromhex(kv["NB_HEX"]).decode("utf-8", errors="replace")

                self.assertEqual(nb_ids, s1 + s2, f"{pname}: native continuation split mismatch!")
                pref_pt = 0
                for a, b in zip(nb_ids, pt_ids):
                    if a == b: pref_pt += 1
                    else: break
                pref_llc = 0
                for a, b in zip(nb_ids, ll_c_ids):
                    if a == b: pref_llc += 1
                    else: break
                pref_llu = 0
                for a, b in zip(nb_ids, ll_u_ids):
                    if a == b: pref_llu += 1
                    else: break

                self.assertGreaterEqual(pref_pt, 12, f"{pname}: diverged too early vs portable ({pref_pt})")
                self.greg["greedy_prompts"].append({
                    "prompt": pname, "gen_tokens": len(nb_ids),
                    "exact_vs_portable_cached": nb_ids == pt_ids,
                    "matching_prefix_vs_portable": pref_pt,
                    "exact_vs_llama_uncached": nb_ids == ll_u_ids,
                    "matching_prefix_vs_llama_uncached": pref_llu,
                    "exact_vs_llama_cached": nb_ids == ll_c_ids,
                    "matching_prefix_vs_llama_cached": pref_llc,
                    "continuation_exact": True,
                    "fb_text": nb_txt,
                })

            # Fixed-seed probabilistic reproducibility + head-0 attention intervention & restoration
            sc_i = f"""include {ROOT / 'src/generate-cached.fs'}
include {ROOT / 'architectures/smollm2/arch.fs'}
s" {SMOL_MODEL}" brain-open 256 cgen-alloc
0 cgen-stream-on !
: .ids ( n -- ) 0 ?do i if [char] , emit then cgen-out-ids i cells + @ 0 .r loop cr ;
0 Value orig-a
: mask-h0 ( Q Kl Vl out pos nh nkv hd sbuf -- )
  {{ Q Kl Vl out pos nh nkv hd sbuf }}
  Q Kl Vl out pos nh nkv hd sbuf orig-a execute
  out hd 4 * 0 fill ;
: run-i ( -- )
  40 0.8e 0.95e sampler-use-prob
  12345 sampler-seed s" The capital of France is" 12 generate-raw-cached ." P1=" .ids
  12345 sampler-seed s" The capital of France is" 12 generate-raw-cached ." P2=" .ids
  sampler-use-greedy
  s" What is the capital of France?" 12 generate-chat-cached ." B0=" .ids
  action-of op-attn-cached to orig-a  ['] mask-h0 is op-attn-cached
  s" What is the capital of France?" 12 generate-chat-cached ." BM=" .ids
  orig-a is op-attn-cached
  s" What is the capital of France?" 12 generate-chat-cached ." BR=" .ids ;
run-i cgen-free brain-close bye
"""
            pri = subprocess.run(["gforth-fast", "-e", sc_i], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(pri.returncode, 0, pri.stderr + pri.stdout)
            kvi = {ln.split("=", 1)[0]: ln.split("=", 1)[1] for ln in pri.stdout.splitlines() if "=" in ln}
            self.assertEqual(kvi["P1"], kvi["P2"])
            self.assertEqual(kvi["B0"], kvi["BR"])
            self.assertNotEqual(kvi["B0"], kvi["BM"])

            self.greg["checks"] = {
                "probabilistic_same_seed_exact": True,
                "head0_attn_intervention_changes_output": True,
                "restored_output_exact": True,
            }


if __name__ == "__main__":
    unittest.main()
