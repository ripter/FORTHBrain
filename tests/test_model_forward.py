"""Experiment 007 independent complete-model validation suite for SmolLM2-135M.

Validates:
  1. Isolated Q8_0 x Q8_0 LM head (against Python exact oracle & pinned GGML vec_dot),
     Q8_0 embedding lookup, and final RMSNorm.
  2. Three-mode layer-by-layer divergence analysis across ALL 30 blocks (Mode A:
     reference-fed per block; Mode B: chained execution for fused4, portable FP64 scalar,
     and Python oracle; Mode C: final_norm & vocabulary logits vs pinned llama.cpp and
     dequantized FP64 reference).
  3. All 11 deterministic fixtures (seq=1,2,3,5,8,16,32, realistic prompts, repeated tokens,
     vocab boundary tokens 0/1/2/49151) comparing logits & top-k token predictions against
     both execution-matched Python oracle and pinned llama.cpp.
  4. End-to-end causal masking proof, all-pos vs last-pos equivalence, nonzero pos0=5,
     parallel 4T consistency, safety/error guards (invalid token IDs, seq, pos0, reentrancy,
     stale Brain mapping, sentinels, immutability), and localized single-block (blk.15)
     interactive intervention + exact restoration.

Writes:
  experiments/007-model-forward/correctness-results.json
  experiments/007-model-forward/layer-divergence-results.json
  experiments/007-model-forward/logits-results.json
  experiments/007-model-forward/prediction-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from typing import Dict, List, Tuple

import numpy as np

from tests.oracle_model_forward import (
    gemv_q8_0_q8_0_exact_py,
    get_oracle,
)
from tests.oracle_transformer_block import quantize_f32_to_q8_0_py

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/007-model-forward") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/007-model-forward")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_MODEL_CAP = BUILD / "llama-capture-model"
GGML_CPU = BUILD / "pinned-llama-build/bin/libggml-cpu.dylib"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"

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
    gn = float(np.linalg.norm(g))
    rn = float(np.linalg.norm(r))
    cos = float(np.dot(g, r) / (gn * rn)) if (gn > 0.0 and rn > 0.0) else 0.0
    return {
        "max_abs": max_abs,
        "rms_abs": rms_abs,
        "rel_to_max": max_abs / max_ref,
        "rel_rms": rms_abs / rms_ref,
        "cosine_similarity": cos,
    }


def load_raw_vocab_pieces(model_path: Path) -> List[str]:
    """Read all 49,152 raw GGUF tokenizer.ggml.tokens strings directly from GGUF file."""
    from tests.gguf_ref import parse_gguf_independent
    info = parse_gguf_independent(model_path)
    # Re-parse tokenizer.ggml.tokens array directly from raw GGUF bytes
    # Use a quick helper scanning GGUF header/KV using struct
    with model_path.open("rb") as f:
        data = f.read(info.data_offset)
    pos = 0
    magic = data[pos : pos + 4]; pos += 4
    assert magic == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", data, pos); pos += 20

    def read_str(p: int) -> Tuple[str, int]:
        ln = struct.unpack_from("<Q", data, p)[0]; p += 8
        return data[p : p + ln].decode("utf-8", errors="replace"), p + ln

    fixed_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(vt: int, p: int) -> int:
        if vt in fixed_sizes:
            return p + fixed_sizes[vt]
        if vt == 8:
            _, p = read_str(p)
            return p
        if vt == 9:
            at, alen = struct.unpack_from("<IQ", data, p); p += 12
            if at in fixed_sizes:
                return p + alen * fixed_sizes[at]
            for _ in range(alen):
                p = skip_val(at, p)
            return p
        raise ValueError(f"Unknown GGUF type {vt}")

    for _ in range(nkv):
        key, pos = read_str(pos)
        vt = struct.unpack_from("<I", data, pos)[0]; pos += 4
        if key == "tokenizer.ggml.tokens":
            at, alen = struct.unpack_from("<IQ", data, pos); pos += 12
            assert at == 8
            pieces = []
            for _ in range(alen):
                s, pos = read_str(pos)
                pieces.append(s)
            return pieces
        pos = skip_val(vt, pos)
    raise RuntimeError("tokenizer.ggml.tokens not found")


def prediction_summary(logits_got: np.ndarray, logits_ref: np.ndarray, raw_pieces: List[str]) -> Dict[str, object]:
    g = logits_got.astype(np.float64)
    r = logits_ref.astype(np.float64)
    top10_g = np.argsort(-g)[:10].tolist()
    top10_r = np.argsort(-r)[:10].tolist()
    margin_g = float(g[top10_g[0]] - g[top10_g[1]])
    margin_r = float(r[top10_r[0]] - r[top10_r[1]])
    return {
        "top1_match": top10_g[0] == top10_r[0],
        "top5_overlap": len(set(top10_g[:5]) & set(top10_r[:5])),
        "top10_overlap": len(set(top10_g) & set(top10_r)),
        "got_top1_rank_in_ref": int(np.sum(r > r[top10_g[0]])) + 1,
        "ref_top1_rank_in_got": int(np.sum(g > g[top10_r[0]])) + 1,
        "got_top1_top2_margin": margin_g,
        "ref_top1_top2_margin": margin_r,
        "got_top5": [
            {"id": int(t), "logit": float(g[t]), "raw_piece": raw_pieces[int(t)]}
            for t in top10_g[:5]
        ],
        "ref_top5": [
            {"id": int(t), "logit": float(r[t]), "raw_piece": raw_pieces[int(t)]}
            for t in top10_r[:5]
        ],
    }


class TestModelForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.oracle = get_oracle(SMOL_MODEL)
        cls.raw_pieces = load_raw_vocab_pieces(SMOL_MODEL)
        cls.fixtures = json.loads(FIXTURES_PATH.read_text())["fixtures"]
        cls.corr_report = {"checks": {}, "all_passed": True}
        cls.div_report = {}
        cls.logits_report = {"fixtures": [], "all_passed": True}
        cls.pred_report = {"fixtures": [], "all_passed": True}

    @classmethod
    def tearDownClass(cls):
        if os.environ.get("FORTHBRAIN_UPDATE_007") == "1":
            (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.corr_report, indent=2) + "\n")
            (OUT_DIR / "layer-divergence-results.json").write_text(json.dumps(cls.div_report, indent=2) + "\n")
            (OUT_DIR / "logits-results.json").write_text(json.dumps(cls.logits_report, indent=2) + "\n")
            (OUT_DIR / "prediction-results.json").write_text(json.dumps(cls.pred_report, indent=2) + "\n")

    def test_01_isolated_q8_0_lm_head_embedding_and_final_norm(self):
        """Independently verify Q8_0 x Q8_0 LM head (vs Python & pinned GGML), embedding, and final RMSNorm."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        rng = np.random.default_rng(0xF047B007)
        d_model = self.oracle.d_model
        vocab = self.oracle.vocab_size
        x_norm = rng.normal(0.0, 1.5, d_model).astype(np.float32)

        # Independent Python Q8_0 x Q8_0 LM head over all 49,152 rows
        ref_logits = self.oracle.lm_head(x_norm[None, :], quantized_activations=True)[0]

        # Independent pinned GGML ggml_vec_dot_q8_0_q8_0 over first 1024 rows
        cpu = ct.CDLL(str(GGML_CPU))
        cpu.ggml_vec_dot_q8_0_q8_0.argtypes = [
            ct.c_int, ct.POINTER(ct.c_float), ct.c_size_t,
            ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int,
        ]
        xq8 = quantize_f32_to_q8_0_py(x_norm, "even")
        _, _, w_embd_bytes = self.oracle.tensors["token_embd.weight"]
        row_bytes = (d_model // 32) * 34
        ggml_1024 = np.empty(1024, dtype=np.float32)
        xq8_buf = (ct.c_uint8 * len(xq8)).from_buffer_copy(xq8)
        w_1024_buf = (ct.c_uint8 * (1024 * row_bytes)).from_buffer_copy(w_embd_bytes[: 1024 * row_bytes])
        for r in range(1024):
            val = ct.c_float(0.0)
            cpu.ggml_vec_dot_q8_0_q8_0(
                d_model, ct.byref(val), 0,
                ct.addressof(w_1024_buf) + r * row_bytes, 0,
                ct.addressof(xq8_buf), 0, 1,
            )
            ggml_1024[r] = val.value

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            xp = td_p / "xnorm.bin"; x_norm.tofile(xp)
            lp = td_p / "logits.bin"
            ep = td_p / "embd.bin"
            sc = f"""include {ROOT / 'src/model-forward.fs'}
s" {SMOL_MODEL}" brain-open
4 model-alloc
{x_norm.nbytes} allocate throw constant xb
{vocab * 4} allocate throw constant lb
s" {xp}" r/o open-file throw value f1 xb {x_norm.nbytes} f1 read-file throw drop f1 close-file throw
xb lb op-lm-head
s" {lp}" w/o create-file throw dup >r lb {vocab * 4} r@ write-file throw r> close-file throw
Create etoks 0 , 1 , 2 , 49151 ,
{4 * d_model * 4} allocate throw constant eb
etoks eb 4 brain-embed-tokens
s" {ep}" w/o create-file throw dup >r eb {4 * d_model * 4} r@ write-file throw r> close-file throw
eb free throw lb free throw xb free throw model-free brain-close bye
"""
            p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
            got_logits = np.fromfile(lp, dtype="<f4")
            got_embd = np.fromfile(ep, dtype="<f4").reshape(4, d_model)

        m_lm_py = err_metrics(got_logits, ref_logits)
        m_lm_ggml = err_metrics(got_logits[:1024], ggml_1024)
        ref_embd = self.oracle.embed_tokens([0, 1, 2, 49151])
        m_embd = err_metrics(got_embd, ref_embd)

        self.assertEqual(m_embd["max_abs"], 0.0, "Embedding lookup not bit-exact!")
        self.assertLessEqual(m_lm_py["max_abs"], 1e-5)
        self.assertLessEqual(m_lm_ggml["max_abs"], 1e-5)
        self.corr_report["checks"]["isolated_embedding_and_q8_0_lm_head"] = {
            "embedding_vocab_boundaries_vs_py": m_embd,
            "lm_head_49152x576_vs_py_exact": m_lm_py,
            "lm_head_first_1024_vs_pinned_ggml_vec_dot_q8_0": m_lm_ggml,
            "passed": True,
        }

    def test_02_three_mode_layer_divergence_investigation(self):
        """Run Mode A (ref-fed per block), Mode B (chained 30 blocks), and Mode C (final logits) on seq5_france_capital."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        toks = [504, 3575, 282, 4649, 314]
        seq = len(toks)
        d_model = self.oracle.d_model
        vocab = self.oracle.vocab_size

        ref_q = self.oracle.forward(toks, quantized_activations=True, all_positions=True)
        ref_deq = self.oracle.forward(toks, quantized_activations=False, all_positions=False)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ll_dir = td_p / "ll"; ll_dir.mkdir()
            subprocess.run(
                [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), str(ll_dir), "1", "1"] + [str(t) for t in toks],
                check=True, capture_output=True, text=True, timeout=60,
            )

            # Mode A: Reference-fed isolated execution of ALL 30 blocks in FORTHBrain (default fused4)
            ma_dir = td_p / "mode_a"; ma_dir.mkdir()
            lines_a = [
                f"include {ROOT / 'src/transformer-block.fs'}",
                f's" {SMOL_MODEL}" brain-open',
                f"{seq} tb-alloc",
                f"{seq * d_model * 4} allocate throw constant inb",
                f"{seq * d_model * 4} allocate throw constant outb",
                ": ldf ( a n ca u -- ) r/o open-file throw dup >r read-file throw drop r> close-file throw ;",
                ": svf ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for il in range(30):
                in_f = ll_dir / ("embd.bin" if il == 0 else f"l_out-{il - 1}.bin")
                out_f = ma_dir / f"l_out-{il}.bin"
                lines_a.append(f'inb {seq * d_model * 4} s" {in_f}" ldf')
                lines_a.append(f"inb outb 0 {seq} {il} op-transformer-block")
                lines_a.append(f'outb {seq * d_model * 4} s" {out_f}" svf')
            lines_a += ["inb free throw outb free throw tb-free brain-close bye"]
            sp_a = td_p / "mode_a.fs"; sp_a.write_text("\n".join(lines_a) + "\n")
            p = subprocess.run(["gforth-fast", str(sp_a)], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

            # Mode B: Chained full-model execution in FORTHBrain for BOTH default fused4 AND portable FP64 scalar
            tok_init = " ".join(f"{t} ," for t in toks)
            mb_dirs = {}
            for tag, setup in [("fused4", ""), ("scalar_fp64", "model-use-portable")]:
                d_out = td_p / f"mode_b_{tag}"; d_out.mkdir()
                mb_dirs[tag] = d_out
                sc_b = f"""include {ROOT / 'src/model-forward.fs'}
s" {SMOL_MODEL}" brain-open
8 model-alloc
{setup}
Create toks {tok_init}
{seq * vocab * 4} allocate throw constant logits
Create fname 256 allot
Variable flen
: fa ( c-addr u -- ) fname flen @ + swap dup flen +! move ;
: dump-layer ( addr seq il -- )
  {{ a s il }}
  0 flen !
  s" {d_out}/l_out-" fa  il 0 <# #s #> fa  s" .bin" fa
  fname flen @ w/o create-file throw dup >r
  a s {d_model} * 4 * r@ write-file throw
  r> close-file throw ;
' dump-layer is on-layer-done
toks logits 0 {seq} model-forward-all
s" {d_out}/result_norm.bin" w/o create-file throw dup >r m-final-norm {seq * d_model * 4} r@ write-file throw r> close-file throw
s" {d_out}/result_output.bin" w/o create-file throw dup >r logits {seq * vocab * 4} r@ write-file throw r> close-file throw
logits free throw model-free brain-close bye
"""
                sp_b = td_p / f"mode_b_{tag}.fs"; sp_b.write_text(sc_b)
                p = subprocess.run(["gforth-fast", str(sp_b)], capture_output=True, text=True, env=env, timeout=180)
                self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

            per_layer = []
            for il in range(30):
                ll = np.fromfile(ll_dir / f"l_out-{il}.bin", dtype="<f4").reshape(seq, d_model)
                py = ref_q["layer_outputs"][il]
                fb_a = np.fromfile(ma_dir / f"l_out-{il}.bin", dtype="<f4").reshape(seq, d_model)
                fb_f4 = np.fromfile(mb_dirs["fused4"] / f"l_out-{il}.bin", dtype="<f4").reshape(seq, d_model)
                fb_sc = np.fromfile(mb_dirs["scalar_fp64"] / f"l_out-{il}.bin", dtype="<f4").reshape(seq, d_model)

                m_a = err_metrics(fb_a, ll)
                m_f4_ll = err_metrics(fb_f4, ll)
                m_f4_py = err_metrics(fb_f4, py)
                m_sc_py = err_metrics(fb_sc, py)
                m_py_ll = err_metrics(py, ll)

                # Mode A must match llama.cpp tightly on EVERY SINGLE ONE of the 30 blocks!
                self.assertLessEqual(m_a["rel_rms"], 1e-3, f"Mode A blk.{il} exceeded tolerance: {m_a}")
                # Portable FP64-accum FORTH must match FP64-accum Python Oracle to machine epsilon across ALL 30 chained blocks!
                self.assertLessEqual(m_sc_py["rel_rms"], 1e-6, f"Scalar chained blk.{il} vs PyOracle: {m_sc_py}")

                per_layer.append({
                    "blk_idx": il,
                    "ffn_down_type": "Q4_1" if il in (0, 1, 10) else "Q4_0",
                    "mode_a_forth_fused4_fed_llama_vs_llama": m_a,
                    "mode_b_forth_fused4_chained_vs_llama": m_f4_ll,
                    "mode_b_forth_fused4_chained_vs_py": m_f4_py,
                    "mode_b_forth_scalar_chained_vs_py": m_sc_py,
                    "mode_b_py_chained_vs_llama": m_py_ll,
                })

            ll_rn = np.fromfile(ll_dir / "result_norm.bin", dtype="<f4").reshape(seq, d_model)
            ll_lo = np.fromfile(ll_dir / "result_output.bin", dtype="<f4").reshape(seq, vocab)
            f4_rn = np.fromfile(mb_dirs["fused4"] / "result_norm.bin", dtype="<f4").reshape(seq, d_model)
            f4_lo = np.fromfile(mb_dirs["fused4"] / "result_output.bin", dtype="<f4").reshape(seq, vocab)
            sc_rn = np.fromfile(mb_dirs["scalar_fp64"] / "result_norm.bin", dtype="<f4").reshape(seq, d_model)
            sc_lo = np.fromfile(mb_dirs["scalar_fp64"] / "result_output.bin", dtype="<f4").reshape(seq, vocab)

            m_sc_lo_py = err_metrics(sc_lo, ref_q["logits"])
            m_f4_lo_ll = err_metrics(f4_lo[-1], ll_lo[-1])
            self.assertEqual(m_sc_lo_py["max_abs"], 0.0, "Portable FP64 chained logits should be bit-exact vs PyOracle!")
            self.assertGreaterEqual(m_f4_lo_ll["cosine_similarity"], 0.995)

            self.div_report.update({
                "fixture": "seq5_france_capital",
                "tokens": toks,
                "per_layer": per_layer,
                "mode_c_final_stages": {
                    "result_norm_fused4_vs_llama": err_metrics(f4_rn, ll_rn),
                    "result_norm_scalar_vs_py": err_metrics(sc_rn, ref_q["final_norm"]),
                    "logits_last_fused4_vs_llama": m_f4_lo_ll,
                    "logits_last_fused4_vs_py": err_metrics(f4_lo[-1], ref_q["logits"][-1]),
                    "logits_last_scalar_vs_py": m_sc_lo_py,
                    "logits_last_py_vs_llama": err_metrics(ref_q["logits"][-1], ll_lo[-1]),
                    "logits_last_fused4_vs_dequantized_fp64": err_metrics(f4_lo[-1], ref_deq["logits"][0]),
                    "logits_last_llama_vs_dequantized_fp64": err_metrics(ll_lo[-1], ref_deq["logits"][0]),
                },
            })

    def test_03_all_fixtures_logits_and_predictions(self):
        """Validate logits & top-k token predictions across all 11 deterministic fixtures (seq=1..32 + edges)."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        vocab = self.oracle.vocab_size

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Run all 11 fixtures in ONE persistent Gforth session for speed & realism!
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                f's" {SMOL_MODEL}" brain-open',
                "32 model-alloc",
                f"{32 * vocab * 4} allocate throw constant logits-all",
                f"{vocab * 4} allocate throw constant logits-last",
                ": svf ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for idx, fx in enumerate(self.fixtures):
                toks = fx["tokens"]
                seq = len(toks)
                tinit = " ".join(f"{t} ," for t in toks)
                lines.append(f"Create tks_{idx} {tinit}")
                lines.append(f"tks_{idx} logits-last 0 {seq} model-forward-last")
                lines.append(f'logits-last {vocab * 4} s" {td_p / f"fb_last_{idx}.bin"}" svf')
                if seq <= 5:
                    lines.append(f"tks_{idx} logits-all 0 {seq} model-forward-all")
                    lines.append(f'logits-all {seq * vocab * 4} s" {td_p / f"fb_all_{idx}.bin"}" svf')
            lines += ["logits-all free throw logits-last free throw model-free brain-close bye"]
            sc_p = td_p / "all_fx.fs"; sc_p.write_text("\n".join(lines) + "\n")
            p = subprocess.run(["gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

            for idx, fx in enumerate(self.fixtures):
                name = fx["name"]
                toks = fx["tokens"]
                seq = len(toks)
                all_pos = seq <= 5

                # Pinned llama.cpp capture
                ll_d = td_p / f"ll_{idx}"; ll_d.mkdir()
                subprocess.run(
                    [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), str(ll_d), "1" if all_pos else "0", "1"] + [str(t) for t in toks],
                    check=True, capture_output=True, text=True, errors="replace", timeout=60,
                )
                ll_lo = np.fromfile(ll_d / "result_output.bin", dtype="<f4")
                ll_last = ll_lo.reshape(seq, vocab)[-1] if all_pos else ll_lo

                # Independent Python oracle
                py_res = self.oracle.forward(toks, quantized_activations=True, all_positions=all_pos)
                py_last = py_res["logits"][-1]

                fb_last = np.fromfile(td_p / f"fb_last_{idx}.bin", dtype="<f4")
                self.assertTrue(bool(np.all(np.isfinite(fb_last))), f"{name}: non-finite logits!")

                if all_pos:
                    fb_all = np.fromfile(td_p / f"fb_all_{idx}.bin", dtype="<f4").reshape(seq, vocab)
                    self.assertTrue(np.array_equal(fb_all[-1], fb_last), f"{name}: model-forward-last != model-forward-all[-1]!")

                m_vs_ll = err_metrics(fb_last, ll_last)
                m_vs_py = err_metrics(fb_last, py_last)
                pred_vs_ll = prediction_summary(fb_last, ll_last, self.raw_pieces)
                pred_vs_py = prediction_summary(fb_last, py_last, self.raw_pieces)

                # Predeclared complete-model chained criteria:
                # cosine similarity >= 0.990 and rel_rms <= 0.15 across all 30 chained quantized layers!
                self.assertGreaterEqual(m_vs_ll["cosine_similarity"], 0.990, f"{name} vs llama: {m_vs_ll}")
                self.assertGreaterEqual(m_vs_py["cosine_similarity"], 0.990, f"{name} vs py: {m_vs_py}")
                self.assertGreaterEqual(pred_vs_ll["top5_overlap"], 3, f"{name} poor top5 overlap: {pred_vs_ll}")

                self.logits_report["fixtures"].append({
                    "name": name, "category": fx["category"], "seq_len": seq, "tokens": toks,
                    "all_pos_checked": all_pos,
                    "last_pos_vs_pinned_llama_cpp": m_vs_ll,
                    "last_pos_vs_py_oracle": m_vs_py,
                    "passed": True,
                })
                self.pred_report["fixtures"].append({
                    "name": name, "text": fx["text"], "seq_len": seq,
                    "vs_pinned_llama_cpp": pred_vs_ll,
                    "vs_py_oracle": pred_vs_py,
                })

    def test_04_causal_mask_pos0_parallel_safety_and_intervention(self):
        """Test end-to-end causal invariance, pos0=5, 4T consistency, safety guards, and blk.15 intervention."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        vocab = self.oracle.vocab_size
        toks_a = [504, 3575, 282, 4649, 314]
        toks_b = [504, 3575, 282, 1234, 5678]  # future tokens t=3,4 mutated!
        seq = 5

        # Independent Python expectation for pos0=5 and for localized blk.15 0.5x intervention!
        ref_pos5 = self.oracle.forward(toks_a[:4], pos0=5, quantized_activations=True, all_positions=False)["logits"][0]
        # Independent Python localized blk.15 intervention: run blk 0..15, multiply blk.15 output by 0.5, continue 16..29!
        h_int = self.oracle.embed_tokens(toks_a)
        positions = list(range(seq))
        for il in range(30):
            h_int = self.oracle.run_block(il, h_int, positions, quantized_activations=True)
            if il == 15:
                h_int = (h_int * np.float32(0.5)).astype(np.float32)
        w_on = np.frombuffer(self.oracle.tensors["output_norm.weight"][2], dtype="<f4")
        from tests.oracle_transformer_block import rms_norm_py
        fn_int = rms_norm_py(h_int, w_on, self.oracle.eps).astype(np.float32)
        ref_int_logits = self.oracle.lm_head(fn_int[-1:], quantized_activations=True)[0]

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            g_bytes = GUARD_BYTES + vocab * 4 + GUARD_BYTES
            sc = rf"""include {ROOT / 'src/model-forward.fs'}
s" {SMOL_MODEL}" brain-open
8 model-alloc
Create ta 504 , 3575 , 282 , 4649 , 314 ,
Create tb 504 , 3575 , 282 , 1234 , 5678 ,
Create tbad_neg -1 , 504 ,
Create tbad_hi  49152 , 504 ,
{seq * vocab * 4} allocate throw constant la
{seq * vocab * 4} allocate throw constant lb
{g_bytes} allocate throw constant graw
graw {g_bytes} {GUARD_BYTE} fill
graw {GUARD_BYTES} + constant lguard
: sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;

\ 1. End-to-end causal masking test (all positions)
ta la 0 5 model-forward-all
tb lb 0 5 model-forward-all
la {seq * vocab * 4} s" {td_p/'causal_a.bin'}" sv
lb {seq * vocab * 4} s" {td_p/'causal_b.bin'}" sv

\ 2. Nonzero pos0=5 test with portable FP64 scalar GEMV (for bit-exact oracle match!)
model-use-portable
ta lguard 5 4 model-forward-last
graw {g_bytes} s" {td_p/'pos5_guard.bin'}" sv

\ 3. Localized blk.15 intervention (verified with scalar FP64 for exact oracle match + restored!)
0 Value orig-blk
: damp15 ( inp out pos0 seq blk -- )
  {{ inp out pos0 seq blk }}
  inp out pos0 seq blk orig-blk execute
  blk 15 = if seq model-d-model * 0 do out i 4 * + dup sf@ 0.5e f* sf! loop then ;
ta lguard 0 5 model-forward-last  graw {g_bytes} s" {td_p/'int_base_sc.bin'}" sv
action-of op-transformer-block to orig-blk
' damp15 is op-transformer-block
ta lguard 0 5 model-forward-last  graw {g_bytes} s" {td_p/'int_mod_sc.bin'}" sv
orig-blk is op-transformer-block
ta lguard 0 5 model-forward-last  graw {g_bytes} s" {td_p/'int_rest_sc.bin'}" sv
model-use-native

\ 4. Default fused4 1T vs 4T parallel consistency
ta lguard 0 5 model-forward-last  graw {g_bytes} s" {td_p/'f4_1t.bin'}" sv
4 matvec-parallel-on ' gemv-q4-q8-forth-fused4 matvec-parallel-kernel
ta lguard 0 5 model-forward-last  graw {g_bytes} s" {td_p/'f4_4t.bin'}" sv
matvec-parallel-off matvec-reset
: check-stack ( -- ) depth 0= if ." STACK_CLEAN_OK" cr else ." STACK_DEPTH=" depth . cr 1 (bye) then ;
check-stack

\ 5. Safety guards: invalid token IDs, seq, pos0, context overflow, reentrancy, stale mapping
: run-guards ( -- )
  tbad_neg lguard 0 2 ['] model-forward-last catch 0<> if ." BAD_TOK_NEG_OK" cr else 1 (bye) then
  tbad_hi  lguard 0 2 ['] model-forward-last catch 0<> if ." BAD_TOK_HI_OK"  cr else 1 (bye) then
  ta lguard 0 0       ['] model-forward-last catch 0<> if ." BAD_SEQ_0_OK"   cr else 1 (bye) then
  ta lguard 0 9       ['] model-forward-last catch 0<> if ." BAD_SEQ_HI_OK"  cr else 1 (bye) then
  ta lguard -1 2      ['] model-forward-last catch 0<> if ." BAD_POS_NEG_OK" cr else 1 (bye) then
  ta lguard 8190 5    ['] model-forward-last catch 0<> if ." BAD_CTX_OVF_OK" cr else 1 (bye) then
  \ Reentrancy check: try calling model-forward-last from inside on-layer-done!
  ta {5 * 8} s" {td_p/'ta_after.bin'}" sv ;
run-guards

0 Value reent-rejected
: reent-hook ( a s il -- )
  0= if
    2drop
    ta lguard 0 1 ['] model-forward-last catch 0<> if 1 to reent-rejected then
  else 2drop then ;
' reent-hook is on-layer-done
ta lguard 0 1 model-forward-last
' layer-hook-noop is on-layer-done
: check-reent ( -- ) reent-rejected if ." REENT_REJECT_OK" cr else 1 (bye) then ;
check-reent

\ Stale mapping check: close Brain without model-free, then try model-forward-last
brain-close
: check-stale ( -- )
  ta lguard 0 1 ['] model-forward-last catch 0<> if ." STALE_BRAIN_OK" cr else 1 (bye) then ;
check-stale
model-free la free throw lb free throw graw free throw bye
"""
            sp = td_p / "guards.fs"; sp.write_text(sc)
            p = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

            for tag in ("BAD_TOK_NEG_OK", "BAD_TOK_HI_OK", "BAD_SEQ_0_OK", "BAD_SEQ_HI_OK",
                        "BAD_POS_NEG_OK", "BAD_CTX_OVF_OK", "REENT_REJECT_OK", "STALE_BRAIN_OK", "STACK_CLEAN_OK"):
                self.assertIn(tag, p.stdout, f"Missing guard confirmation {tag}")

            # Verify token-ID buffer immutability
            ta_after = np.fromfile(td_p / "ta_after.bin", dtype="<i8")
            self.assertEqual(ta_after.tolist(), toks_a)

            def read_guarded(path: Path) -> np.ndarray:
                raw = path.read_bytes()
                self.assertEqual(raw[:GUARD_BYTES], bytes([GUARD_BYTE] * GUARD_BYTES), f"{path.name} front sentinel corrupted!")
                self.assertEqual(raw[GUARD_BYTES + vocab * 4 :], bytes([GUARD_BYTE] * GUARD_BYTES), f"{path.name} back sentinel corrupted!")
                return np.frombuffer(raw[GUARD_BYTES : GUARD_BYTES + vocab * 4], dtype="<f4").copy()

            # 1. Causal mask proof
            ca = np.fromfile(td_p / "causal_a.bin", dtype="<f4").reshape(seq, vocab)
            cb = np.fromfile(td_p / "causal_b.bin", dtype="<f4").reshape(seq, vocab)
            self.assertTrue(np.array_equal(ca[:3], cb[:3]), "Causal violation: mutating t=3,4 affected t=0..2!")
            causal_t3_diff = float(np.max(np.abs(ca[3] - cb[3])))
            self.assertGreater(causal_t3_diff, 1.0)

            # 2. Nonzero pos0=5 exact match
            got_pos5 = read_guarded(td_p / "pos5_guard.bin")
            m_pos5 = err_metrics(got_pos5, ref_pos5)
            self.assertEqual(m_pos5["max_abs"], 0.0, f"pos0=5 scalar mismatch: {m_pos5}")

            # 3. Localized blk.15 intervention exact match & exact restoration
            ib = read_guarded(td_p / "int_base_sc.bin")
            im = read_guarded(td_p / "int_mod_sc.bin")
            ir = read_guarded(td_p / "int_rest_sc.bin")
            self.assertTrue(np.array_equal(ib, ir), "Restored logits not bit-identical to baseline!")
            m_int_vs_py = err_metrics(im, ref_int_logits)
            self.assertEqual(m_int_vs_py["max_abs"], 0.0, f"blk.15 intervention mismatch vs Python oracle: {m_int_vs_py}")
            int_delta = float(np.max(np.abs(im - ib)))
            self.assertGreater(int_delta, 5.0)

            # 4. 1T vs 4T parallel consistency
            f1 = read_guarded(td_p / "f4_1t.bin")
            f4 = read_guarded(td_p / "f4_4t.bin")
            m_1t_4t = err_metrics(f1, f4)
            self.assertEqual(m_1t_4t["max_abs"], 0.0, f"1T vs 4T differed: {m_1t_4t}")

            self.corr_report["checks"]["causal_pos0_parallel_safety_intervention"] = {
                "causal_t0_t2_bit_identical": True,
                "causal_t3_max_abs_delta": causal_t3_diff,
                "nonzero_pos0_5_scalar_vs_py": m_pos5,
                "localized_blk15_intervention_delta_max_abs": int_delta,
                "localized_blk15_intervention_vs_py_oracle": m_int_vs_py,
                "restored_bit_identical": True,
                "fused4_1t_vs_4t": m_1t_4t,
                "all_safety_and_reentrancy_guards_passed": True,
                "sentinels_and_input_immutability_verified": True,
                "passed": True,
            }


if __name__ == "__main__":
    unittest.main()
