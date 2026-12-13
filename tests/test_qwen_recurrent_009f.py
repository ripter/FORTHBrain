"""Experiment 009F acceptance tests — qwen35 Gated DeltaNet recurrent blocks.

References:
  * pinned llama.cpp fe14cad5 per-token `cb_eval` capture (batch and step modes)
  * independent Python implementation (tests/qwen35_recurrent_ref.py)
  * pure-Python GGUF inspection

Tolerances were fixed before evaluation:

  * block output:        max |diff| <= 2e-3 absolute, <= 1e-3 of reference max
  * recurrent state:     max |diff| <= 5e-3 absolute, <= 1e-3 of reference max
  * conv history:        max |diff| <= 1e-3 absolute, <= 1e-3 of reference max
  * intermediate (Q8_0): max |diff| <= 1e-2 absolute, <= 5e-3 of reference max
  * intermediate (F32 elementwise: RMSNorm, beta, alpha, gate):
                         max |diff| <= 1e-4 absolute, <= 1e-5 of reference max

The bounded Q8_0 bounds reflect 8-bit activation quantization: a ~1e-7 upstream
difference can flip one quantum, and the recurrent state accumulates such flips.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import numpy as np

from tests.gguf_ref import parse_gguf_independent
from tests.qwen35_recurrent_ref import (Qwen35Weights, RecurrentLayer,
                                        dims_from_gguf)

ROOT = Path(__file__).resolve().parents[1]
SMALL = fb_config.qwen08b_model()
SMALL_SHA256 = "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"
TARGET = fb_config.qwen27b_model()
TARGET_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
BUILD = ROOT / "build"
CAPTURE = BUILD / "llama-capture-qwen35"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")

BLOCK_ABS_TOL = 2e-3
BLOCK_REL_TOL = 1e-3
STATE_ABS_TOL = 5e-3
STATE_REL_TOL = 1e-3
CONV_ABS_TOL = 1e-3
CONV_REL_TOL = 1e-3
INTER_ABS_TOL = 1e-2
INTER_REL_TOL = 5e-3
ELEMENTWISE_ABS_TOL = 1e-4
ELEMENTWISE_REL_TOL = 1e-5
PY_EMU_ABS_TOL = 2e-3

TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 21251, 1814,
          11, 411, 369, 264, 1228, 314, 279, 1167, 16451, 1558, 13]
LAYERS = [0, 1, 2, 4, 17, 22]
EXTRA_TOKEN = 13  # captured only to expose the final committed convolution history


def have_reference() -> bool:
    return SMALL.exists() and CAPTURE.exists()


def gforth_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES"}}
    env["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    return env


def run_forth(script: Path, **extra: str) -> str:
    env = gforth_env()
    env.update(extra)
    proc = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{script.name} failed:\n{out[-3000:]}")
    return out


def run_block(layer: int, inp: Path, out: Path, dump: Path | None = None,
              pos0: int = 0, profile: bool = False) -> dict:
    if pos0:
        inp_data = np.fromfile(inp, dtype="<f4").reshape(-1, 1024)
        shifted = inp.parent / f"shifted_{layer}.f32"
        inp_data.tofile(shifted)
        inp = shifted
    extra = {"FB_QWEN_MODEL": str(SMALL), "FB_LAYER": str(layer),
             "FB_INP": str(inp), "FB_OUT": str(out), "FB_POS0": str(pos0)}
    if dump is not None:
        extra["FB_DUMPDIR"] = str(dump)
    if profile:
        extra["FB_PROFILE"] = "1"
    text = run_forth(ROOT / "tests/qwen35-recurrent-009f.fs", **extra)
    info = {}
    for line in text.splitlines():
        if "=" in line and line.split("=")[0].isupper():
            k, v = line.split("=", 1)
            info[k] = v.strip()
    return info


@unittest.skipUnless(have_reference(), "reference Brain or pinned capture tool missing")
class TestQwenRecurrent009F(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen35-009f-"))
        cls.info = parse_gguf_independent(SMALL)
        cls.kv = {k: v[1] for k, v in cls.info.kv.items()}
        cls.caps = {}
        for layer in LAYERS:
            d = cls.tmp / f"cap{layer}"
            d.mkdir()
            env = dict(os.environ)
            env["LLAMA_CAP_STEP"] = "1"
            subprocess.run([str(CAPTURE), str(SMALL), str(d), "0", str(layer),
                            *[str(t) for t in TOKENS + [EXTRA_TOKEN]]], check=True,
                           capture_output=True, env=env)
            cls.caps[layer] = d
        # Batch-mode reference for layer 0 (llama.cpp batch and step paths).
        cls.batch = cls.tmp / "batch0"
        cls.batch.mkdir()
        subprocess.run([str(CAPTURE), str(SMALL), str(cls.batch), "0", "0",
                        *[str(t) for t in TOKENS]], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cap(self, layer, t, stem):
        """Load an exact capture file stem (for example ``l_out-3`` or ``gate-0``)."""
        return np.fromfile(self.caps[layer] / f"t{t}" / f"{stem}.bin",
                           dtype="<f4").astype(np.float64)

    # -- 1. model and tensor contract -----------------------------------
    def test_01_reference_model_and_recurrent_tensor_contract(self):
        digest = hashlib.sha256()
        with open(SMALL, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), SMALL_SHA256)
        d_model = self.kv["qwen35.embedding_length"]
        s_k = self.kv["qwen35.ssm.state_size"]
        n_k = self.kv["qwen35.ssm.group_count"]
        n_v = self.kv["qwen35.ssm.time_step_rank"]
        key = s_k * n_k
        value = s_k * n_v
        conv_dim = 2 * key + value
        by_name = {t.name: t for t in self.info.tensors}
        expect = {
            "attn_norm.weight": ("f32", [d_model]),
            "attn_qkv.weight": (None, [d_model, conv_dim]),
            "attn_gate.weight": (None, [d_model, value]),
            "ssm_beta.weight": (None, [d_model, n_v]),
            "ssm_alpha.weight": (None, [d_model, n_v]),
            "ssm_out.weight": (None, [value, d_model]),
            "ssm_conv1d.weight": ("f32", [4, conv_dim]),
            "ssm_dt.bias": ("f32", [n_v]),
            "ssm_a": ("f32", [n_v]),
            "ssm_norm.weight": ("f32", [s_k]),
            "post_attention_norm.weight": ("f32", [d_model]),
        }
        for layer in (0, 1, 4, 22):
            for suffix, (dtype, dims) in expect.items():
                t = by_name[f"blk.{layer}.{suffix}"]
                self.assertEqual(t.dims, dims, f"blk.{layer}.{suffix}")
                if dtype:
                    self.assertEqual(t.type_name, dtype)
                else:
                    self.assertIn(t.type_name, {"f16", "q8_0", "bf16", "f32"})
        # The zero-state conv projection must be Q8_0 and the gate F16 in this Brain,
        # so both weight paths are exercised by the same block.
        self.assertEqual(by_name["blk.0.attn_qkv.weight"].type_name, "q8_0")
        self.assertEqual(by_name["blk.0.attn_gate.weight"].type_name, "f16")

    # -- 2. block outputs across layers ---------------------------------
    def test_02_block_outputs_match_pinned_llama(self):
        for layer in LAYERS:
            name = "model.input_embed" if layer == 0 else f"l_out-{layer - 1}"
            inp = np.stack([self.cap(layer, t, name) for t in range(23)]).astype("<f4")
            inp_path = self.tmp / f"in{layer}.f32"
            inp.tofile(inp_path)
            out_path = self.tmp / f"out{layer}.bin"
            info = run_block(layer, inp_path, out_path)
            self.assertEqual(info["VALID"], "1")
            self.assertEqual(info["FINAL_DEPTH"], "0")
            got = np.fromfile(out_path, dtype="<f4").reshape(23, 1024).astype(np.float64)
            ref = np.stack([self.cap(layer, t, f"l_out-{layer}") for t in range(23)])
            diff = np.abs(got - ref)
            self.assertLessEqual(diff.max(), BLOCK_ABS_TOL, f"layer {layer}")
            self.assertLessEqual(diff.max() / np.abs(ref).max(), BLOCK_REL_TOL, f"layer {layer}")

    # -- 3. intermediates (layer 0) -------------------------------------
    def test_03_intermediates_match_pinned_llama(self):
        layer = 0
        inp = np.stack([self.cap(layer, t, "model.input_embed") for t in range(23)]).astype("<f4")
        inp_path = self.tmp / "in0.f32"
        inp.tofile(inp_path)
        dump = self.tmp / "dump0"
        dump.mkdir()
        run_block(layer, inp_path, self.tmp / "out0.bin", dump=dump)
        stages = [
            ("attn_norm", 1024, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("linear_attn_qkv_mixed", 6144, INTER_ABS_TOL, INTER_REL_TOL),
            ("z", 2048, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("beta_sigmoid", 16, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("alpha", 16, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("gate", 16, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("conv_output_silu", 6144, INTER_ABS_TOL, INTER_REL_TOL),
            ("q_conv_predelta", 2048, INTER_ABS_TOL, INTER_REL_TOL),
            ("k_conv_predelta", 2048, INTER_ABS_TOL, INTER_REL_TOL),
            ("v_conv_predelta", 2048, INTER_ABS_TOL, INTER_REL_TOL),
            ("attn_output", 2048, INTER_ABS_TOL, INTER_REL_TOL),
            ("final_output", 2048, INTER_ABS_TOL, INTER_REL_TOL),
            ("linear_attn_out", 1024, INTER_ABS_TOL, INTER_REL_TOL),
            ("attn_residual", 1024, INTER_ABS_TOL, INTER_REL_TOL),
            ("attn_post_norm", 1024, ELEMENTWISE_ABS_TOL, ELEMENTWISE_REL_TOL),
            ("ffn_up", 3584, INTER_ABS_TOL, INTER_REL_TOL),
            ("ffn_gate", 3584, INTER_ABS_TOL, INTER_REL_TOL),
            ("ffn_swiglu", 3584, INTER_ABS_TOL, INTER_REL_TOL),
        ]
        site = {
            "attn_norm": "attn_norm", "linear_attn_qkv_mixed": "qkv", "z": "z",
            "beta_sigmoid": "beta", "alpha": "alpha", "gate": "gate",
            "conv_output_silu": "conv_silu", "q_conv_predelta": "q",
            "k_conv_predelta": "k", "v_conv_predelta": "v", "attn_output": "attn",
            "final_output": "gated", "linear_attn_out": "out",
            "attn_residual": "res", "attn_post_norm": "post", "ffn_up": "up",
            "ffn_gate": "ffngate", "ffn_swiglu": "swiglu",
        }
        for ref_name, width, abs_tol, rel_tol in stages:
            ref = np.stack([self.cap(0, t, f"{ref_name}-0") for t in range(23)]).reshape(23, width)
            got = np.stack([np.fromfile(dump / f"{site[ref_name]}-{t}.bin", dtype="<f4")
                            for t in range(23)]).astype(np.float64)
            diff = np.abs(got - ref)
            self.assertLessEqual(diff.max(), abs_tol, ref_name)
            self.assertLessEqual(diff.max() / np.abs(ref).max(), rel_tol, ref_name)

    # -- 4. persistent state and convolution history --------------------
    def test_04_recurrent_state_and_conv_history(self):
        per_layer = (self.kv["qwen35.ssm.state_size"] ** 2
                     * self.kv["qwen35.ssm.time_step_rank"])
        # Actual convolution dimension and layout: [conv_dim, kernel-1], where
        # conv_dim = 2 * key_dim + value_dim.  Do not derive this stride from
        # ssm.inner_size (which happens to equal value_dim for qwen35).
        state_size = self.kv["qwen35.ssm.state_size"]
        conv_dim = (2 * self.kv["qwen35.ssm.group_count"] * state_size
                    + self.kv["qwen35.ssm.time_step_rank"] * state_size)
        conv_layer = (self.kv["qwen35.ssm.conv_kernel"] - 1) * conv_dim
        for layer in (0, 4, 17, 22):
            name = "model.input_embed" if layer == 0 else f"l_out-{layer - 1}"
            inp = np.stack([self.cap(layer, t, name) for t in range(23)]).astype("<f4")
            inp_path = self.tmp / f"sin{layer}.f32"
            inp.tofile(inp_path)
            dump = self.tmp / f"sdump{layer}"
            dump.mkdir()
            run_block(layer, inp_path, self.tmp / f"sout{layer}.bin", dump=dump)
            slot = layer - (layer + 1) // 4
            st_err = 0.0
            st_scale = 0.0
            conv_err = 0.0
            conv_scale = 0.0
            for t in range(23):
                ref = self.cap(layer, t, f"new_state-{layer}")
                got = np.fromfile(dump / f"state-{t}.bin", dtype="<f4").astype(np.float64)
                got = got[slot * per_layer:(slot + 1) * per_layer]
                st_err = max(st_err, np.max(np.abs(ref - got)))
                st_scale = max(st_scale, np.max(np.abs(ref)))
                if t > 0:
                    rc = self.cap(layer, t, f"conv_states-{layer}")
                    gc = np.fromfile(dump / f"conv_state-{t - 1}.bin", dtype="<f4").astype(np.float64)
                    gc = gc[slot * conv_layer:(slot + 1) * conv_layer]
                    conv_err = max(conv_err, np.max(np.abs(rc - gc)))
                    conv_scale = max(conv_scale, np.max(np.abs(rc)))
            # The final committed history after the last token is not visible in
            # the t=1..22 pre-step captures.  t=23 (an extra reference token)
            # carries the state after token 22.
            rc_final = self.cap(layer, len(TOKENS), f"conv_states-{layer}")
            gc_final = np.fromfile(dump / f"conv_state-{len(TOKENS) - 1}.bin",
                                   dtype="<f4").astype(np.float64)
            gc_final = gc_final[slot * conv_layer:(slot + 1) * conv_layer]
            conv_err = max(conv_err, np.max(np.abs(rc_final - gc_final)))
            conv_scale = max(conv_scale, np.max(np.abs(rc_final)))
            self.assertLessEqual(st_err, STATE_ABS_TOL, f"state layer {layer}")
            self.assertLessEqual(st_err / st_scale, STATE_REL_TOL, f"state layer {layer}")
            self.assertLessEqual(conv_err, CONV_ABS_TOL, f"conv layer {layer}")
            self.assertLessEqual(conv_err / conv_scale, CONV_REL_TOL, f"conv layer {layer}")

    # -- 5. batch vs sequential -----------------------------------------
    def test_05_batch_and_sequential_agree(self):
        # Separate numerical equality from byte equality.  The archived claim was
        # "bit-identical", so compare the actual byte representations too.
        batch = np.fromfile(self.batch / "l_out-0.bin", dtype="<f4").reshape(23, 1024)
        step = np.stack([self.cap(0, t, "l_out-0") for t in range(23)]).astype("<f4")
        self.assertEqual(float(np.max(np.abs(batch.astype(np.float64)
                                             - step.astype(np.float64)))), 0.0)
        self.assertEqual(batch.tobytes(), step.tobytes())
        bstate = np.fromfile(self.batch / "new_state-0.bin", dtype="<f4")
        sstate = self.cap(0, 22, "new_state-0").astype("<f4")
        self.assertEqual(float(np.max(np.abs(bstate.astype(np.float64)
                                             - sstate.astype(np.float64)))), 0.0)
        self.assertEqual(bstate.tobytes(), sstate.tobytes())
        # FORTHBrain's sequential run matches the batch reference.
        inp = np.stack([self.cap(0, t, "model.input_embed") for t in range(23)]).astype("<f4")
        inp_path = self.tmp / "bin0.f32"
        inp.tofile(inp_path)
        out_path = self.tmp / "bout0.bin"
        run_block(0, inp_path, out_path)
        got = np.fromfile(out_path, dtype="<f4").reshape(23, 1024).astype(np.float64)
        diff = np.abs(got - batch.astype(np.float64))
        self.assertLessEqual(diff.max(), BLOCK_ABS_TOL)
        self.assertLessEqual(diff.max() / np.abs(batch).max(), BLOCK_REL_TOL)

    # -- 6. independent Python references -------------------------------
    def test_06_independent_python_reference(self):
        w = Qwen35Weights(SMALL)
        dims = dims_from_gguf(w.info)
        layer = RecurrentLayer(w, 0, dims, execution_matched_q8=True)
        hist, state = layer.zero_state()
        em_err = 0.0
        em_scale = 0.0
        for t in range(23):
            x = self.cap(0, t, "model.input_embed")
            y, hist, state = layer.step(x, hist, state)
            ref = self.cap(0, t, "l_out-0")
            em_err = max(em_err, np.max(np.abs(y - ref)))
            em_scale = max(em_scale, np.max(np.abs(ref)))
        self.assertLessEqual(em_err, PY_EMU_ABS_TOL)
        self.assertLessEqual(em_err / em_scale, 5e-3)
        # The mathematical (dequantized-weight, no activation quantization) reference
        # must remain a distinct, higher-precision reference; it is expected to differ
        # at the quantization-noise level, not to match the execution bit-for-bit.
        math_layer = RecurrentLayer(w, 0, dims, execution_matched_q8=False)
        hist, state = math_layer.zero_state()
        math_err = 0.0
        for t in range(23):
            y, hist, state = math_layer.step(self.cap(0, t, "model.input_embed"), hist, state)
            math_err = max(math_err, np.max(np.abs(y - self.cap(0, t, "l_out-0"))))
        self.assertGreater(math_err, em_err / 4)   # not the same execution
        self.assertLess(math_err, 5e-2)            # still a meaningful reference

    # -- 7. state lifecycle ---------------------------------------------
    def test_07_state_lifecycle(self):
        inp = np.stack([self.cap(0, t, "model.input_embed") for t in range(23)]).astype("<f4")
        inp_path = self.tmp / "lin0.f32"
        inp.tofile(inp_path)
        out = run_forth(ROOT / "tests/qwen35-recurrent-state-009f.fs",
                        FB_QWEN_MODEL=str(SMALL), FB_LAYER="0", FB_INP=str(inp_path))
        self.assertIn("Q35R_STATE_DONE", out)
        self.assertIn("RS_FAILS=0", out)
        self.assertIn("FINAL_DEPTH=0", out)
        self.assertNotIn("FAIL ", out)
        for name in ("alloc_starts_empty", "initial_conv_history_zero",
                     "initial_recurrent_state_zero", "prefill_committed_all_tokens",
                     "step_replay_bit_identical", "second_replay_bit_identical",
                     "capacity_5_accepts_5", "capacity_5_rejects_6",
                     "capacity_precondition_keeps_state_valid",
                     "inner_failure_rolls_back_length", "inner_failure_invalidates_state",
                     "duplicate_position_rejected", "gapped_position_accepted",
                     "operation_change_invalidates", "hook_change_invalidates",
                     "reset_after_hook_restores_valid",
                     "direct_state_modification_keeps_valid",
                     "direct_state_modification_changes_output"):
            self.assertIn(f"PASS {name}", out)

    # -- 8. intervention -------------------------------------------------
    def test_08_intervention(self):
        inp = np.stack([self.cap(0, t, "model.input_embed") for t in range(23)]).astype("<f4")
        inp_path = self.tmp / "iin0.f32"
        inp.tofile(inp_path)
        out = run_forth(ROOT / "tests/qwen35-recurrent-intervention-009f.fs",
                        FB_QWEN_MODEL=str(SMALL), FB_LAYER="0", FB_INP=str(inp_path))
        self.assertIn("Q35R_INTERVENTION_DONE", out)
        self.assertIn("IV_FAILS=0", out)
        self.assertIn("FINAL_DEPTH=0", out)
        self.assertNotIn("FAIL ", out)
        for name in ("hook_install_invalidates_state", "observation_preserves_output",
                     "observation_preserves_state", "identity_intervention_preserves_output",
                     "identity_intervention_preserves_state",
                     "localized_intervention_changes_output",
                     "localized_intervention_changes_state", "restoration_reproduces_output",
                     "restoration_reproduces_state"):
            self.assertIn(f"PASS {name}", out)

    # -- 9. modular loading ---------------------------------------------
    def test_09_modular_loading(self):
        script = self.tmp / "loading.fs"
        script.write_text(
            'require ' + str(ROOT / "src/architectures.fs") + '\n'
            f's" {SMALL}" brain-open\n'
            ': flag ( f -- ) if 1 else 0 then . cr ;\n'
            ': check-before ( -- )\n'
            '  ." RECURRENT_BEFORE=" s" q35r-init" find-name 0<> 0= flag\n'
            '  ." SMOL_BEFORE=" s" model-alloc" find-name 0<> 0= flag ;\n'
            'check-before\n'
            's" ' + str(ROOT / "src/qwen35-recurrent.fs") + '" included\n'
            ': check-after ( -- )\n'
            '  ." RECURRENT_AFTER=" s" q35r-init" find-name 0<> flag\n'
            '  ." QWEN35_ARCH_SELECTED=" arch-selected? flag\n'
            '  ." PREFILL_STILL_REJECTED=" 0 0 0 ' + "[']" + ' arch-prefill catch 0<> flag\n'
            '  brain-close ." LOAD_OK" cr ;\n'
            'check-after\nbye\n')
        out = run_forth(script)
        self.assertIn("RECURRENT_BEFORE=1", out)
        self.assertIn("SMOL_BEFORE=1", out)
        self.assertIn("RECURRENT_AFTER=1", out)
        self.assertIn("QWEN35_ARCH_SELECTED=0", out)
        self.assertIn("PREFILL_STILL_REJECTED=1", out)
        self.assertIn("LOAD_OK", out)

    # -- 10. archives ----------------------------------------------------
    def test_10_previous_experiments_present(self):
        for name in ("009c-model-architectures", "009d-qwen-foundations",
                     "009e-qwen-full-attention"):
            self.assertTrue(list((ROOT / "experiments").glob(name)))

    # -- 11. performance record -----------------------------------------
    def test_11_performance_recorded(self):
        inp = np.stack([self.cap(0, t, "model.input_embed") for t in range(23)]).astype("<f4")
        inp_path = self.tmp / "perf0.f32"
        inp.tofile(inp_path)
        info = run_block(0, inp_path, self.tmp / "perf0.bin", profile=True)
        self.assertEqual(info["SEQ"], "23")
        for key in ("PROF_NORM_US", "PROF_PROJ_US", "PROF_CONV_US", "PROF_DELTA_US",
                    "PROF_OUTPROJ_US", "PROF_FFN_US"):
            self.assertIn(key, info)
            self.assertGreater(int(info[key]), 0, key)


if __name__ == "__main__":
    unittest.main()
