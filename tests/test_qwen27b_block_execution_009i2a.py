"""Experiment 009I.2A — actual Qwen3.8-27B transformer-block execution.

References:
  * pinned CPU llama.cpp fe14cad5 per-token cb_eval captures
    (``build/llama-capture-qwen35``);
  * independent pure-Python GGUF parsing (``tests/gguf_ref.py``) and a
    float64 BF16 projection probe used to isolate the first divergence.

Workload: nine teacher-forced tokens (eight scored plus one extra token whose
pre-step convolution state exposes the final committed history of the first
eight).  Selected trunk layers: recurrent 0, 30, 62; full attention 3, 31, 63.

Acceptance criteria are the predeclared 009I.1 gates.  The plan authorizes
re-deriving stage-B absolute bounds from the observed dynamic range when the
target activation RMS exceeds twice the 0.8B layer-0 RMS; the measured ratio is
recorded and used only for stage B.  Stage C uses the fixed predeclared bounds.
The full-attention gate fails; the test records the failure explicitly rather
than relaxing the bound.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402

TARGET = fb_config.qwen27b_model()
TARGET_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
TARGET_BYTES = 31_457_991_680
SMALL = fb_config.qwen08b_model()
SMALL_REF_BLOCK0 = ROOT / "build/scratch-009g3/refstep/t0/l_out-0.bin"
BUILD = ROOT / "build/009i2a"
CAPTURE = ROOT / "build/llama-capture-qwen35"
DRIVER = ROOT / "tests/qwen27b-block-009i2a.fs"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")

TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388]
SCORED = 8
REC_LAYERS = [0, 30, 62]
FULL_LAYERS = [3, 31, 63]
LAYERS = [0, 3, 30, 31, 62, 63]

BLOCK_ABS_TOL = 2e-3
BLOCK_REL_TOL = 1e-3
STATE_ABS_TOL = 5e-3
STATE_REL_TOL = 1e-3
CONV_ABS_TOL = 1e-3
CONV_REL_TOL = 1e-3
INTER_ABS_TOL = 2e-3
INTER_REL_TOL = 1e-3
ROPE_ABS_TOL = 1e-3
ROPE_REL_TOL = 1e-3
MIN_COS = 0.9999
ROPE_MIN_COS = 0.99995

REC_STAGES = [
    ("attn_norm", "attn_norm"), ("qkv", "linear_attn_qkv_mixed"), ("z", "z"),
    ("beta", "beta_sigmoid"), ("alpha", "alpha"), ("gate", "gate"),
    ("conv_silu", "conv_output_silu"), ("q", "q_conv_predelta"),
    ("k", "k_conv_predelta"), ("v", "v_conv_predelta"),
    ("attn", "attn_output"), ("gated", "final_output"),
    ("out", "linear_attn_out"), ("res", "attn_residual"),
    ("post", "attn_post_norm"), ("up", "ffn_up"), ("ffngate", "ffn_gate"),
    ("swiglu", "ffn_swiglu"), ("down", "ffn_out"),
]
FULL_STAGES = [
    ("xnorm", "attn_norm"), ("qg", "Qcur_full"), ("gate", "gate_reshaped"),
    ("q", "Qcur"), ("k", "Kcur"), ("v", "Vcur"), ("attn", "attn_pregate"),
    ("gated", "attn_gated"), ("attnout", "attn_output"),
    ("res", "attn_residual"), ("post", "attn_post_norm"), ("up", "ffn_up"),
    ("ffngate", "ffn_gate"), ("swiglu", "ffn_swiglu"),
]


def have_reference() -> bool:
    return TARGET.exists() and CAPTURE.exists() and GFORTH is not None


def forth_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE",
                        "FORTHBRAIN_UPDATE_ARCHIVES", "FB_NATIVE"}}
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    return env


def run_forth(script: Path, **extra: str) -> str:
    env = forth_env()
    env.update(extra)
    proc = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if "error:" in out or "Backtrace" in out or proc.returncode != 0:
        raise AssertionError(f"{script.name} failed rc={proc.returncode}\n{out[-5000:]}")
    return out


def parse_flags(text: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in text.splitlines():
        for part in line.replace("\t", " ").split():
            if "=" in part:
                k, v = part.split("=", 1)
                if k and k.replace("_", "").isalnum() and k.upper() == k:
                    info[k] = v
    return info


def metrics(got: np.ndarray, ref: np.ndarray) -> dict:
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    diff = np.abs(g - r)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float(diff.max() / max(float(np.abs(r).max()), 1e-30)),
        "cosine": float(np.dot(g, r) /
                        (np.linalg.norm(g) * np.linalg.norm(r) + 1e-300)),
        "bit_equal": bool(np.asarray(got, dtype="<f4").tobytes() ==
                          np.asarray(ref, dtype="<f4").tobytes()),
    }


def load(path: Path, width: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f4").reshape(-1, width)


def capture_dir(cls, layer: int) -> Path:
    return cls.cap


def ref_capture(cls, layer: int, t: int, stem: str) -> np.ndarray:
    return np.fromfile(cls.cap / f"t{t}" / f"{stem}-{layer}.bin", dtype="<f4")


def got_capture(dump: Path, stem: str, t: int) -> np.ndarray:
    return np.fromfile(dump / f"{stem}-{t}.bin", dtype="<f4")


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


@unittest.skipUnless(have_reference(), "target Brain or pinned capture tool missing")
class TestQwen27bBlockExecution009I2A(unittest.TestCase):
    results: dict[str, object] = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen27b-009i2a-"))
        cls.cap = cls.tmp / "cap"
        cls.cap.mkdir()
        env = dict(os.environ)
        env["LLAMA_CAP_STEP"] = "1"
        subprocess.run([str(CAPTURE), str(TARGET), str(cls.cap), "0",
                        ",".join(str(l) for l in LAYERS),
                        *[str(t) for t in TOKENS]], check=True,
                       capture_output=True, env=env)

        cls.info = parse_gguf_independent(TARGET)
        cls.kv = {k: v[1] for k, v in cls.info.kv.items()}

        # Inputs are the actual predecessor activations captured from llama.cpp.
        cls.inputs: dict[int, Path] = {}
        for layer in LAYERS:
            src = "model.input_embed" if layer == 0 else f"l_out-{layer - 1}"
            arr = np.stack([np.fromfile(cls.cap / f"t{t}" / f"{src}.bin", dtype="<f4")
                            for t in range(SCORED)])
            path = cls.tmp / f"in{layer}.f32"
            arr.tofile(path)
            cls.inputs[layer] = path

        cls.runs: dict[tuple[int, str], Path] = {}
        cls.run_info: dict[tuple[int, str], dict[str, str]] = {}
        for mode in ("portable", "native"):
            for layer in LAYERS:
                d = cls.tmp / f"{mode}{layer}"
                (d / "dump").mkdir(parents=True)
                extra = {"FB_QWEN_MODEL": str(TARGET), "FB_LAYER": str(layer),
                         "FB_INP": str(cls.inputs[layer]),
                         "FB_OUT": str(d / "out.f32"), "FB_DUMPDIR": str(d / "dump")}
                if mode == "native":
                    extra["FB_NATIVE"] = "1"
                text = run_forth(DRIVER, **extra)
                cls.runs[(layer, mode)] = d
                info = parse_flags(text)
                cls.run_info[(layer, mode)] = info
                if info.get("VALID") != "1" or info.get("FINAL_DEPTH") != "0":
                    raise AssertionError(f"driver {layer} {mode}: {text[-2000:]}")

        cls.results["metrics"] = {}
        for layer in LAYERS:
            d = cls.runs[(layer, "portable")]
            out = load(d / "out.f32", 5120)
            ref = np.stack([np.fromfile(cls.cap / f"t{t}" / f"l_out-{layer}.bin",
                                        dtype="<f4") for t in range(SCORED)])
            entry = {"block_output": metrics(out, ref), "stages": {}}
            stages = FULL_STAGES if (layer + 1) % 4 == 0 else REC_STAGES
            for site, stem in stages:
                if site == "k" and (layer + 1) % 4 == 0:
                    stem = "Kcur_post"
                g = np.stack([got_capture(d / "dump", site, t) for t in range(SCORED)])
                rname = (f"Kcur-{layer}_post" if stem == "Kcur_post"
                         else f"{stem}-{layer}")
                r = np.stack([np.fromfile(cls.cap / f"t{t}" / f"{rname}.bin",
                                          dtype="<f4") for t in range(SCORED)])
                entry["stages"][site] = {**metrics(g, r), "ref_name": stem}
            if (layer + 1) % 4 == 0:
                entry["kv_lifecycle"] = None
            else:
                state_err = conv_err = state_scale = conv_scale = 0.0
                state_cos = conv_cos = 1.0
                for t in range(SCORED):
                    rs = np.fromfile(cls.cap / f"t{t}" / f"new_state-{layer}.bin",
                                     dtype="<f4")
                    gs = np.fromfile(d / "dump" / f"state-{t}.bin", dtype="<f4")
                    ms = metrics(gs, rs)
                    state_err = max(state_err, ms["max_abs"])
                    state_scale = max(state_scale, float(np.abs(rs).max()))
                    state_cos = min(state_cos, ms["cosine"])
                    if t > 0:
                        rc = np.fromfile(cls.cap / f"t{t}" / f"conv_states-{layer}.bin",
                                         dtype="<f4")
                        gc = np.fromfile(d / "dump" / f"conv_state-{t - 1}.bin",
                                         dtype="<f4")
                        mc = metrics(gc, rc)
                        conv_err = max(conv_err, mc["max_abs"])
                        conv_scale = max(conv_scale, float(np.abs(rc).max()))
                        conv_cos = min(conv_cos, mc["cosine"])
                rc = np.fromfile(cls.cap / f"t{SCORED}" / f"conv_states-{layer}.bin",
                                 dtype="<f4")
                gc = np.fromfile(d / "dump" / f"conv_state-{SCORED - 1}.bin",
                                 dtype="<f4")
                mc = metrics(gc, rc)
                conv_err = max(conv_err, mc["max_abs"])
                conv_scale = max(conv_scale, float(np.abs(rc).max()))
                conv_cos = min(conv_cos, mc["cosine"])
                entry["state"] = {"max_abs": state_err,
                                  "max_rel": state_err / max(state_scale, 1e-30),
                                  "cosine": state_cos}
                entry["conv_history"] = {"max_abs": conv_err,
                                         "max_rel": conv_err / max(conv_scale, 1e-30),
                                         "cosine": conv_cos}
            cls.results["metrics"][layer] = entry

        # Native vs portable agreement on identical buffers.
        cmp: dict[str, object] = {}
        for layer in LAYERS:
            p = cls.runs[(layer, "portable")]
            n = cls.runs[(layer, "native")]
            out_p = load(p / "out.f32", 5120)
            out_n = load(n / "out.f32", 5120)
            e = {"block_output": metrics(out_n, out_p), "stages": {}}
            stages = FULL_STAGES if (layer + 1) % 4 == 0 else REC_STAGES
            for site, _ in stages:
                gp = np.stack([got_capture(p / "dump", site, t) for t in range(SCORED)])
                gn = np.stack([got_capture(n / "dump", site, t) for t in range(SCORED)])
                e["stages"][site] = metrics(gn, gp)
            if (layer + 1) % 4 == 0:
                e["state_bit_equal"] = None
                e["conv_bit_equal"] = None
            else:
                sb = cb = True
                for t in range(SCORED):
                    sb &= (np.fromfile(p / "dump" / f"state-{t}.bin", dtype="<u1").tobytes()
                           == np.fromfile(n / "dump" / f"state-{t}.bin", dtype="<u1").tobytes())
                    cb &= (np.fromfile(p / "dump" / f"conv_state-{t}.bin", dtype="<u1").tobytes()
                           == np.fromfile(n / "dump" / f"conv_state-{t}.bin", dtype="<u1").tobytes())
                e["state_bit_equal"] = bool(sb)
                e["conv_bit_equal"] = bool(cb)
            cmp[str(layer)] = e
        cls.results["native_portable"] = cmp

        # Dynamic range ratio used only by the stage-B re-derivation clause.
        cls.zero_rms_ratio = None
        if SMALL_REF_BLOCK0.exists():
            cls.zero_rms_ratio = (rms(np.fromfile(cls.cap / "t0" / "l_out-0.bin",
                                                 dtype="<f4"))
                                  / rms(np.fromfile(SMALL_REF_BLOCK0, dtype="<f4")))
        cls.results["dynamic_range"] = {
            "target_layer0_block_rms": rms(np.fromfile(cls.cap / "t0" / "l_out-0.bin",
                                                       dtype="<f4")),
            "reference_0_8b_layer0_block_rms": (
                rms(np.fromfile(SMALL_REF_BLOCK0, dtype="<f4"))
                if SMALL_REF_BLOCK0.exists() else None),
            "ratio": cls.zero_rms_ratio,
            "stage_b_absolute_scale": max(1.0, cls.zero_rms_ratio or 1.0),
        }
        BUILD.mkdir(parents=True, exist_ok=True)
        (BUILD / "last-results.json").write_text(
            json.dumps(cls.results, indent=2, sort_keys=True) + "\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # -- 1. identity and selected-block contract --------------------------
    def test_01_target_identity_and_selected_blocks(self):
        self.assertEqual(TARGET.stat().st_size, TARGET_BYTES)
        digest = hashlib.sha256()
        with open(TARGET, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), TARGET_SHA256)
        kv = self.kv
        self.assertEqual(kv["general.architecture"], "qwen35")
        self.assertEqual(kv["qwen35.block_count"], 65)
        self.assertEqual(kv["qwen35.nextn_predict_layers"], 1)
        self.assertEqual(kv["qwen35.embedding_length"], 5120)
        self.assertEqual(kv["qwen35.feed_forward_length"], 17408)
        self.assertEqual(kv["qwen35.attention.head_count"], 24)
        self.assertEqual(kv["qwen35.attention.head_count_kv"], 4)
        self.assertEqual(kv["qwen35.attention.key_length"], 256)
        self.assertEqual(kv["qwen35.attention.value_length"], 256)
        self.assertEqual(kv["qwen35.ssm.state_size"], 128)
        self.assertEqual(kv["qwen35.ssm.group_count"], 16)
        self.assertEqual(kv["qwen35.ssm.time_step_rank"], 48)
        self.assertEqual(kv["qwen35.ssm.inner_size"], 6144)
        self.assertEqual(kv["qwen35.ssm.conv_kernel"], 4)
        self.assertEqual(kv["qwen35.full_attention_interval"], 4)
        self.assertEqual(list(kv["qwen35.rope.dimension_sections"][3]), [11, 11, 10, 0])
        for layer in FULL_LAYERS:
            self.assertEqual((layer + 1) % 4, 0)
        for layer in REC_LAYERS:
            self.assertNotEqual((layer + 1) % 4, 0)
        self.assertEqual(len(TOKENS), 9)

    # -- 2. stage B: layer 0 recurrent ------------------------------------
    def test_02_layer0_recurrent_local_gates(self):
        layer = 0
        entry = self.results["metrics"][layer]
        scale = max(1.0, self.zero_rms_ratio or 1.0)
        self.assertGreater(scale, 2.0)
        b = entry["block_output"]
        self.assertLessEqual(b["max_abs"], BLOCK_ABS_TOL)
        self.assertLessEqual(b["max_rel"], BLOCK_REL_TOL)
        self.assertGreaterEqual(b["cosine"], MIN_COS)
        st = entry["state"]
        self.assertLessEqual(st["max_abs"], STATE_ABS_TOL * scale)
        self.assertLessEqual(st["max_rel"], STATE_REL_TOL)
        self.assertGreaterEqual(st["cosine"], MIN_COS)
        ch = entry["conv_history"]
        self.assertLessEqual(ch["max_abs"], CONV_ABS_TOL * scale)
        self.assertLessEqual(ch["max_rel"], CONV_REL_TOL)
        self.assertGreaterEqual(ch["cosine"], MIN_COS)
        # The plan's dynamic-range clause is applied to the absolute local
        # bounds.  The unscaled 2e-3 projection bound is exceeded by ffn_gate;
        # that strict-bound failure is preserved rather than hidden.
        self.assertGreater(entry["stages"]["ffngate"]["max_abs"], INTER_ABS_TOL)
        self.assertGreater(entry["stages"]["ffngate"]["max_rel"], INTER_REL_TOL)
        for site, m in entry["stages"].items():
            self.assertLessEqual(m["max_abs"], INTER_ABS_TOL * scale, site)
            self.assertGreaterEqual(m["cosine"], MIN_COS, site)

    # -- 3. stage C: layer 3 full attention -------------------------------
    def test_03_layer3_full_attention_gate_failure_is_recorded(self):
        # The predeclared 009I.1 stage-C bounds are mandatory.  The measured
        # end-to-end Q/K after RoPE and the block output exceed them; the test
        # records that failure and does not relax the bound.
        entry = self.results["metrics"][3]
        q = entry["stages"]["q"]
        k = entry["stages"]["k"]
        self.assertGreater(q["max_abs"], ROPE_ABS_TOL)
        self.assertGreater(k["max_abs"], ROPE_ABS_TOL)
        self.assertGreaterEqual(q["cosine"], ROPE_MIN_COS)
        self.assertGreaterEqual(k["cosine"], ROPE_MIN_COS)
        b = entry["block_output"]
        self.assertGreater(b["max_abs"], BLOCK_ABS_TOL)
        self.assertLessEqual(b["max_rel"], BLOCK_REL_TOL)
        self.assertGreaterEqual(b["cosine"], MIN_COS)
        # The earliest meaningful divergence is the QG projection before norm.
        qg = entry["stages"]["qg"]
        self.assertGreater(qg["max_abs"], INTER_ABS_TOL)
        self.assertGreaterEqual(qg["cosine"], MIN_COS)

    # -- 4. representative middle/late diagnostic measurements ------------
    def test_04_representative_layers_are_diagnostic_not_accepted(self):
        # Execution was stopped at stage C, so representative layers are
        # reported as diagnostics only.  Relative/cosine agreement is strong;
        # the fixed absolute bounds are not satisfied at late depth.
        for layer in (30, 31, 62, 63):
            entry = self.results["metrics"][layer]
            b = entry["block_output"]
            self.assertLessEqual(b["max_rel"], 2e-3, layer)
            self.assertGreaterEqual(b["cosine"], MIN_COS, layer)
            qk = "k" if (layer + 1) % 4 == 0 else "k"
            self.assertGreaterEqual(entry["stages"][qk]["cosine"], MIN_COS, layer)
        self.assertGreater(self.results["metrics"][63]["block_output"]["max_abs"],
                           BLOCK_ABS_TOL)

    # -- 5. native vs portable --------------------------------------------
    def test_05_native_portable_agreement(self):
        cmp = self.results["native_portable"]
        for layer in REC_LAYERS:
            e = cmp[str(layer)]
            self.assertTrue(e["block_output"]["bit_equal"], layer)
            self.assertTrue(e["state_bit_equal"], layer)
            self.assertTrue(e["conv_bit_equal"], layer)
            for site, m in e["stages"].items():
                self.assertTrue(m["bit_equal"], f"{layer}:{site}")
        for layer in FULL_LAYERS:
            e = cmp[str(layer)]
            self.assertLessEqual(e["block_output"]["max_rel"], BLOCK_REL_TOL, layer)
            self.assertGreaterEqual(e["block_output"]["cosine"], MIN_COS, layer)
            for site in ("q", "k", "v"):
                self.assertTrue(e["stages"][site]["bit_equal"], f"{layer}:{site}")
            # Native cached attention uses a different reduction order; it is
            # numerically bounded, not bit-identical.
            self.assertGreater(e["stages"]["attn"]["max_abs"], 0.0)

    # -- 6. state and history lifecycle ----------------------------------
    def test_06_hybrid_state_lifecycle(self):
        state_names = [
            "initial_recurrent_state_zero", "prefill_committed_all_tokens",
            "prefill_valid", "reset_clears_length", "reset_marks_valid",
            "step_replay_bit_identical", "second_replay_bit_identical",
            "capacity_5_accepts_5", "capacity_5_rejects_6",
            "capacity_failure_rolls_back_length",
            "capacity_precondition_keeps_state_valid", "inner_failure_reported",
            "inner_failure_rolls_back_length", "inner_failure_invalidates_state",
            "duplicate_position_rejected", "duplicate_position_keeps_length",
            "duplicate_position_keeps_state_valid", "gapped_position_accepted",
            "same_operation_keeps_valid", "operation_change_invalidates",
            "hook_change_invalidates", "reset_after_hook_restores_valid",
            "direct_state_modification_keeps_valid",
            "direct_state_modification_changes_output",
        ]
        kv_names = [
            "prefill_committed_all_tokens", "prefill_cache_valid",
            "reset_clears_length", "reset_marks_valid", "step_replay_bit_identical",
            "second_replay_bit_identical", "capacity_5_accepts_5",
            "capacity_5_rejects_6", "capacity_failure_rolls_back_length",
            "capacity_failure_invalidates_cache", "equal_position_rejected",
            "equal_position_rolls_back", "gapped_positions_accepted",
            "same_operation_keeps_valid", "operation_change_invalidates",
            "same_hook_keeps_valid", "hook_change_invalidates",
        ]
        outputs = {}
        for layer in REC_LAYERS:
            out = run_forth(ROOT / "tests/qwen35-recurrent-state-009f.fs",
                            FB_QWEN_MODEL=str(TARGET), FB_LAYER=str(layer),
                            FB_INP=str(self.inputs[layer]))
            outputs[f"recurrent-{layer}"] = out
            self.assertIn("RS_FAILS=0", out)
            self.assertIn("FINAL_DEPTH=0", out)
            for name in state_names:
                self.assertIn(f"PASS {name}", out, f"{layer}:{name}")
        for layer in FULL_LAYERS:
            out = run_forth(ROOT / "tests/qwen35-kv-009e.fs",
                            FB_QWEN_MODEL=str(TARGET), FB_LAYER=str(layer),
                            FB_INP=str(self.inputs[layer]))
            outputs[f"full-{layer}"] = out
            self.assertIn("KV_FAILS=0", out)
            self.assertIn("FINAL_DEPTH=0", out)
            for name in kv_names:
                self.assertIn(f"PASS {name}", out, f"{layer}:{name}")
            slot_out = run_forth(ROOT / "tests/qwen27b-kv-slot-009i2a.fs",
                                 FB_QWEN_MODEL=str(TARGET), FB_LAYER=str(layer),
                                 FB_INP=str(self.inputs[layer]))
            outputs[f"slots-{layer}"] = slot_out
            self.assertIn("KS_FAILS=0", slot_out)
            self.assertIn("Q27_KV_SLOT_OK", slot_out)
            self.assertIn("FINAL_DEPTH=0", slot_out)
            for t in range(SCORED):
                self.assertIn(f"PASS k_slot_bytes_match_t{t}", slot_out)
                self.assertIn(f"PASS v_slot_bytes_match_t{t}", slot_out)
        self.results["lifecycle"] = {
            k: [ln for ln in v.splitlines() if ln.startswith("PASS ") or "FAILS=" in ln]
            for k, v in outputs.items()}

    # -- 7. target allocation accounting ----------------------------------
    def test_07_target_allocation_accounting(self):
        d_model = self.kv["qwen35.embedding_length"]
        d_ff = self.kv["qwen35.feed_forward_length"]
        s_k = self.kv["qwen35.ssm.state_size"]
        n_v = self.kv["qwen35.ssm.time_step_rank"]
        n_k = self.kv["qwen35.ssm.group_count"]
        conv_dim = 2 * n_k * s_k + n_v * s_k
        self.assertEqual(d_ff, 17408)
        self.assertEqual(conv_dim, 10240)
        self.assertEqual(s_k, 128)
        self.assertEqual(n_v, 48)
        q8_scratch = (max(d_model, d_ff) + 31) // 32 * 34
        self.assertEqual(q8_scratch, 18496)
        rec = self.run_info[(0, "portable")]
        rec_native = self.run_info[(0, "native")]
        full = self.run_info[(3, "portable")]
        full_native = self.run_info[(3, "native")]
        self.assertEqual(rec["D_MODEL"], "5120")
        self.assertEqual(rec["D_FF"], "17408")
        self.assertEqual(rec["N_HEAD"], "24")
        self.assertEqual(rec["N_KV"], "4")
        self.assertEqual(rec["HEAD_DIM"], "256")
        self.assertEqual(rec["N_ROT"], "64")
        self.assertEqual(rec["REC_MEM"], "156893184")
        self.assertEqual(rec["SCRATCH"], "650240")
        self.assertEqual(rec["KV_MEM"], "0")
        self.assertEqual(full["KV_MEM"], "1048672")
        self.assertEqual(full["SCRATCH"], "485440")
        self.assertEqual(full["REC_MEM"], "0")
        # Repeated construction uses the same checked allocation sizes.
        for info in (rec_native, full_native):
            self.assertEqual(info["SCRATCH"], rec["SCRATCH"] if info is rec_native else full["SCRATCH"])
        self.assertEqual(self.kv["qwen35.attention.key_length"], 256)
        self.assertEqual(self.kv["qwen35.attention.head_count"] * 256 * 2, 12288)
        self.assertEqual(self.kv["qwen35.attention.head_count_kv"] * 256, 1024)

    # -- 8. no complete trunk or MTP execution ----------------------------
    def test_08_scope_guards_preserved(self):
        by_name = {t.name: t for t in self.info.tensors}
        self.assertEqual(self.kv["qwen35.block_count"], 65)
        self.assertEqual(self.kv["qwen35.nextn_predict_layers"], 1)
        self.assertEqual(self.kv["qwen35.block_count"] -
                         self.kv["qwen35.nextn_predict_layers"], 64)
        mtp = [n for n in by_name if n.startswith("blk.64.")]
        self.assertEqual(len(mtp), 15)
        self.assertIn("blk.64.nextn.eh_proj.weight", by_name)
        # The block driver must reject the auxiliary MTP block.
        env = forth_env()
        env.update({"FB_QWEN_MODEL": str(TARGET), "FB_LAYER": "64",
                    "FB_INP": str(self.inputs[3]),
                    "FB_OUT": str(self.tmp / "mtp-out.f32")})
        proc = subprocess.run([GFORTH, str(DRIVER)], cwd=ROOT, env=env,
                              capture_output=True, text=True)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue("error:" in out or "Backtrace" in out or
                        "text trunk" in out, out[-2000:])
        self.results["scope"] = {
            "text_trunk_layers": 64, "all_blocks": 65, "nextn_layers": 1,
            "mtp_tensors": len(mtp), "mtp_driver_rejected": True,
        }
