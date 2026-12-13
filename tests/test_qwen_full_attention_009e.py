"""Experiment 009E acceptance tests — qwen35 conventional full-attention blocks.

Independent references:
  * pinned llama.cpp fe14cad5 intermediate capture (`build/llama-capture-qwen35`)
  * pinned GGML CPU Q8_0 x F32 execution-matched GEMV (`build/libggml_q8_gemv_driver.dylib`)
  * pure-Python inspection of the GGUF (tests/gguf_ref.py)

The reference Brain is the explicitly authorized
`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`; tests skip when it or the pinned reference tools are
absent. Tolerances below were fixed before evaluating the Forth implementation:

  * block output:      max |diff| <= 2e-3 absolute AND <= 1e-3 of reference max
  * intermediate:      max |diff| <= 1e-2 absolute AND <= 5e-3 of reference max
  * rope q/k:          max |diff| <= 1e-2 absolute AND <= 1e-4 of reference max

The absolute bounds accommodate Q8_0 activation-quantization boundary sensitivity
(a ~1e-6 difference in an upstream RMSNorm can flip one `round(x/d)`); the relative
bounds prevent that from hiding a real error. Tolerances are not relaxed per test.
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

ROOT = Path(__file__).resolve().parents[1]
SMALL = fb_config.qwen08b_model()
TARGET = fb_config.qwen27b_model()
SMALL_SHA256 = "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"
SMALL_BYTES = 1186443520
TARGET_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
BUILD = ROOT / "build"
CAPTURE = BUILD / "llama-capture-qwen35"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")

BLOCK_ABS_TOL = 2e-3
BLOCK_REL_TOL = 1e-3
INTER_ABS_TOL = 1e-2
INTER_REL_TOL = 5e-3
ROPE_ABS_TOL = 1e-2
ROPE_REL_TOL = 1e-4

FULL_LAYERS = [3, 7, 11, 15, 19, 23]
# Token IDs produced by the Experiment 009D qwen35 tokenizer for
#   "The quick brown fox jumps over the lazy dog. Hello world, this is a test of
#    the Qwen model."
TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 21251, 1814,
          11, 411, 369, 264, 1228, 314, 279, 1167, 16451, 1558, 13]


def have_reference() -> bool:
    return SMALL.exists() and CAPTURE.exists()


def gforth_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in {"FORTHBRAIN_LIBDIR",
                                                            "FORTHBRAIN_UPDATE_ARCHIVES"}}
    env["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    return env


def run_forth(script: Path, **env_extra: str) -> str:
    env = gforth_env()
    for k, v in env_extra.items():
        env[k] = v
    proc = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{script.name} failed:\n{out[-3000:]}")
    return out


def run_block(layer: int, inp: Path, out: Path, pos0: int = 0,
              dump: Path | None = None, positions: list[int] | None = None) -> dict:
    extra = {"FB_QWEN_MODEL": str(SMALL), "FB_LAYER": str(layer),
             "FB_INP": str(inp), "FB_OUT": str(out), "FB_POS0": str(pos0)}
    if dump is not None:
        extra["FB_DUMPDIR"] = str(dump)
    if positions is not None:
        extra["FB_POSITIONS"] = ",".join(str(p) for p in positions)
    out_text = run_forth(ROOT / "tests/qwen35-block-009e.fs", **extra)
    info = {}
    for line in out_text.splitlines():
        if "=" in line and line.split("=")[0].isupper():
            k, v = line.split("=", 1)
            info[k] = v.strip()
    return info


def load_capture(dir_path: Path, name: str, suffix: str = "") -> np.ndarray:
    data = np.fromfile(dir_path / f"{name}{suffix}.bin", dtype="<f4")
    return data.astype(np.float64)


@unittest.skipUnless(have_reference(), "reference Brain or pinned capture tool missing")
class TestQwenFullAttention009E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen35-009e-"))
        cls.info = parse_gguf_independent(SMALL)
        cls.captures = {}
        for layer in (3, 7, 23):
            d = cls.tmp / f"cap{layer}"
            d.mkdir()
            subprocess.run([str(CAPTURE), str(SMALL), str(d), "0", str(layer),
                            *[str(t) for t in TOKENS]], check=True,
                           capture_output=True)
            cls.captures[layer] = d

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # -- 1. model identity and inventory ---------------------------------
    def test_01_reference_model_identity_and_inventory(self):
        self.assertEqual(SMALL.stat().st_size, SMALL_BYTES)
        digest = hashlib.sha256()
        with open(SMALL, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), SMALL_SHA256)
        kv = {k: v[1] for k, v in self.info.kv.items()}
        self.assertEqual(kv["general.architecture"], "qwen35")
        self.assertEqual(kv["general.license"], "apache-2.0")
        self.assertEqual(kv["qwen35.block_count"], 24)
        self.assertEqual(kv["qwen35.embedding_length"], 1024)
        self.assertEqual(kv["qwen35.feed_forward_length"], 3584)
        self.assertEqual(kv["qwen35.attention.head_count"], 8)
        self.assertEqual(kv["qwen35.attention.head_count_kv"], 2)
        self.assertEqual(kv["qwen35.attention.key_length"], 256)
        self.assertEqual(kv["qwen35.rope.dimension_count"], 64)
        self.assertEqual(kv["qwen35.rope.freq_base"], 10_000_000.0)
        self.assertEqual(kv["qwen35.full_attention_interval"], 4)
        sections = kv["qwen35.rope.dimension_sections"]
        self.assertEqual(list(sections[3]), [11, 11, 10, 0])
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen35")

    # -- 2. tensor contract ---------------------------------------------
    def test_02_full_attention_tensor_contract(self):
        by_name = {t.name: t for t in self.info.tensors}
        expect = {
            "attn_norm.weight": ("f32", [1024]),
            "post_attention_norm.weight": ("f32", [1024]),
            "attn_q.weight": (None, [1024, 4096]),
            "attn_k.weight": (None, [1024, 512]),
            "attn_v.weight": (None, [1024, 512]),
            "attn_output.weight": ("q8_0", [2048, 1024]),
            "attn_q_norm.weight": ("f32", [256]),
            "attn_k_norm.weight": ("f32", [256]),
            "ffn_gate.weight": (None, [1024, 3584]),
            "ffn_up.weight": (None, [1024, 3584]),
            "ffn_down.weight": (None, [3584, 1024]),
        }
        for layer in FULL_LAYERS:
            for suffix, (dtype, dims) in expect.items():
                t = by_name[f"blk.{layer}.{suffix}"]
                self.assertEqual(t.dims, dims)
                if dtype is not None:
                    self.assertEqual(t.type_name, dtype)
                else:
                    self.assertIn(t.type_name, {"f16", "q8_0", "bf16", "f32"})
        # The 0.8B Brain mixes F16 and Q8_0 weight tensors; both must be exercised.
        types = {by_name[f"blk.{l}.attn_q.weight"].type_name for l in FULL_LAYERS}
        self.assertEqual(types, {"f16", "q8_0"})
        ff = {by_name[f"blk.{l}.ffn_gate.weight"].type_name for l in FULL_LAYERS}
        self.assertEqual(ff, {"f16", "q8_0"})

    # -- 3. schedule ------------------------------------------------------
    def test_03_layer_schedule_is_interval_based(self):
        inp = self.captures[3] / "l_out-2.bin"
        out = self.tmp / "sched.bin"
        info = run_block(3, inp, out)
        self.assertEqual(info["N_FULL"], "6")
        self.assertEqual(info["N_KV"], "2")
        self.assertEqual(info["HEAD_DIM"], "256")
        self.assertEqual(info["N_ROT"], "64")
        self.assertEqual(info["KV_LEN"], "23")

    # -- 4. block output vs pinned llama.cpp -----------------------------
    def test_04_block_output_matches_pinned_llama(self):
        for layer in (3, 7, 23):
            inp = self.captures[layer] / f"l_out-{layer - 1}.bin"
            out = self.tmp / f"out{layer}.bin"
            info = run_block(layer, inp, out)
            self.assertEqual(info["KV_VALID"], "1")
            self.assertEqual(info["FINAL_DEPTH"], "0")
            got = np.fromfile(out, dtype="<f4").reshape(23, 1024).astype(np.float64)
            ref = load_capture(self.captures[layer], f"l_out-{layer}").reshape(23, 1024)
            diff = np.abs(got - ref)
            self.assertLessEqual(diff.max(), BLOCK_ABS_TOL, f"layer {layer}")
            self.assertLessEqual(diff.max() / np.abs(ref).max(), BLOCK_REL_TOL,
                                 f"layer {layer}")

    # -- 5. sequence lengths ---------------------------------------------
    def test_05_single_and_short_sequences(self):
        ref = load_capture(self.captures[3], "l_out-3").reshape(23, 1024)
        for n in (1, 5):
            inp = self.tmp / f"in{n}.f32"
            np.fromfile(self.captures[3] / "l_out-2.bin", dtype="<f4").reshape(23, 1024)[:n] \
                .tofile(inp)
            out = self.tmp / f"out{n}.bin"
            run_block(3, inp, out)
            got = np.fromfile(out, dtype="<f4").reshape(n, 1024).astype(np.float64)
            diff = np.abs(got - ref[:n])
            self.assertLessEqual(diff.max(), BLOCK_ABS_TOL, f"seq {n}")
            self.assertLessEqual(diff.max() / np.abs(ref[:n]).max(), BLOCK_REL_TOL,
                                 f"seq {n}")

    # -- 6. absolute and gapped positions --------------------------------
    def test_06_absolute_and_gapped_positions(self):
        # Uniform offset: inputs of the first recurrent layers are position-free, so
        # the block output is invariant, but Q/K RoPE must still be shifted.
        pos0 = 100
        cap100 = self.tmp / "cap100"
        cap100.mkdir()
        subprocess.run([str(CAPTURE), str(SMALL), str(cap100), str(pos0), "3",
                        *[str(t) for t in TOKENS]], check=True, capture_output=True)
        out = self.tmp / "out100.bin"
        run_block(3, cap100 / "l_out-2.bin", out, pos0=pos0)
        got = np.fromfile(out, dtype="<f4").reshape(23, 1024).astype(np.float64)
        ref = load_capture(cap100, "l_out-3").reshape(23, 1024)
        diff = np.abs(got - ref)
        self.assertLessEqual(diff.max(), BLOCK_ABS_TOL)
        self.assertLessEqual(diff.max() / np.abs(ref).max(), BLOCK_REL_TOL)

        # Gapped absolute positions exercise per-token RoPE frequencies directly.
        positions = [0, 1, 2, 5, 9, 20, 21, 40, 100, 101, 102, 103, 104, 105, 106,
                     107, 108, 109, 110, 111, 112, 113, 114]
        capgap = self.tmp / "capgap"
        capgap.mkdir()
        env = dict(os.environ)
        env["LLAMA_CAP_POSITIONS"] = ",".join(str(p) for p in positions)
        subprocess.run([str(CAPTURE), str(SMALL), str(capgap), "0", "3",
                        *[str(t) for t in TOKENS]], check=True, capture_output=True,
                       env=env)
        outg = self.tmp / "outgap.bin"
        run_block(3, capgap / "l_out-2.bin", outg, positions=positions)
        gotg = np.fromfile(outg, dtype="<f4").reshape(23, 1024).astype(np.float64)
        refg = load_capture(capgap, "l_out-3").reshape(23, 1024)
        diffg = np.abs(gotg - refg)
        self.assertLessEqual(diffg.max(), BLOCK_ABS_TOL)
        self.assertLessEqual(diffg.max() / np.abs(refg).max(), BLOCK_REL_TOL)

    # -- 7. intermediates -------------------------------------------------
    def test_07_intermediate_tensor_agreement(self):
        dump = self.tmp / "dump3"
        dump.mkdir()
        run_block(3, self.captures[3] / "l_out-2.bin", self.tmp / "dumpout.bin",
                  dump=dump)
        stages = [
            ("xnorm", "attn_norm-3", 1024, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("qg", "Qcur_full-3", 4096, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("gate", "gate_reshaped-3", 2048, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("q", "Qcur-3", 2048, "", ROPE_ABS_TOL, ROPE_REL_TOL),
            ("k", "Kcur-3", 512, "_post", ROPE_ABS_TOL, ROPE_REL_TOL),
            ("v", "Vcur-3", 512, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("attn", "attn_pregate-3", 2048, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("gated", "attn_gated-3", 2048, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("attnout", "attn_output-3", 1024, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("res", "attn_residual-3", 1024, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("post", "attn_post_norm-3", 1024, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("up", "ffn_up-3", 3584, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("ffngate", "ffn_gate-3", 3584, "", INTER_ABS_TOL, INTER_REL_TOL),
            ("swiglu", "ffn_swiglu-3", 3584, "", INTER_ABS_TOL, INTER_REL_TOL),
        ]
        for site, name, width, suffix, abs_tol, rel_tol in stages:
            ref = load_capture(self.captures[3], name, suffix).reshape(23, width)
            got = np.stack([
                np.fromfile(dump / f"{site}-{t}.bin", dtype="<f4")
                for t in range(23)
            ]).reshape(23, width).astype(np.float64)
            diff = np.abs(got - ref)
            self.assertLessEqual(diff.max(), abs_tol, name)
            self.assertLessEqual(diff.max() / np.abs(ref).max(), rel_tol, name)

    # -- 8. KV lifecycle --------------------------------------------------
    def test_08_persistent_kv_lifecycle(self):
        out = run_forth(ROOT / "tests/qwen35-kv-009e.fs",
                        FB_QWEN_MODEL=str(SMALL), FB_LAYER="3",
                        FB_INP=str(self.captures[3] / "l_out-2.bin"))
        self.assertIn("Q35_KV_DONE", out)
        self.assertIn("KV_FAILS=0", out)
        self.assertIn("FINAL_DEPTH=0", out)
        self.assertNotIn("FAIL ", out)
        for name in ("prefill_committed_all_tokens", "step_replay_bit_identical",
                     "second_replay_bit_identical", "capacity_5_accepts_5",
                     "capacity_5_rejects_6", "capacity_failure_rolls_back_length",
                     "capacity_failure_invalidates_cache", "equal_position_rejected",
                     "gapped_positions_accepted", "operation_change_invalidates",
                     "hook_change_invalidates"):
            self.assertIn(f"PASS {name}", out)

    # -- 9. intervention --------------------------------------------------
    def test_09_activation_intervention(self):
        out = run_forth(ROOT / "tests/qwen35-intervention-009e.fs",
                        FB_QWEN_MODEL=str(SMALL), FB_LAYER="3",
                        FB_INP=str(self.captures[3] / "l_out-2.bin"))
        self.assertIn("Q35_INTERVENTION_DONE", out)
        self.assertIn("IV_FAILS=0", out)
        self.assertIn("FINAL_DEPTH=0", out)
        self.assertNotIn("FAIL ", out)
        for name in ("observation_preserves_output", "identity_intervention_preserves_output",
                     "localized_intervention_changes_output",
                     "restoration_reproduces_output", "hook_install_invalidates_cache"):
            self.assertIn(f"PASS {name}", out)

    # -- 10. modular loading / no false capability -----------------------
    def test_10_modular_loading_and_no_full_generation(self):
        script = self.tmp / "loading.fs"
        script.write_text(
            'require ' + str(ROOT / "src/architectures.fs") + '\n'
            f's" {SMALL}" brain-open\n'
            ': flag ( f -- ) if 1 else 0 then . cr ;\n'
            ': check-before ( -- )\n'
            '  ." MODEL_ALLOC_BEFORE=" s" model-alloc" find-name 0<> 0= flag\n'
            '  ." Q35_BEFORE=" s" q35-init" find-name 0<> 0= flag ;\n'
            'check-before\n'
            's" ' + str(ROOT / "architectures/qwen35/arch.fs") + '" included\n'
            ': check-after ( -- )\n'
            '  ." Q35_AFTER=" s" q35-init" find-name 0<> flag\n'
            '  arch-validate\n'
            '  ." FULL_LAYERS=" q35-n-full @ . cr\n'
            '  23 arch-alloc\n'
            '  ." CAP=" arch-context-capacity . cr\n'
            '  ." PREFILL_REJECTED=" 0 0 0 ' + "[']" + ' arch-prefill catch 0<> flag\n'
            '  arch-free brain-close\n ." ARCH_OK" cr ;\n'
            'check-after\nbye\n')
        out = run_forth(script)
        self.assertIn("MODEL_ALLOC_BEFORE=1", out)   # SmolLM2 code not loaded
        self.assertIn("Q35_BEFORE=1", out)           # qwen execution not loaded
        self.assertIn("Q35_AFTER=1", out)
        self.assertIn("FULL_LAYERS=6", out)
        self.assertIn("PREFILL_REJECTED=1", out)
        self.assertIn("ARCH_OK", out)

    # -- 11. Q8_0 execution-matched GEMV reference ----------------------
    def test_11_q8_gemv_matches_pinned_ggml(self):
        lib = BUILD / "libggml_q8_gemv_driver.dylib"
        if not lib.exists():
            self.skipTest("q8 gemv reference driver not built")
        import ctypes as ct
        by_name = {t.name: t for t in self.info.tensors}
        t = by_name["blk.3.attn_v.weight"]
        with open(SMALL, "rb") as f:
            f.seek(t.file_offset)
            weight = f.read(t.nbytes)
        x = load_capture(self.captures[3], "attn_norm-3").reshape(23, 1024)[0].astype("<f4")
        drv = ct.CDLL(str(lib))
        drv.q8_gemv_plan_create.argtypes = [ct.c_size_t, ct.c_size_t]
        drv.q8_gemv_plan_create.restype = ct.c_void_p
        drv.q8_gemv_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                         ct.POINTER(ct.c_float)]
        plan = drv.q8_gemv_plan_create(512, 1024)
        y = (ct.c_float * 512)()
        drv.q8_gemv_plan_run(plan, weight, x.ctypes.data_as(ct.c_void_p), y)
        ref = np.frombuffer(y, dtype=np.float32).astype(np.float64)
        captured = load_capture(self.captures[3], "Vcur-3").reshape(23, 512)[0]
        self.assertLessEqual(np.max(np.abs(ref - captured)), 1e-5)

    # -- 12. archives -----------------------------------------------------
    def test_12_previous_experiments_present(self):
        for name in ("006-transformer-block", "007a", "007c", "007d",
                     "009c-model-architectures", "009d-qwen-foundations"):
            matches = list((ROOT / "experiments").glob(name + "*"))
            self.assertTrue(matches, name)


if __name__ == "__main__":
    unittest.main()
