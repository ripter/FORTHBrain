"""Experiment 009H.1 — Native Gated DeltaNet and causal-convolution acceptance.

Validates:
  1. Synthetic DeltaNet updates at 0.8B and 27B dimensions (including the 3:1
     key/value head expansion) are bit-identical to the portable boundary.
  2. Independent Python binary64 references for DeltaNet and depthwise causal
     convolution (kernels 1, 2, 4, 5).
  3. Actual Qwen3.5-0.8B convolution weights are reproduced bit-for-bit.
  4. Multi-token recurrent state and the complete convolution history match
     portable execution byte-for-byte on real captured inputs (layers 0 and 4,
     each fed its actual preceding-layer hidden state).
  5. Modular backend registration never silently replaces a user operation;
     explicit activation and portable restoration work.
  6. Complete-model A/B/C/D configurations satisfy the unchanged 009G.2
     bounds against pinned llama.cpp at every selected position and are
     byte-identical to each other.  Intermediate final-hidden metrics are
     recorded; the final-hidden 009G.2 bound is asserted at the final position.
  7. Historical experiment archives are unchanged.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402
from tests.qwen35_generation_ref import (  # noqa: E402
    BUILD, CAPTURE, COS_TOL, GFORTH, LOGIT_ABS_TOL, LOGIT_REL_TOL, SMALL,
    metrics, parse_flags, topk,
)
from tests.test_qwen_native_009h import (  # noqa: E402
    FINAL_ABS_TOL, FINAL_REL_TOL, LAYER_ABS_TOL, LAYER_REL_TOL, TOKENS_5,
    make_env,
)

START_COMMIT = "bd7099f3a42bbdcf90a79696a4771bc993aa891b"
TARGET_SHA = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
PINNED = "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3"
LIB = BUILD / "libforth_ssm.dylib"


def run_forth(script: str, *, extra_env=None, timeout=300) -> str:
    env = make_env(libdir=True, portable=False)
    if extra_env:
        env.update(extra_env)
    p = subprocess.run([GFORTH, "-e", script], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"Forth failed rc={p.returncode}\n{out[-4000:]}")
    return out


def run_driver(kind: str, layer: int, inp: Path, out: Path, dump: Path,
               native: bool, timeout: int = 300) -> str:
    env = make_env(libdir=True, portable=False)
    env.pop("FB_SSM_NATIVE", None)
    env.update({"FB_QWEN_MODEL": str(SMALL), "FB_LAYER": str(layer),
                "FB_INP": str(inp), "FB_OUT": str(out), "FB_DUMPDIR": str(dump)})
    if native:
        env["FB_SSM_NATIVE"] = "1"
    p = subprocess.run([GFORTH, str(ROOT / kind)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=timeout)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise AssertionError(f"{kind} failed\n{text[-4000:]}")
    return text


def fill(n: int, seed: int) -> np.ndarray:
    return ((((np.arange(n) + seed) % 137) - 31).astype(np.float32)
            * np.float32(0.001))


def load_lib():
    lib = ctypes.CDLL(str(LIB))
    delta = lib.ssm_delta_f32_forth_neon
    delta.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_void_p]
    conv = lib.ssm_conv_f32_forth_neon
    conv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_size_t, ctypes.c_size_t]
    return delta, conv


@unittest.skipUnless(SMALL.exists() and CAPTURE.exists(),
                     "Qwen3.5-0.8B reference Brain or pinned capture tool missing")
class TestQwenSSM009H1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (LIB.exists()
                and (BUILD / "libforth_f16.dylib").exists()
                and (BUILD / "libforth_bf16.dylib").exists()):
            subprocess.run(["sh", "backends/apple-arm64/build.sh"], cwd=ROOT, check=True)
        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen-ssm-009h1-"))
        cls.delta, cls.conv = load_lib()

        cls.driver_out = subprocess.run(
            [GFORTH, str(ROOT / "tests/qwen-ssm-009h1.fs")], cwd=ROOT,
            env=make_env(libdir=True, portable=False),
            capture_output=True, text=True, timeout=300,
        )
        text = cls.driver_out.stdout + cls.driver_out.stderr
        if cls.driver_out.returncode != 0 or "error:" in text or "Backtrace" in text:
            raise AssertionError(f"SSM driver failed\n{text[-4000:]}")
        cls.driver = parse_flags(text)
        cls.driver_text = text

        # Pinned 5-token capture used by the complete-model comparison.
        cls.cap = cls.tmp / "cap5"
        cls.cap.mkdir()
        p = subprocess.run(
            [str(CAPTURE), str(SMALL), str(cls.cap), "0",
             ",".join(str(i) for i in range(24)), *[str(t) for t in TOKENS_5]],
            cwd=ROOT, capture_output=True, text=True, timeout=600,
        )
        if p.returncode != 0:
            raise AssertionError(f"pinned capture failed:\n{p.stderr[-3000:]}")
        cls.ref_hidden_all = np.fromfile(cls.cap / "result_norm.bin", dtype="<f4").reshape(5, 1024)
        cls.ref_logits_all = np.fromfile(cls.cap / "result_output.bin", dtype="<f4").reshape(5, 248320)

        # 9-token captured inputs for multi-token block comparisons.  The extra
        # token exposes the convolution history after the eighth real token.
        # Requesting layers 0 and 4 also captures l_out-3, the actual input to
        # layer 4 (never substitute embeddings at later layers).
        cls.cap8 = cls.tmp / "cap8"
        cls.cap8.mkdir()
        env = dict(os.environ)
        env["LLAMA_CAP_STEP"] = "1"
        p = subprocess.run(
            [str(CAPTURE), str(SMALL), str(cls.cap8), "0", "0,4",
             *[str(t) for t in TOKENS_5], "888", "279", "15217", "13"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
        )
        if p.returncode != 0:
            raise AssertionError(f"9-token capture failed:\n{p.stderr[-3000:]}")
        cls.inp8 = np.stack([
            np.fromfile(cls.cap8 / f"t{t}" / "model.input_embed.bin", dtype="<f4")
            for t in range(8)
        ]).astype("<f4")
        cls.inp8_path = cls.tmp / "in8.f32"
        cls.inp8.tofile(cls.inp8_path)
        cls.inp8_layer4 = np.stack([
            np.fromfile(cls.cap8 / f"t{t}" / "l_out-3.bin", dtype="<f4")
            for t in range(8)
        ]).astype("<f4")
        cls.inp8_layer4_path = cls.tmp / "in8-layer4.f32"
        cls.inp8_layer4.tofile(cls.inp8_layer4_path)

        cls.complete = cls._run_complete_configs()

    @classmethod
    def _run_complete_configs(cls):
        sets = "\n".join(f"{t} ids {i} cells + !" for i, t in enumerate(TOKENS_5))
        results = {}
        # Labels follow the 009H.1 benchmark contract exactly:
        # A portable/portable, B native DeltaNet/portable conv,
        # C portable DeltaNet/native conv, D native/native.
        for name, dp, cp, nw in [("A", True, True, 1), ("B", False, True, 1),
                                 ("C", True, False, 1), ("D", False, False, 1),
                                 ("D4w", False, False, 4)]:
            d = cls.tmp / f"model-{name}"
            d.mkdir()
            portable = ""
            if dp:
                portable += "s\" FB_SSM_DELTA_PORTABLE\" getenv nip [IF] ' ssm-delta-f32 is op-ssm-delta [THEN]\n"
            if cp:
                portable += "s\" FB_SSM_CONV_PORTABLE\"  getenv nip [IF] ' ssm-conv-f32  is op-ssm-conv  [THEN]\n"
            pool_on = f"{nw} forthbrain-parallel-on\n" if nw > 1 else ""
            pool_off = "forthbrain-parallel-off\n" if nw > 1 else ""
            steps = "\n".join(
                f"{tok} ids {i} cells + @ lbuf q35m-step\n"
                f"q35m-hidden hfd @ write-file throw\n"
                f"lbuf q35m-vocab 4 * lfd @ write-file throw"
                for i, tok in enumerate(TOKENS_5))
            script = f"""
require {ROOT / 'src/qwen35-model.fs'}
s" {SMALL}" brain-open
q35m-init
16 q35m-alloc
q35m-vocab 4 * allocate throw Constant lbuf
Create ids 5 cells allot
{sets}
Variable hfd Variable lfd
s" {d / 'hidden.bin'}" w/o create-file throw hfd !
s" {d / 'logits.bin'}" w/o create-file throw lfd !
{pool_on}{portable}q35m-reset
{steps}
hfd @ close-file throw lfd @ close-file throw
{pool_off}q35m-free brain-close
." DONE" cr
bye
"""
            env = make_env(libdir=True, portable=False)
            env["FB_SSM_DELTA_PORTABLE"] = "1" if dp else ""
            env["FB_SSM_CONV_PORTABLE"] = "1" if cp else ""
            p = subprocess.run([GFORTH, "-e", script], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=600)
            text = p.stdout + p.stderr
            if p.returncode != 0 or "error:" in text or "Backtrace" in text:
                raise AssertionError(f"complete config {name} failed\n{text[-4000:]}")
            hidden = np.fromfile(d / "hidden.bin", dtype="<f4").reshape(5, 1024)
            logits = np.fromfile(d / "logits.bin", dtype="<f4").reshape(5, 248320)
            positions = []
            for t in range(5):
                mh = metrics(hidden[t], cls.ref_hidden_all[t])
                ml = metrics(logits[t], cls.ref_logits_all[t])
                positions.append({
                    "hidden": mh, "logits": ml,
                    "top1": int(np.argmax(logits[t])),
                    "ref_top1": int(np.argmax(cls.ref_logits_all[t])),
                    "top5_set_equal": set(topk(logits[t])) == set(topk(cls.ref_logits_all[t])),
                })
            final = positions[-1]
            ok = (final["hidden"]["max_abs"] <= FINAL_ABS_TOL
                  and final["hidden"]["max_rel"] <= FINAL_REL_TOL
                  and all(m["logits"]["max_abs"] <= LOGIT_ABS_TOL
                          and m["logits"]["max_rel"] <= LOGIT_REL_TOL
                          and m["logits"]["cosine"] >= COS_TOL
                          and m["top1"] == m["ref_top1"]
                          and m["top5_set_equal"] for m in positions))
            results[name] = {
                "ok": bool(ok), "positions": positions,
                "final": final["hidden"], "logits": final["logits"],
                "hidden_bytes": hidden.tobytes(), "logits_bytes": logits.tobytes(),
            }
        return results

    @classmethod
    def tearDownClass(cls):
        import shutil
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # --- 1. Forth driver: synthetic delta, actual conv, backend -------------
    def test_01_synthetic_delta_and_backend(self):
        d = self.driver
        for case in ("SMALL", "B08", "B27", "B27MULTI"):
            self.assertEqual(float(d[f"DELTA_{case}_OUT_MAXABS"]), 0.0, case)
            self.assertEqual(float(d[f"DELTA_{case}_STATE_MAXABS"]), 0.0, case)
            self.assertGreater(float(d[f"DELTA_{case}_STATE_SCALE"]), 0.0, case)
        self.assertEqual(d.get("BACKEND_LOADED"), 1)
        self.assertEqual(d.get("USER_DELTA_PRESERVED_ON_LOAD"), 1)
        self.assertEqual(d.get("USER_CONV_PRESERVED_ON_LOAD"), 1)
        self.assertEqual(d.get("PORTABLE_DELTA_NOT_ACTIVE"), 1)
        self.assertEqual(d.get("DELTA_ACTIVATED"), 1)
        self.assertEqual(d.get("CONV_ACTIVATED"), 1)
        self.assertEqual(d.get("DELTA_NATIVE_SELECTED"), 1)
        self.assertEqual(d.get("CONV_NATIVE_SELECTED"), 1)
        self.assertEqual(d.get("DELTA_RESTORED"), 1)
        self.assertEqual(d.get("CONV_RESTORED"), 1)
        self.assertEqual(d.get("FINAL_DEPTH"), 0)

    def test_02_actual_model_convolution_bit_exact(self):
        d = self.driver
        self.assertEqual(float(d["CONV_MODEL_OUT_MAXABS"]), 0.0)
        self.assertEqual(float(d["CONV_MODEL_NEWHIST_MAXABS"]), 0.0)

    # --- 2. Independent Python references ----------------------------------
    def test_03_independent_delta_reference(self):
        for nv, nk, sk in ((16, 16, 128), (48, 16, 128)):
            st = fill(nv * sk * sk, 0).reshape(nv, sk, sk).copy()
            st0 = st.copy()
            q = fill(nk * sk, 1).reshape(nk, sk)
            k = fill(nk * sk, 2).reshape(nk, sk)
            v = fill(nv * sk, 3).reshape(nv, sk)
            dec = np.full(nv, 0.9, dtype=np.float64)
            beta = np.full(nv, np.float32(0.5), dtype=np.float32)
            out = np.zeros((nv, sk), dtype=np.float32)
            dims = np.array([nv, nk, sk], dtype=np.uint64)
            self.delta(st.ctypes.data, q.ctypes.data, k.ctypes.data, v.ctypes.data,
                       dec.ctypes.data, beta.ctypes.data, out.ctypes.data,
                       dims.ctypes.data)
            M = st0.astype(np.float64)
            O = np.zeros((nv, sk), dtype=np.float32)
            for h in range(nv):
                hk = h % nk
                Mh = (M[h] * dec[h]).astype(np.float32).astype(np.float64)
                p = Mh @ k[hk].astype(np.float64)
                delta = ((v[h].astype(np.float64) - p)
                         * float(beta[h])).astype(np.float32).astype(np.float64)
                Mh = (Mh + np.outer(delta, k[hk].astype(np.float64)))
                Mh = Mh.astype(np.float32).astype(np.float64)
                M[h] = Mh
                O[h] = (Mh @ q[hk].astype(np.float64) / np.sqrt(sk)).astype(np.float32)
            self.assertLessEqual(float(np.abs(out - O).max()), 1e-6, (nv, nk, sk))
            self.assertLessEqual(float(np.abs(M.astype(np.float32) - st).max()), 1e-6,
                                 (nv, nk, sk))
            self.assertEqual(int(np.count_nonzero(out != O)), 0)
            self.assertEqual(int(np.count_nonzero(M.astype(np.float32) != st)), 0)

    def test_04_convolution_kernel_variants_reference(self):
        for kk in (1, 2, 4, 5):
            cd = 32
            nh = kk - 1
            x = fill(cd, 0)
            hist = fill(cd * nh, 1)
            w = fill(cd * kk, 7)
            out = np.zeros(cd, dtype=np.float32)
            newhist = np.zeros(cd * nh, dtype=np.float32)
            self.conv(x.ctypes.data, hist.ctypes.data, out.ctypes.data,
                      newhist.ctypes.data, w.ctypes.data, cd, kk)
            ref = np.empty(cd, dtype=np.float32)
            ref_new = np.empty(cd * nh, dtype=np.float32)
            for ch in range(cd):
                acc = np.float64(0.0)
                for t in range(nh):
                    acc += np.float64(hist[ch * nh + t]) * np.float64(w[ch * kk + t])
                acc += np.float64(x[ch]) * np.float64(w[ch * kk + nh])
                # The portable contract evaluates SiLU from the binary64
                # accumulator and rounds once to F32.  Do not round `raw` first.
                ref[ch] = np.float32(acc / (np.float64(1.0) + math.exp(-acc)))
                for t in range(nh - 1):
                    ref_new[ch * nh + t] = hist[ch * nh + t + 1]
                if nh:
                    ref_new[ch * nh + nh - 1] = x[ch]
            self.assertLessEqual(float(np.abs(out - ref).max()), 1e-6, f"kernel {kk}")
            self.assertEqual(int(np.count_nonzero(newhist != ref_new)), 0, f"hist {kk}")

    # --- 3. Multi-token recurrent state on captured inputs -----------------
    def test_05_multitoken_recurrent_state_bit_exact(self):
        info = parse_gguf_independent(SMALL)
        kv = {k: v[1] for k, v in info.kv.items()}
        sk = kv["qwen35.ssm.state_size"]
        nk = kv["qwen35.ssm.group_count"]
        nv = kv["qwen35.ssm.time_step_rank"]
        per = sk * sk * nv
        conv_dim = 2 * nk * sk + nv * sk
        conv_per = (kv["qwen35.ssm.conv_kernel"] - 1) * conv_dim
        stages = ("attn_norm", "qkv", "z", "beta", "alpha", "gate", "conv_silu",
                  "q", "k", "v", "attn", "gated", "out", "post", "swiglu", "down")
        for layer in (0, 4):
            slot = layer - (layer + 1) // 4
            inp = self.inp8_path if layer == 0 else self.inp8_layer4_path
            dp = self.tmp / f"p{layer}"
            dn = self.tmp / f"n{layer}"
            dp.mkdir(); dn.mkdir()
            run_driver("tests/qwen35-recurrent-009f.fs", layer, inp,
                       self.tmp / f"p{layer}.bin", dp, native=False)
            run_driver("tests/qwen35-recurrent-009f.fs", layer, inp,
                       self.tmp / f"n{layer}.bin", dn, native=True)
            for s in stages:
                for t in range(8):
                    a = np.fromfile(dp / f"{s}-{t}.bin", dtype="<f4")
                    b = np.fromfile(dn / f"{s}-{t}.bin", dtype="<f4")
                    self.assertEqual(int(np.count_nonzero(a != b)), 0,
                                     f"layer {layer} {s}/{t}")
            for t in range(8):
                a = np.fromfile(dp / f"state-{t}.bin", dtype="<f4")[slot * per:(slot + 1) * per]
                b = np.fromfile(dn / f"state-{t}.bin", dtype="<f4")[slot * per:(slot + 1) * per]
                self.assertEqual(int(np.count_nonzero(a != b)), 0, f"state {layer}/{t}")
                if t:
                    a = np.fromfile(dp / f"conv_state-{t-1}.bin", dtype="<f4")[slot * conv_per:(slot + 1) * conv_per]
                    b = np.fromfile(dn / f"conv_state-{t-1}.bin", dtype="<f4")[slot * conv_per:(slot + 1) * conv_per]
                    self.assertEqual(int(np.count_nonzero(a != b)), 0, f"conv {layer}/{t}")
            # Final committed history after token 7: t8 is the extra capture token.
            a = np.fromfile(dp / "conv_state-7.bin", dtype="<f4")[slot * conv_per:(slot + 1) * conv_per]
            b = np.fromfile(dn / "conv_state-7.bin", dtype="<f4")[slot * conv_per:(slot + 1) * conv_per]
            self.assertEqual(int(np.count_nonzero(a != b)), 0, f"final conv {layer}")
            ref = np.fromfile(self.cap8 / "t8" / f"conv_states-{layer}.bin", dtype="<f4")
            self.assertEqual(ref.size, conv_per, f"final capture size {layer}")
            self.assertLessEqual(
                float(np.max(np.abs(a.astype(np.float64) - ref.astype(np.float64)))),
                1e-3, f"final conv vs pinned {layer}")

    # --- 4. Complete model A/B/C/D -----------------------------------------
    def test_06_complete_model_configs(self):
        for name, rec in self.complete.items():
            self.assertTrue(rec["ok"], name)
            for pos in rec["positions"]:
                ml = pos["logits"]
                self.assertLessEqual(ml["max_abs"], LOGIT_ABS_TOL, name)
                self.assertLessEqual(ml["max_rel"], LOGIT_REL_TOL, name)
                self.assertGreaterEqual(ml["cosine"], COS_TOL, name)
                self.assertEqual(pos["top1"], pos["ref_top1"], name)
                self.assertTrue(pos["top5_set_equal"], name)
            final = rec["positions"][-1]
            self.assertLessEqual(final["hidden"]["max_abs"], FINAL_ABS_TOL, name)
            self.assertLessEqual(final["hidden"]["max_rel"], FINAL_REL_TOL, name)
            self.assertGreaterEqual(final["hidden"]["cosine"], COS_TOL, name)
        ref = self.complete["A"]
        for name in ("B", "C", "D", "D4w"):
            self.assertEqual(self.complete[name]["logits_bytes"], ref["logits_bytes"], name)
            self.assertEqual(self.complete[name]["hidden_bytes"], ref["hidden_bytes"], name)

    # --- 5. Selectable RMSNorm rounding variant ----------------------------
    def test_07_rmsnorm_rounding_variant_selectable(self):
        out = subprocess.run(
            [GFORTH, str(ROOT / "tests/qwen-rmsnorm-009h1.fs")], cwd=ROOT,
            env=make_env(libdir=True, portable=False),
            capture_output=True, text=True, timeout=60,
        )
        text = out.stdout + out.stderr
        self.assertEqual(out.returncode, 0, text[-2000:])
        flags = parse_flags(text)
        # Two-node GGML rounding differs from the single-rounding reference by
        # at most one FP32 ULP on this vector, and genuinely selects/restores.
        self.assertGreater(float(flags["RMS_MAXDIFF"]), 0.0)
        self.assertLessEqual(float(flags["RMS_MAXDIFF"]), 1e-6)
        self.assertGreater(int(flags["RMS_BYTE_DIFFS"]), 0)
        self.assertEqual(int(flags["RMS_GGML_SELECTED"]), 1)
        self.assertEqual(int(flags["RMS_PORTABLE_RESTORED"]), 1)
        self.assertEqual(int(flags["FINAL_DEPTH"]), 0)

    # --- 6. Historical archives --------------------------------------------
    def test_08_previous_archives_unchanged(self):
        lines = subprocess.check_output(
            ["git", "ls-tree", "-r", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(lines), 500)
        diff = subprocess.check_output(
            ["git", "diff", "--diff-filter=MDR", "--name-only", START_COMMIT,
             "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        unrelated = [p for p in diff if not p.startswith("experiments/009h1-")]
        self.assertEqual(unrelated, [], f"historical archives modified: {unrelated}")


if __name__ == "__main__":
    unittest.main()
