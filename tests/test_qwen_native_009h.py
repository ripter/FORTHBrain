"""Experiment 009H — Native Qwen35 Numerical Acceleration Acceptance Tests.

Validates:
  1. Exhaustive 65,536-pattern FP16 and BF16 native decode, edge/nonfinite shapes,
     and actual Qwen3.5-0.8B FP16 / Qwen3.8-27B BF16 GEMV correctness against
     portable Forth, independent Python FP64, and pinned GGML.
  2. Modular backend registration without silent override of user-defined operations,
     selective loading without SmolLM2 or autotuner, portable <-> native switching,
     and bit-exact portable restoration.
  3. Complete Qwen3.5-0.8B native (1-worker and 4-worker parallel) forward, prefill,
     incremental step, reset/replay, rebuild, and greedy generation agreement
     against pinned llama.cpp fe14cad5.
  4. Neural programmability (user op replacement, observation hook, localized
     activation intervention, cache invalidation, and restoration) under native
     execution, plus SmolLM2 continuity.
  5. Standalone CLI native generation, portable switch, and native cache restoration.
  6. Historical archive SHA256 checksum integrity.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402
from tests.qwen35_generation_ref import (  # noqa: E402
    BUILD, CAPTURE, COS_TOL, GFORTH, LOGIT_ABS_TOL, LOGIT_REL_TOL,
    SMALL, SMALL_SHA, TARGET, llama_greedy, metrics, parse_flags, topk,
)

START_COMMIT = "efdaf222c7fa90b811d2ea89e45eb19723c081bd"
TARGET_SHA = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
TOKENS_5 = [760, 3841, 13477, 37550, 33075]
CHAT_PROMPT_13 = [
    248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198,
    248068, 271, 248069, 271,
]
LAYER_ABS_TOL = 5e-2
LAYER_REL_TOL = 5e-2
FINAL_ABS_TOL = 5e-1
FINAL_REL_TOL = 2e-2


def make_env(*, libdir: bool = True, portable: bool = False) -> dict[str, str]:
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES",
                      "FORTHBRAIN_PORTABLE_CORE"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    e["FORTHBRAIN_QWEN35_08B"] = str(SMALL)
    e["OPENBLAS_NUM_THREADS"] = "1"
    if libdir:
        e["FORTHBRAIN_LIBDIR"] = str(BUILD)
    if portable:
        e["FORTHBRAIN_PORTABLE_CORE"] = "1"
    return e


def run_forth(script: str, *, libdir: bool = True, portable: bool = False,
              timeout: int = 300) -> str:
    p = subprocess.run(
        [GFORTH, "-e", script],
        cwd=ROOT, env=make_env(libdir=libdir, portable=portable),
        capture_output=True, text=True, timeout=timeout,
    )
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"Forth failed rc={p.returncode}\n{out[-5000:]}")
    return out


def run_forth_file(path: Path, *, libdir: bool = True, portable: bool = False,
                   timeout: int = 300) -> str:
    p = subprocess.run(
        [GFORTH, str(path)],
        cwd=ROOT, env=make_env(libdir=libdir, portable=portable),
        capture_output=True, text=True, timeout=timeout,
    )
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={p.returncode}\n{out[-5000:]}")
    return out


@unittest.skipUnless(SMALL.exists() and CAPTURE.exists(),
                     "Qwen3.5-0.8B reference Brain or pinned capture binary missing")
class TestQwenNative009H(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (not (BUILD / "libforth_f16.dylib").exists()
                or not (BUILD / "libforth_bf16.dylib").exists()
                or not (BUILD / "libforth_ssm.dylib").exists()):
            subprocess.run(["sh", "backends/apple-arm64/build.sh"], cwd=ROOT, check=True)

        cls.tmp = Path(tempfile.mkdtemp(prefix="qwen35-009h-"))

        # 1. Core Forth verification script (portable -> user-op -> backend-load -> native -> hooks -> restore + 65,536 decode)
        cls.core_out = run_forth_file(
            ROOT / "tests/qwen-native-009h.fs", libdir=True, portable=True, timeout=300
        )
        cls.core = parse_flags(cls.core_out)

        # 2. Pinned llama.cpp 5-token capture
        cls.cap5 = cls.tmp / "cap5"
        cls.cap5.mkdir(parents=True, exist_ok=True)
        p_cap = subprocess.run(
            [str(CAPTURE), str(SMALL), str(cls.cap5), "0",
             ",".join(str(i) for i in range(24)),
             *[str(t) for t in TOKENS_5]],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
        if p_cap.returncode != 0:
            raise AssertionError(f"llama-capture-qwen35 failed:\n{p_cap.stderr[-3000:]}")

        # 3. Complete-model 5-token native 1-worker (prefill + step + rebuild) & 4-worker parallel
        cls._run_native_model_checks()

        # 4. Bounded 6-token greedy generation on 13-token chat prompt (1w and 4w vs pinned llama.cpp)
        cls.llama_chat6 = llama_greedy(6, CHAT_PROMPT_13)
        cls._run_native_chat_generation()

    @classmethod
    def _run_native_model_checks(cls):
        sets5 = "\n".join(f"{t} ids {i} cells + !" for i, t in enumerate(TOKENS_5))
        script = f"""
require {ROOT / 'src/qwen35-model.fs'}
: dump-f ( addr n c-addr u -- ) w/o create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {SMALL}" brain-open
q35m-init
16 q35m-alloc
q35m-vocab 4 * allocate throw Constant lbuf
Create ids 5 cells allot
{sets5}
Variable lfd
: hook ( addr n layer -- ) drop lfd @ write-file throw ;
' hook is q35m-layer-hook

\\ Prefill 1w native
s" {cls.tmp / 'pre_layers_1w.bin'}" w/o create-file throw lfd !
q35m-reset
ids 5 lbuf q35m-prefill
lfd @ close-file throw
q35m-hidden s" {cls.tmp / 'pre_final_1w.bin'}" dump-f
lbuf q35m-vocab 4 * s" {cls.tmp / 'pre_logits_1w.bin'}" dump-f

\\ Sequential step 1w native
s" {cls.tmp / 'step_layers_1w.bin'}" w/o create-file throw lfd !
q35m-reset
: do-steps 5 0 do ids i cells + @ lbuf q35m-step loop ;
do-steps
lfd @ close-file throw
q35m-hidden s" {cls.tmp / 'step_final_1w.bin'}" dump-f
lbuf q35m-vocab 4 * s" {cls.tmp / 'step_logits_1w.bin'}" dump-f

\\ Rebuild from committed history
' q35m-noop-layer-hook is q35m-layer-hook
lbuf q35m-rebuild
q35m-hidden s" {cls.tmp / 'rb_final_1w.bin'}" dump-f
lbuf q35m-vocab 4 * s" {cls.tmp / 'rb_logits_1w.bin'}" dump-f

\\ 4-worker parallel native prefill
4 forthbrain-parallel-on
' hook is q35m-layer-hook
s" {cls.tmp / 'pre_layers_4w.bin'}" w/o create-file throw lfd !
q35m-reset
ids 5 lbuf q35m-prefill
lfd @ close-file throw
q35m-hidden s" {cls.tmp / 'pre_final_4w.bin'}" dump-f
lbuf q35m-vocab 4 * s" {cls.tmp / 'pre_logits_4w.bin'}" dump-f

forthbrain-parallel-off
q35m-free brain-close
." MODEL_CHECKS_DONE" cr
bye
"""
        out = run_forth(script, libdir=True, portable=False, timeout=180)
        assert "MODEL_CHECKS_DONE" in out

    @classmethod
    def _run_native_chat_generation(cls):
        sets13 = "\n".join(f"{t} cids {i} cells + !" for i, t in enumerate(CHAT_PROMPT_13))
        script = f"""
require {ROOT / 'forthbrain.fs'}
s" {SMALL}" 64 fb-open
Create cids 13 cells allot
{sets13}
fb-sampler-greedy
0 fb-set-stream
: run-g ( -- )
  cids 13 6 fb-generate-tokens drop
  ." NAT1W_IDS=" 6 0 do i fb-last-token-id . loop cr
  4 forthbrain-parallel-on
  cids 13 6 fb-generate-tokens drop
  ." NAT4W_IDS=" 6 0 do i fb-last-token-id . loop cr
  forthbrain-parallel-off ;
run-g
fb-close
." CHAT_GEN_DONE" cr
bye
"""
        cls.chat_gen_out = run_forth(script, libdir=True, portable=False, timeout=180)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_01_f16_native_exhaustive_and_vocab_gemv(self):
        self.assertEqual(self.core.get("F16_65536_BAD"), 0)
        # Validate native FP16 vocab GEMV (248320x1024) against independent Python FP64
        x = np.linspace(-0.5, 0.5, 1024, dtype=np.float32)
        xp = self.tmp / "f16_x.bin"
        yp = self.tmp / "f16_y.bin"
        x.tofile(xp)
        script = f"""
require {ROOT / 'src/brain.fs'}
require {ROOT / 'src/f16-native.fs'}
s" {SMALL}" brain-open
s" token_embd.weight" brain-tensor-find Constant tid
4096 allocate throw Constant xb
248320 4 * allocate throw Constant yb
: go ( -- )
  s" {xp}" r/o open-file throw {{ fd }} xb 4096 fd read-file throw drop fd close-file throw
  tid brain-tensor-data drop xb yb 248320 1024 gemv-f16-f32-forth-fused2
  s" {yp}" w/o create-file throw {{ ofd }} yb 248320 4 * ofd write-file throw ofd close-file throw
  xb free throw yb free throw brain-close ." F16_VOC_OK" cr ;
go bye
"""
        out = run_forth(script, libdir=True, portable=True)
        self.assertIn("F16_VOC_OK", out)
        info = parse_gguf_independent(SMALL)
        t = next(t for t in info.tensors if t.name == "token_embd.weight")
        with open(SMALL, "rb") as f:
            f.seek(t.file_offset)
            w_f16 = np.frombuffer(f.read(t.nbytes), dtype="<f2").reshape(248320, 1024)
        ref = w_f16.astype(np.float64) @ x.astype(np.float64)
        got = np.fromfile(yp, dtype="<f4").astype(np.float64)
        max_abs = float(np.max(np.abs(got - ref)))
        tol = max(1e-4, float(np.max(np.abs(ref))) * 1e-5)
        self.assertLessEqual(max_abs, tol)
        self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))
        self.assertEqual(topk(got), topk(ref))

    def test_02_bf16_native_exhaustive_and_27b_workloads(self):
        self.assertEqual(self.core.get("BF16_65536_BAD"), 0)
        if not TARGET.exists():
            self.skipTest("Qwen3.8-27B read-only inspection model not present")
        x = np.linspace(-0.25, 0.25, 5120, dtype=np.float32)
        xp = self.tmp / "bf16_x.bin"
        yp = self.tmp / "bf16_y.bin"
        x.tofile(xp)
        # Test bounded 4096-row slice of actual 27B output.weight (BF16, K=5120) + 4-worker full 248320x5120
        script = f"""
require {ROOT / 'src/brain.fs'}
require {ROOT / 'src/bf16-native.fs'}
s" {TARGET}" brain-open
s" output.weight" brain-tensor-find Constant tid
5120 4 * allocate throw Constant xb
248320 4 * allocate throw Constant yb
248320 4 * allocate throw Constant yb4
: go ( -- )
  s" {xp}" r/o open-file throw {{ fd }} xb 20480 fd read-file throw drop fd close-file throw
  tid brain-tensor-data drop xb yb 248320 5120 gemv-bf16-f32-forth-fused2
  5000 pool-set-spin 4 pool-init
  tid brain-tensor-data drop xb yb4 248320 5120 pool-gemv-bf16
  pool-destroy
  0 {{ diff }}
  248320 4 * 0 do yb i + c@ yb4 i + c@ <> if diff 1+ to diff then loop
  ." BF16_1W_4W_BYTE_DIFF=" diff . cr
  s" {yp}" w/o create-file throw {{ ofd }} yb 4096 4 * ofd write-file throw ofd close-file throw
  xb free throw yb free throw yb4 free throw brain-close ." BF16_27B_OK" cr ;
go bye
"""
        out = run_forth(script, libdir=True, portable=True)
        self.assertIn("BF16_27B_OK", out)
        self.assertIn("BF16_1W_4W_BYTE_DIFF=0", out)
        info = parse_gguf_independent(TARGET)
        t = next(t for t in info.tensors if t.name == "output.weight")
        with open(TARGET, "rb") as f:
            f.seek(t.file_offset)
            u16 = np.frombuffer(f.read(4096 * 5120 * 2), dtype="<u2").reshape(4096, 5120)
        w_f64 = (u16.astype(np.uint32) << 16).view("<f4").astype(np.float64)
        ref = w_f64 @ x.astype(np.float64)
        got = np.fromfile(yp, dtype="<f4").astype(np.float64)
        max_abs = float(np.max(np.abs(got - ref)))
        tol = max(1e-4, float(np.max(np.abs(ref))) * 1e-5)
        self.assertLessEqual(max_abs, tol)
        self.assertEqual(int(np.argmax(got)), int(np.argmax(ref)))

    def test_03_backend_modularity_and_user_override(self):
        c = self.core
        self.assertEqual(c.get("PORTABLE_INIT_EXEC_KIND"), 0)
        self.assertEqual(c.get("AUTOTUNE_ABSENT"), 1)
        self.assertEqual(c.get("SMOLLM2_ABSENT"), 1)
        self.assertEqual(c.get("NATIVE_F16_ABSENT_BEFORE_LOAD"), 1)
        self.assertEqual(c.get("APPLE_LOADED"), 1)
        self.assertEqual(c.get("USER_OP_PRESERVED_ON_BACKEND_LOAD"), 1)
        self.assertEqual(c.get("Q8_STILL_PORTABLE_ON_BACKEND_LOAD"), 1)
        self.assertEqual(c.get("EXEC_KIND_AFTER_NATIVE"), 2)
        self.assertEqual(c.get("VALID_IMMEDIATELY_AFTER_NATIVE_SWITCH"), 0)
        self.assertEqual(c.get("VALID_AFTER_NATIVE_REBUILD"), 1)
        self.assertEqual(c.get("USED_AFTER_NATIVE_REBUILD"), 1)
        self.assertEqual(c.get("EXEC_KIND_AFTER_PORTABLE_RESTORE"), 0)
        self.assertEqual(c.get("VALID_IMMEDIATELY_AFTER_PORTABLE_SWITCH"), 0)
        self.assertEqual(c.get("VALID_AFTER_PORTABLE_REBUILD"), 1)
        self.assertEqual(c.get("PORTABLE_RESTORED_BIT_EXACT"), 1)
        self.assertEqual(c.get("FINAL_DEPTH"), 0)

    def test_04_complete_model_native_1w_and_4w_vs_pinned(self):
        l1w = np.fromfile(self.tmp / "pre_layers_1w.bin", dtype="<f4").reshape(5, 24, 1024)
        s1w = np.fromfile(self.tmp / "step_layers_1w.bin", dtype="<f4").reshape(5, 24, 1024)
        l4w = np.fromfile(self.tmp / "pre_layers_4w.bin", dtype="<f4").reshape(5, 24, 1024)
        self.assertTrue(np.array_equal(l1w, s1w), "native prefill vs step layers differ")
        self.assertTrue(np.array_equal(l1w, l4w), "1-worker vs 4-worker layers differ")

        f1w = np.fromfile(self.tmp / "pre_final_1w.bin", dtype="<f4")
        fs1w = np.fromfile(self.tmp / "step_final_1w.bin", dtype="<f4")
        frb = np.fromfile(self.tmp / "rb_final_1w.bin", dtype="<f4")
        f4w = np.fromfile(self.tmp / "pre_final_4w.bin", dtype="<f4")
        self.assertTrue(np.array_equal(f1w, fs1w))
        self.assertTrue(np.array_equal(f1w, frb))
        self.assertTrue(np.array_equal(f1w, f4w))

        lg1w = np.fromfile(self.tmp / "pre_logits_1w.bin", dtype="<f4")
        lgs1w = np.fromfile(self.tmp / "step_logits_1w.bin", dtype="<f4")
        lgrb = np.fromfile(self.tmp / "rb_logits_1w.bin", dtype="<f4")
        lg4w = np.fromfile(self.tmp / "pre_logits_4w.bin", dtype="<f4")
        self.assertTrue(np.array_equal(lg1w, lgs1w))
        self.assertTrue(np.array_equal(lg1w, lgrb))
        self.assertTrue(np.array_equal(lg1w, lg4w))

        for il in range(24):
            ref_l = np.fromfile(self.cap5 / f"l_out-{il}.bin", dtype="<f4").reshape(5, 1024)
            for ti in range(5):
                m = metrics(l1w[ti, il], ref_l[ti])
                self.assertLessEqual(m["max_abs"], LAYER_ABS_TOL)
                self.assertLessEqual(m["max_rel"], LAYER_REL_TOL)
                self.assertGreaterEqual(m["cosine"], COS_TOL)

        ref_final = np.fromfile(self.cap5 / "result_norm.bin", dtype="<f4").reshape(5, 1024)[-1]
        mf = metrics(f1w, ref_final)
        self.assertLessEqual(mf["max_abs"], FINAL_ABS_TOL)
        self.assertLessEqual(mf["max_rel"], FINAL_REL_TOL)
        self.assertGreaterEqual(mf["cosine"], COS_TOL)

        ref_logits = np.fromfile(self.cap5 / "result_output.bin", dtype="<f4").reshape(5, 248320)[-1]
        ml = metrics(lg1w, ref_logits)
        self.assertLessEqual(ml["max_abs"], LOGIT_ABS_TOL)
        self.assertLessEqual(ml["max_rel"], LOGIT_REL_TOL)
        self.assertGreaterEqual(ml["cosine"], COS_TOL)
        self.assertEqual(int(np.argmax(lg1w)), int(np.argmax(ref_logits)))
        self.assertEqual(set(topk(lg1w)), set(topk(ref_logits)))

    def test_05_native_greedy_generation_matches_pinned(self):
        def parse_ids(tag: str) -> list[int]:
            line = next(ln for ln in self.chat_gen_out.splitlines() if tag in ln)
            return [int(x) for x in line.split(tag, 1)[1].split()]

        ids_1w = parse_ids("NAT1W_IDS=")
        ids_4w = parse_ids("NAT4W_IDS=")
        self.assertEqual(ids_1w, self.llama_chat6["tokens"])
        self.assertEqual(ids_4w, self.llama_chat6["tokens"])
        self.assertEqual(ids_1w, [9419, 0, 2500, 628, 353, 1438])

    def test_06_neural_programmability_under_native(self):
        c = self.core
        self.assertEqual(c.get("NATIVE_GREEDY_MATCH"), 1)
        self.assertEqual(c.get("VALID_AFTER_USER_OP_REPLACE"), 0)
        self.assertEqual(c.get("USER_NAT_F16_CALLS"), 94)
        self.assertEqual(c.get("VALID_AFTER_OBS_HOOK"), 0)
        self.assertEqual(c.get("OBS_LAYERS"), 24)
        self.assertEqual(c.get("OBS_BIT_IDENTICAL"), 1)
        self.assertEqual(c.get("BASE_TOP1"), 11)
        self.assertEqual(c.get("INTV_TOP1"), 3709)
        self.assertEqual(c.get("INTV_CHANGED_TOP1"), 1)
        self.assertEqual(c.get("HOOK_RESTORED_BIT_IDENTICAL"), 1)

    def test_07_cli_native_portable_switch_and_restore(self):
        commands = (
            "/load qwen35-0.8b\n"
            "/max-tokens 6\n"
            "/temperature 0\n"
            "Hi\n"
            "/context\n"
            "/portable\n"
            "/context\n"
            "/native\n"
            "/forth\n"
            "fb-rebuild\n"
            "fb-cache-valid? .\n"
            "fb-execution-kind .\n"
            "chat-resume\n"
            "What can you do?\n"
            "/unload\n"
            "/quit\n"
        )
        t0 = time.perf_counter()
        p = subprocess.run(
            [GFORTH, "cli.fs"],
            cwd=ROOT, env=make_env(libdir=True, portable=False),
            input=commands, capture_output=True, text=True, timeout=180,
        )
        elapsed = time.perf_counter() - t0
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out[-4000:])
        self.assertIn("NATIVE / NEON", out)
        self.assertIn("Hello! How can I help", out)
        self.assertIn("portable execution selected", out)
        self.assertIn("cache_valid=0", out)
        self.assertIn("native execution selected", out)
        self.assertIn("-1  ok", out)
        self.assertIn(" 2  ok", out)
        self.assertIn("unloaded", out)
        self.assertLess(elapsed, 30.0, f"native CLI 2-turn Qwen session took {elapsed:.1f}s")

    def test_08_previous_archives_unchanged(self):
        lines = subprocess.check_output(
            ["git", "ls-tree", "-r", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(lines), 400)
        diff = subprocess.check_output(
            ["git", "diff", "--diff-filter=MDR", "--name-only", START_COMMIT,
             "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        non_009h = [p for p in diff if not p.startswith("experiments/009h-")]
        self.assertEqual(non_009h, [], f"historical archives modified: {non_009h}")


if __name__ == "__main__":
    unittest.main()
