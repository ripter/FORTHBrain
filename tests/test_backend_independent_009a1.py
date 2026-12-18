"""Experiment 009A.1 — backend-independent portable neural execution tests."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
START_COMMIT = "0db621ee061576bf5109a9b8c7f4777b65fc52c1"


class TestBackendIndependentCore009A1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert MODEL.exists(), f"missing model {MODEL}"

        # Isolated tree: source + tests + model only; no build/*.dylib and no cache
        # that can see the primary build directory.
        cls.iso = Path(tempfile.mkdtemp(prefix="fb-009a1-isolated-"))
        shutil.copytree(ROOT / "src", cls.iso / "src")
        shutil.copytree(ROOT / "architectures", cls.iso / "architectures")
        (cls.iso / "tests").mkdir()
        shutil.copy2(ROOT / "tests/portable-complete.fs", cls.iso / "tests")
        (cls.iso / "build/models").mkdir(parents=True)
        os.symlink(MODEL, cls.iso / "build/models" / MODEL.name)
        (cls.iso / "lib").mkdir()
        (cls.iso / "cache").mkdir()
        env = dict(os.environ, FORTHBRAIN_PORTABLE_CORE="1", XDG_CACHE_HOME=str(cls.iso / "cache"))
        env.pop("FORTHBRAIN_LIBDIR", None)
        env.pop("GGML_CPU_LIB", None)
        env["OPENBLAS_NUM_THREADS"] = "1"
        cls.proc = subprocess.run(
            ["gforth-fast", "tests/portable-complete.fs"],
            cwd=cls.iso, env=env, capture_output=True, text=True, timeout=900,
        )
        cls.iso_out = cls.proc.stdout + cls.proc.stderr
        cls.native_artifacts = list(cls.iso.rglob("*.dylib")) + list(cls.iso.rglob("libforth*"))

        # Explicit portable -> load Apple -> select native -> restore portable.
        env_switch = dict(os.environ, FORTHBRAIN_PORTABLE_CORE="1",
                          FORTHBRAIN_LIBDIR=str(BUILD),
                          XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
                          OPENBLAS_NUM_THREADS="1")
        cls.switch = subprocess.run(
            ["gforth-fast", "tests/backend-switch-009a1.fs"],
            cwd=ROOT, env=env_switch, capture_output=True, text=True, timeout=300,
        ).stdout

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.iso, ignore_errors=True)

    def test_01_isolated_tree_has_no_native_libraries(self):
        self.assertEqual(self.native_artifacts, [], f"native artifacts leaked into isolation: {self.native_artifacts}")
        self.assertEqual(self.proc.returncode, 0, self.iso_out[-4000:])
        self.assertIn("PORTABLE_COMPLETE_OK", self.iso_out)
        self.assertIn("PORTABLE_Q4=gemv-q4-q8-scalar", self.iso_out)
        self.assertIn("PORTABLE_ATTN=causal-gqa-attn-cached-f32", self.iso_out)

    def test_02_isolated_portable_generation_and_activation(self):
        out = self.iso_out
        self.assertIn("PROMPT_TOKENS=5", out)
        self.assertIn("GEN_TOKENS=2", out)
        self.assertIn("OBS_BYTES=184320", out)
        self.assertIn("RESTORED_EXACT=-1", out)

    def test_03_isolated_portable_matches_python_oracle(self):
        from tests.oracle_model_forward import SmolLM2Oracle
        oracle = SmolLM2Oracle(MODEL)
        ids = [504, 3575, 282, 4649, 314]
        ref = oracle.forward_cached(ids)["logits"][-1].astype(np.float64)
        got = np.fromfile(self.iso / "build/portable-check/forth-logits.bin", dtype=np.float32).astype(np.float64)
        self.assertEqual(got.shape, ref.shape)
        max_abs = float(np.max(np.abs(got - ref)))
        self.assertLessEqual(max_abs, 1e-4, f"portable logits differ from oracle: {max_abs}")
        self.assertEqual(int(got.argmax()), int(ref.argmax()))

    def test_04_explicit_native_load_and_restore(self):
        out = self.switch
        self.assertIn("AFTER_LOAD_Q4=gemv-q4-q8-scalar", out)
        self.assertIn("AFTER_LOAD_ATTN=causal-gqa-attn-cached-f32", out)
        self.assertIn("REGISTRATION_DID_NOT_ACTIVATE=-1", out)
        self.assertIn("NATIVE_Q4=gemv-q4-q8-forth-fused4", out)
        self.assertIn("RESTORED_Q4=gemv-q4-q8-scalar", out)
        self.assertIn("PORTABLE_RESTORED_EXACT=-1", out)
        self.assertIn("SWITCH_OK", out)

    def test_05_previous_archives_unchanged(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(files), 330)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
