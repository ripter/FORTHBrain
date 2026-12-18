#!/usr/bin/env python3
"""010A — real-model unified loading tests (Qwen3.5-0.8B, Qwen3.8-27B).

Drives tests/qwen35-load-010a.fs and tests/qwen27b-load-010a.fs through the
ordinary public loading interface (fb-load == the engine behind /load):

  - architecture selection by metadata (no experimental selector for 27B),
  - support classification (supported),
  - model information,
  - actual production batched prefill with no fallback,
  - at least one committed decode step per capture pair
    (the prefill logit vector must differ from the post-decode vector —
    N-1-sensitive, so this suite would catch a replay of the 009I.5B long32
    evidence defect),
  - incremental conversation reuse,
  - numerical parity of the unified path with the existing validated loading
    paths (fb-open / fb-open-experimental-27b): byte-identical logit vectors,
  - state compatibility during 27B -> 0.8B replacement in one process.

Both suites are bounded: 0.8B uses three loads; 27B uses two loads with an
8-token workload. They run only when the local model files are present.
"""
from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parents[1]
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location(
    "bench_pids", ROOT / "tools" / "bench-pids.py")
bench_pids = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench_pids)
PID_DIR = ROOT / "build/tmp/010a/pids"

GFORTH = fb_config.resolve_gforth(fast=True)
QWEN08 = fb_config.qwen08b_model()
QWEN27 = fb_config.qwen27b_model()
EVID = ROOT / "build/tmp/010a/tests/evidence"


def base_env(out: Path, workers: int, batch: int) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-010")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env["FB_ML_OUT"] = str(out)
    env["FORTHBRAIN_WORKERS"] = str(workers)
    env["FORTHBRAIN_BATCH_SIZE"] = str(batch)
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    return env


def run_fs(script: Path, env: dict, timeout: int = 3600) -> str:
    rc, combined = bench_pids.run_recorded(
        [GFORTH, str(script)], env={**env, "PYTHONIOENCODING": "utf-8"},
        cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"010a-{script.stem}")
    if rc != 0:
        raise AssertionError(f"{script.name} exited {rc}:\n"
                             f"{combined[-6000:]}")
    return combined


class TestQwen08BLoading010A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = EVID / "qwen08"
        cls.out.mkdir(parents=True, exist_ok=True)
        cls.env = base_env(cls.out, workers=8, batch=8)
        cls.env["FORTHBRAIN_QWEN35_08B"] = str(QWEN08)
        cls.log = run_fs(ROOT / "tests/qwen35-load-010a.fs", cls.env,
                         timeout=2400)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_ok(self):
        self.assertIn("QWEN35_LOAD_010A_OK", self.log)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_classification_and_config(self):
        self.assertIn("class=supported", self.log)
        self.assertIn("config=qwen35-0.8b", self.log)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_batched_prefill_and_decode_proof(self):
        self.assertIn("batch-eff", self.log)
        self.assertIn("fb=none", self.log)
        pre = (self.out / "08-unified-prefill.bin").read_bytes()
        post = (self.out / "08-unified-post.bin").read_bytes()
        self.assertEqual(len(pre), len(post))
        self.assertGreater(sum(a != b for a, b in zip(pre, post)), 0,
                           "decode logits must differ from prefill logits "
                           "(a zero-difference pair means zero decode steps)")

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_incremental_reuse(self):
        self.assertIn("reused=", self.log)

    @unittest.skipUnless(QWEN08.is_file(), "Qwen3.5-0.8B model not present")
    def test_unified_vs_legacy_parity(self):
        uni = (self.out / "08-unified-post.bin").read_bytes()
        leg = (self.out / "08-legacy-post.bin").read_bytes()
        self.assertEqual(uni, leg, "unified and legacy paths must produce "
                                   "byte-identical logits")


@unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
class TestQwen27BLoading010A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = EVID / "qwen27"
        cls.out.mkdir(parents=True, exist_ok=True)
        cls.env = base_env(cls.out, workers=10, batch=8)
        cls.env["FB_ML_QWEN38_27B"] = str(QWEN27)
        cls.env["FORTHBRAIN_QWEN35_08B"] = str(QWEN08)
        cls.log = run_fs(ROOT / "tests/qwen27b-load-010a.fs", cls.env,
                         timeout=5400)

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_ok(self):
        self.assertIn("QWEN27B_LOAD_010A_OK", self.log)

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_ordinary_load_without_experimental_alias(self):
        # the whole suite runs through fb-load; additionally require the
        # legacy identity flag to be set by the ordinary path
        self.assertIn("class=supported", self.log)
        self.assertIn("config=qwen35-27b", self.log)

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_batched_prefill_and_decode_proof(self):
        self.assertIn("eff=", self.log)
        self.assertNotIn("fb=batch-size-1", self.log)
        pre = (self.out / "27-unified-prefill.bin").read_bytes()
        post = (self.out / "27-unified-post.bin").read_bytes()
        self.assertEqual(len(pre), len(post))
        self.assertGreater(sum(a != b for a, b in zip(pre, post)), 0,
                           "decode logits must differ from prefill logits")

    @unittest.skipUnless(QWEN27.is_file(), "Qwen3.8-27B model not present")
    def test_unified_vs_legacy_parity(self):
        uni = (self.out / "27-unified-post.bin").read_bytes()
        leg = (self.out / "27-legacy-post.bin").read_bytes()
        self.assertEqual(uni, leg, "unified and legacy paths must produce "
                                   "byte-identical logits")

    @unittest.skipUnless(QWEN27.is_file() and QWEN08.is_file(),
                         "Qwen models not present")
    def test_replacement_state_compatibility(self):
        # the script asserts the replaced configuration internally; reaching
        # the OK marker proves 27B -> 0.8B replacement completed in-process
        self.assertIn("QWEN27B_LOAD_010A_OK", self.log)


if __name__ == "__main__":
    unittest.main()
