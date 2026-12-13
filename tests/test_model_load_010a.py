#!/usr/bin/env python3
"""010A — unified model loading engine tests.

Drives the durable engine-level script (tests/model-load-010a.fs) with
synthetic GGUF skeletons (tests/gguf_synth.py) and symlinked path forms, and
checks model information surfaced through the public engine interface words.

The heavy Qwen model checks live in the other 010A suites
(tests/qwen35-load-010a.fs, tests/qwen27b-load-010a.fs); this suite stays
SmolLM2/model-free so the broad regression remains tractable.
"""
from __future__ import annotations

import os
import shutil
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
SMALL = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08 = fb_config.qwen08b_model()
TMP = ROOT / "build/tmp/010a/tests"
FIX = TMP / "fix"
HOME_DIR = TMP / "home"

from tests.gguf_synth import arch_kv, kv_string, synth_gguf  # noqa: E402


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-010")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env["HOME"] = str(HOME_DIR)
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def run_fs(script: Path, env_extra: dict | None = None, timeout: int = 1800) -> str:
    env = base_env()
    if env_extra:
        env.update(env_extra)
    rc, combined = bench_pids.run_recorded(
        [GFORTH, str(script)], env=env, cwd=ROOT, pid_dir=PID_DIR,
        timeout=timeout, task=f"010a-ml-{script.stem}")
    if rc != 0:
        raise AssertionError(f"{script.name} exited {rc}:\n"
                             f"{combined[-5000:]}")
    return combined


def prepare_fixtures() -> dict[str, str]:
    FIX.mkdir(parents=True, exist_ok=True)
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "FB_ML_SMOLLM2": str(SMALL),
        "FB_ML_QWEN08": str(QWEN08),
    }
    # structurally valid GGUF with a bogus magic word
    bad = FIX / "bad-magic.gguf"
    bad.write_bytes(b"NOPE" + bytes(512))
    paths["FB_ML_BAD_MAGIC"] = str(bad)

    # valid GGUF skeleton, unknown architecture
    badarch = FIX / "future-arch.gguf"
    synth_gguf(badarch, arch_kv("futurearch"))
    paths["FB_ML_BAD_ARCH"] = str(badarch)

    # valid GGUF skeleton, qwen35 architecture without the validated dims
    badconfig = FIX / "qwen35-mystery.gguf"
    synth_gguf(badconfig, arch_kv("qwen35", tokenizer_pre="qwen35",
                                   extra={"qwen35.block_count": 999}))
    paths["FB_ML_BAD_CONFIG"] = str(badconfig)

    # valid skeleton with the SmolLM2-135M dims but a mismatched tokenizer
    tok = FIX / "llama-wrong-tokenizer.gguf"
    synth_gguf(tok, arch_kv(
        "llama", tokenizer_pre="qwen35",
        extra={
            "llama.block_count": 30,
            "llama.embedding_length": 576,
            "llama.feed_forward_length": 1536,
            "llama.attention.head_count": 9,
            "llama.attention.head_count_kv": 3,
            "llama.vocab_size": 49152,
        }))
    paths["FB_ML_TOK_MISMATCH"] = str(tok)

    # ~-expansion target: HOME_DIR/ml-smollm2-link.gguf -> real model
    tilde_link = HOME_DIR / "ml-smollm2-link.gguf"
    try:
        tilde_link.unlink()
    except FileNotFoundError:
        pass
    tilde_link.symlink_to(SMALL)
    paths["FB_ML_TILDE"] = "~/ml-smollm2-link.gguf"

    # path with spaces
    spaced = FIX / "model with spaces.gguf"
    try:
        spaced.unlink()
    except FileNotFoundError:
        pass
    spaced.symlink_to(SMALL)
    paths["FB_ML_SPACED"] = str(spaced)

    # oversized path (non-existent)
    longpath = FIX / ("x" * 300)
    paths["FB_ML_LONGPATH"] = str(longpath)
    return paths


class TestModelLoading010A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = prepare_fixtures()

    @unittest.skipUnless(SMALL.exists(), "SmolLM2 reference Brain missing")
    def test_engine_unified_loading_surface(self):
        out = run_fs(ROOT / "tests/model-load-010a.fs", self.env)
        self.assertIn("MODEL_LOAD_010A_OK", out)
        # the info surface must carry the classification fields
        self.assertIn("class=supported", out)
        self.assertIn("config=smollm2-135m", out)

    def test_qwen35_configuration_diagnostics(self):
        """A qwen35-architecture model that is neither validated
        configuration is refused with an understandable diagnostic, stably,
        leaving the engine clean (separate process)."""
        out = run_fs(ROOT / "tests/model-load-qwen35-diag-010a.fs", self.env)
        self.assertIn("MODEL_LOAD_QWEN35_DIAG_010A_OK", out)
        self.assertIn("no validated configuration for architecture qwen35", out)


if __name__ == "__main__":
    unittest.main()
