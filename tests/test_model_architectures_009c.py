"""Experiment 009C — modular architecture selection and fixture tests."""
from __future__ import annotations

import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN = fb_config.qwen27b_model()
START_COMMIT = "4b44c67be17a88db3c4a0fe27fc74774398afa8a"


def env(*, libdir=True, portable=False, qwen=False):
    e = dict(os.environ, XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
             OPENBLAS_NUM_THREADS="1")
    e.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    if libdir and not portable:
        e["FORTHBRAIN_LIBDIR"] = str(BUILD)
    else:
        e.pop("FORTHBRAIN_LIBDIR", None)
    if portable:
        e["FORTHBRAIN_PORTABLE_CORE"] = "1"
    else:
        e.pop("FORTHBRAIN_PORTABLE_CORE", None)
    if qwen:
        e["FB_QWEN_MODEL"] = str(QWEN)
    return e


def run(script: Path, e=None):
    p = subprocess.run(["gforth-fast", str(script)], cwd=ROOT,
                       env=e or env(), capture_output=True, text=True, timeout=900)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        raise AssertionError(f"{script.name} failed rc={p.returncode}\n{out[-5000:]}")
    return out


class TestModelArchitectures009C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fb_config.require_smollm2()
        cls.selection = run(ROOT / "tests/arch-selection-009c.fs")
        cls.fixture = run(ROOT / "tests/arch-fixture-009c.fs")
        bad = Path(tempfile.mkdtemp(prefix="fb-009c-badarch-")) / "bad.gguf"
        raw = bytearray(MODEL.read_bytes())
        pos = raw.find(b"llama")
        assert pos > 0
        raw[pos:pos + 5] = b"qwen2"
        bad.write_bytes(bytes(raw))
        e = env()
        e["FB_BAD_MODEL"] = str(bad)
        cls._bad = bad
        cls.badarch = run(ROOT / "tests/engine-badarch-009b.fs", e)
        if QWEN.exists():
            cls.qwen = run(ROOT / "tests/arch-qwen-unsupported-009c.fs",
                           env(libdir=False, qwen=True))
        else:
            cls.qwen = None

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._bad.parent, ignore_errors=True)

    def test_01_catalog_is_declarative_and_selects_smollm2(self):
        self.assertIn("ARCH_CATALOG=3", self.selection)
        self.assertIn("SELECTED=smollm2", self.selection)
        self.assertIn("SELECTED_OK=1", self.selection)
        self.assertIn("VOCAB=49152", self.selection)
        self.assertIn("EXEC_KIND=2", self.selection)

    def test_02_unselected_architecture_code_is_not_loaded(self):
        self.assertIn("MODEL_WORD_BEFORE=0", self.selection)
        self.assertIn("FIXTURE_MARKER_BEFORE=0", self.selection)
        self.assertIn("MODEL_WORD_AFTER=1", self.selection)
        self.assertIn("FIXTURE_MARKER_AFTER=0", self.selection)

    def test_03_fixture_registers_and_dispatches_without_application_changes(self):
        self.assertIn("FIXTURE_BEFORE=0", self.fixture)
        self.assertIn("LOAD=1", self.fixture)
        self.assertIn("FIXTURE_AFTER=1", self.fixture)
        self.assertIn("SELECTED=fixture", self.fixture)
        self.assertIn("VOCAB=3", self.fixture)
        self.assertIn("CAP=16", self.fixture)
        self.assertIn("USED=1", self.fixture)
        self.assertIn("EXEC_KIND=3", self.fixture)
        self.assertIn("FIXTURE_OK", self.fixture)

    def test_04_patched_architecture_is_rejected(self):
        self.assertIn("BADARCH_REJECTED=", self.badarch)
        self.assertIn("LOADED_AFTER_BAD=0", self.badarch)

    def test_05_real_qwen_architecture_graduated_to_supported(self):
        """010A graduation: the registered qwen35 architecture selects the
        real Qwen3.8-27B file through the ordinary arch-select path (the
        27B was previously rejected by the config-scoped validator). The
        entirely unregistered 'qwen2' architecture is still rejected by
        engine-badarch-009b.fs."""
        if self.qwen is None:
            self.skipTest("Qwen reference model not present")
        self.assertIn("QWEN_ARCH=qwen35", self.qwen)
        self.assertNotIn("QWEN_REJECTED=1", self.qwen)
        self.assertIn("QWEN_SELECTED=1", self.qwen)
        self.assertIn("QWEN_MODEL_ALLOC_ABSENT=1", self.qwen)
        self.assertIn("QWEN_REJECTION_DONE", self.qwen)

    def test_06_previous_archives_present(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(files), 0)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
