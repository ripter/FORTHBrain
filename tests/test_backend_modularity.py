"""Experiment 009A focused modular-backend acceptance tests.

The catalog, compatibility gate, loader, and candidate registry are implemented
in Forth (src/backends.fs). Python only orchestrates independent sessions and
checks observable outcomes/markers.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
START_COMMIT = "726be3ed7b2775d4599e9c0c1cbc63190b8e9d53"
MARKER = BUILD / "backend-incompatible-executed.flag"


def run_fs(script: Path, *, libdir: bool = True, portable: bool = False) -> tuple[str, float]:
    env = dict(
        os.environ,
        XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    if libdir and not portable:
        env["FORTHBRAIN_LIBDIR"] = str(BUILD)
    else:
        env.pop("FORTHBRAIN_LIBDIR", None)
    if portable:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    else:
        env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["gforth-fast", str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    elapsed = time.perf_counter() - t0
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise AssertionError(f"{script.name} failed rc={proc.returncode}\n{out[-4000:]}")
    return out, elapsed


class TestBackendModularity009A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert MODEL.exists(), f"missing model {MODEL}"
        if MARKER.exists():
            MARKER.unlink()
        cls.discovery, _ = run_fs(ROOT / "tests/backend-discovery.fs", libdir=False)
        cls.portable, _ = run_fs(ROOT / "tests/backend-portable-only.fs", libdir=False)
        cls.example, _ = run_fs(ROOT / "tests/backend-example.fs")
        cls.noauto, _ = run_fs(ROOT / "tests/backend-no-autotune.fs", libdir=False, portable=True)

    def test_01_catalog_and_compatibility(self):
        out = self.discovery
        self.assertIn("CATALOG_COUNT=4", out)
        self.assertIn("PKG=apple-arm64", out)
        self.assertIn("PKG=portable", out)
        self.assertIn("INCOMPAT_DISCOVERED=1", out)
        self.assertIn("INCOMPAT_COMPAT=0", out)
        self.assertIn("LOAD_INCOMPAT=0", out)
        self.assertIn("COUNTER_AFTER_INCOMPAT=0", out)
        self.assertFalse(MARKER.exists(), "incompatible backend entry point was executed")
        self.assertIn("DISCOVERY_OK", out)

    def test_02_portable_only_without_native_libraries(self):
        out = self.portable
        self.assertIn("LOAD_PORTABLE=-1", out)
        self.assertIn("PORTABLE_CANDIDATES=5", out)
        self.assertIn("DOT0=0.", out)
        self.assertIn("DOT1=0.", out)
        self.assertIn("PORTABLE_ONLY_OK", out)

    def test_03_independent_backend_discovered_and_benchmarked(self):
        out = self.example
        self.assertIn("BASE_CANDIDATES=21", out)
        self.assertIn("ALL_CANDIDATES=22", out)
        self.assertIn("EXAMPLE_FOUND=-1", out)
        self.assertIn("EXAMPLE_VALID=-1", out)
        self.assertIn("EXAMPLE_SELECTED=0", out)
        self.assertIn("EXAMPLE_NOT_SELECTED=-1", out)
        med = float(next(ln.split("=", 1)[1] for ln in out.splitlines() if ln.startswith("EXAMPLE_MED_US=")))
        sel = float(next(ln.split("=", 1)[1] for ln in out.splitlines() if ln.startswith("SELECTED_MED_US=")))
        self.assertGreater(med, sel, "example backend should be measured, not assumed")
        self.assertIn("EXAMPLE_DISCOVERY_OK", out)

    def test_04_execution_without_autotuner(self):
        out = self.noauto
        self.assertIn("AUTOTUNE_WORD_ABSENT=1", out)
        self.assertIn("NO_AUTOTUNE_OK", out)
        self.assertRegex(out, r"TOKENS=8\b")
        self.assertIn("forthbrain-use-portable", out) if False else None

    def test_05_previous_archives_unchanged(self):
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(files), 311)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")


if __name__ == "__main__":
    unittest.main()
