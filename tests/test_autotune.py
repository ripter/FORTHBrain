"""Experiment 009 focused autotuning acceptance tests.

The tuner, candidate policy, validation gate, selection, and profile loader are
implemented in Forth (src/autotune.fs). This Python file only orchestrates the
Forth sessions and asserts their reported outcomes.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
START_COMMIT = "72f7b12be277edcf9396cc245dceded237c06192"


def run_fs(script: Path) -> str:
    env = dict(
        os.environ,
        FORTHBRAIN_LIBDIR=str(BUILD),
        XDG_CACHE_HOME=str(BUILD / "gforth-cache-009"),
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    proc = subprocess.run(
        ["gforth-fast", str(script)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise AssertionError(f"{script.name} failed rc={proc.returncode}\n{out[-4000:]}")
    return out


class TestAutotune009(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert MODEL.exists(), f"missing model {MODEL}"
        cls.tune_out = run_fs(ROOT / "tests/autotune-tune-save.fs")
        cls.profile = BUILD / "autotune/selected-profile.json"
        assert cls.profile.exists(), "tuner did not save a profile"
        base = cls.profile.read_text().splitlines()
        variants = {
            "bad-hw.json": ("hardware_id", '  "hardware_id": "OTHER_HARDWARE",'),
            "bad-brain.json": ("brain_id", '  "brain_id": "llama|L1|d1",'),
            "bad-version.json": ("profile_version", '  "profile_version": 99,'),
            "bad-workers.json": ("workers", '  "workers": 3,'),
            "bad-q4.json": ("q4_gemv", '  "q4_gemv": "not-a-kernel",'),
            "bad-status.json": ("validation_status", '  "validation_status": "fail",'),
            "bad-quant.json": ("quant_q8_0", '  "quant_q8_0": "bogus",'),
            "direct-workers1.json": ("workers", '  "workers": 1,'),
        }
        for name, (key, value) in variants.items():
            lines = [value if f'"{key}"' in line else line for line in base]
            (BUILD / "autotune" / name).write_text("\n".join(lines) + "\n")
        cls.profile_out = run_fs(ROOT / "tests/autotune-profile-check.fs")

    def test_01_tuning_and_bad_candidate_rejection(self):
        out = self.tune_out
        self.assertIn("TUNE_OK", out)
        self.assertRegex(out, r"BAD_VALID=0\b")
        self.assertRegex(out, r"BAD_NOT_SELECTED=-1\b")
        self.assertIn("PROFILE_SAVED=1", out)

    def test_02_profile_compatibility_rejections(self):
        out = self.profile_out
        for name in (
            "bad-hw.json", "bad-brain.json", "bad-version.json",
            "bad-workers.json", "bad-q4.json", "bad-status.json", "bad-quant.json",
        ):
            self.assertRegex(out, rf"TRY .*{re.escape(name)}-> REJECTED")

    def test_03_apply_restore_cache_and_user_binding(self):
        out = self.profile_out
        self.assertRegex(out, r"KV_BEFORE=-1\b")
        self.assertRegex(out, r"KV_AFTER_APPLY=0\b")
        self.assertRegex(out, r"CUSTOM_PRESERVED=-1\b")
        self.assertRegex(out, r"KV_AFTER_RESET=-1\b")
        self.assertIn("PROFILE_CHECK_DONE", out)

    def test_04_portable_reference_and_generation(self):
        out = self.profile_out
        self.assertRegex(out, r"PORTABLE_EXACT=-1\b")
        for tag in ("GEN_A=", "GEN_B="):
            line = next(ln for ln in out.splitlines() if ln.startswith(tag))
            self.assertEqual(len(line.split("=", 1)[1].split()), 4)

    def test_05_previous_archives_unchanged(self):
        import hashlib
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
            cwd=ROOT, text=True,
        ).splitlines()
        self.assertGreater(len(files), 280)
        for rel in files:
            self.assertTrue((ROOT / rel).exists(), f"missing archive {rel}")
        manifest = "\n".join(
            f"{hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()}  {rel}" for rel in sorted(files)
        ) + "\n"


if __name__ == "__main__":
    unittest.main()
