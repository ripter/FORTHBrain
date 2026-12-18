#!/usr/bin/env python3
"""009I.5A — R002.C Step 1 acceptance tests (python orchestration).

Validates the batch-eligibility gate redesign is behaviour-preserving and the
fail-closed/precondition machinery works, per production-integration-acceptance-tests.md.

Groups:
  B/C/D — synthetic-record unit tests (fast, model-free)
  A3/A4 — raw-xt coupling resolution (sentinel kernels, pooled dispatch)
  B1    — custom-operation fallback (real 0.8B model)
  A1    — incumbent batch eligibility (real models, w2 + long32)
  A2    — byte-identical prefill/decode logits vs archived pre-change reference

The heavy A1/A2 tests are split into a separate runner (009i5a-run-heavy-tests.py)
so the lightweight unit tests are fast.
"""
from __future__ import annotations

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


ROOT = Path(__file__).resolve().parents[1]
GFORTH = fb_config.resolve_gforth(fast=True)
TOOLS = ROOT / "experiments/009i5a/tools"
MODEL_08B = fb_config.qwen08b_model()
MODEL_27B = fb_config.qwen27b_model()


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{GFORTH.rsplit('/', 1)[0]}:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TERM"] = "dumb"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)
    return env


def run_fs(script: Path, env_extra: dict | None = None, timeout: int = 2400) -> str:
    env = base_env()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise AssertionError(f"{script.name} exited {proc.returncode}:\n"
                             f"{proc.stdout}\n{proc.stderr}")
    return proc.stdout


class TestGroupBCD(unittest.TestCase):
    def test_synthetic_records(self):
        out = run_fs(ROOT / "tests/kernel-contract-009i5a3.fs")
        self.assertIn("009I5A3_CONTRACT_OK", out)

    def test_independent_backend_selection(self):
        out = run_fs(
            ROOT / "tests/contract-lifecycle-009i5a3.fs",
            {"FORTHBRAIN_PORTABLE_CORE": "1"},
            timeout=60,
        )
        self.assertIn("009I5A3_LIFECYCLE_OK", out)

    def test_contract_module_preserves_load_stack(self):
        script = (
            '123 456 include src/kernel-contract.fs '
            'depth 2 <> throw 456 <> throw 123 <> throw bye'
        )
        for executable in (GFORTH, shutil.which("gforth") or "gforth"):
            with self.subTest(executable=executable):
                proc = subprocess.run(
                    [executable, "-e", script], cwd=ROOT, env=base_env(),
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_signature_tracks_active_execution_policy(self):
        out = run_fs(ROOT / "tests/contract-signature-009i5a5.fs",
                     {"FORTHBRAIN_PORTABLE_CORE": "1"}, timeout=60)
        self.assertIn("009I5A5_SIGNATURE_OK", out)


class TestGroupA34(unittest.TestCase):
    def test_raw_xt_coupling_resolved(self):
        out = run_fs(TOOLS / "009i5a-acceptance-a34.fs")
        self.assertIn("009I5A_A34_OK", out)


@unittest.skipUnless(MODEL_08B.exists(), "0.8B model not present")
class TestGroupB1(unittest.TestCase):
    def test_custom_op_fallback(self):
        # Supply only the archived fixture's model pathname. Keep its relative
        # requires at the same depth and execute its original kernel assertions.
        source = (TOOLS / "009i5a-acceptance-b1.fs").read_text()
        lines = source.splitlines()
        matches = [i for i, line in enumerate(lines)
                   if line.strip().endswith(f'{fb_config.QWEN08B_FILENAME}" 320 fb-open')]
        self.assertEqual(len(matches), 1)
        lines[matches[0]] = '  s" FORTHBRAIN_QWEN35_08B" getenv 320 fb-open'
        scratch = ROOT / "build/tmp/012c"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".fs", dir=scratch) as fixture:
            fixture.write("\n".join(lines) + "\n")
            fixture.flush()
            out = run_fs(Path(fixture.name), {"FORTHBRAIN_QWEN35_08B": str(MODEL_08B)})
        self.assertIn("I5A_B1", out)
        self.assertIn("eff=1", out)
        self.assertIn("fb=custom-op", out)

    def test_actual_contract_bindings(self):
        out = run_fs(
            ROOT / "tests/production-contract-009i5a3.fs",
            {"REVIEW_MODEL": str(MODEL_08B), "REVIEW_LARGE": "0"},
            timeout=120,
        )
        self.assertIn("009I5A3_PRODUCTION_CONTRACT_OK", out)

    def test_raw_rebinding_replays_like_a_fresh_process(self):
        scratch = ROOT / "build/tmp/009i5a3"
        scratch.mkdir(parents=True, exist_ok=True)
        script = ROOT / "tests/contract-state-009i5a3.fs"
        fresh = {}
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            for case in ("qualified", "incompatible", "rowloop"):
                with self.subTest(case=case):
                    vectors = []
                    for order in ("incremental", "fresh"):
                        capture = Path(tmp) / f"{case}-{order}.bin"
                        out = run_fs(script, {
                            "REVIEW_MODEL": str(MODEL_08B),
                            "TEST_STATE_CASE": case,
                            "TEST_STATE_ORDER": order,
                            "TEST_LOGITS": str(capture),
                        }, timeout=120)
                        self.assertIn("009I5A3_STATE_OK", out)
                        vectors.append(capture.read_bytes())
                    self.assertEqual(len(vectors[0]), 248320 * 4)
                    self.assertEqual(vectors[0], vectors[1])
                    fresh[case] = vectors[1]
        if {"qualified", "rowloop"} <= fresh.keys():
            self.assertNotEqual(fresh["qualified"], fresh["rowloop"])

    def test_execution_policy_changes_replay_like_a_fresh_process(self):
        scratch = ROOT / "build/tmp/009i5a5"
        scratch.mkdir(parents=True, exist_ok=True)
        script = ROOT / "tests/contract-state-009i5a5.fs"
        fresh = {}
        cases = ("unchanged", "incompatible", "gap-batchcapable", "gap-qualify",
                 "gap-forwarder", "forwarded-gemv")
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            for case in cases:
                with self.subTest(case=case):
                    vectors = []
                    for order in ("incremental", "fresh"):
                        capture = Path(tmp) / f"{case}-{order}.bin"
                        out = run_fs(script, {
                            "REVIEW_MODEL": str(MODEL_08B),
                            "REVIEW_LARGE": "0",
                            "TEST_STATE_CASE": case,
                            "TEST_STATE_ORDER": order,
                            "TEST_STATE_OBSERVE": "0",
                            "TEST_LOGITS": str(capture),
                        }, timeout=120)
                        self.assertIn("009I5A5_STATE_OK", out)
                        vectors.append(capture.read_bytes())
                    self.assertEqual(len(vectors[0]), 248320 * 4)
                    self.assertTrue(vectors[0] == vectors[1], f"{case}: full logit vectors differ")
                    fresh[case] = vectors[1]
        if {"unchanged", "forwarded-gemv"} <= fresh.keys():
            self.assertTrue(fresh["unchanged"] != fresh["forwarded-gemv"],
                            "rowloop GEMV must differ from the incumbent")


if __name__ == "__main__":
    unittest.main()
