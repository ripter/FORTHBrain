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
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GFORTH = os.environ.get(
    "GFORTH_FAST", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
TOOLS = ROOT / "experiments/009i5a/tools"
MODEL_08B = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
MODEL_27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")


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
        out = run_fs(TOOLS / "009i5a-acceptance-bcd.fs")
        self.assertIn("009I5A_BCD_OK", out)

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


class TestGroupA34(unittest.TestCase):
    def test_raw_xt_coupling_resolved(self):
        out = run_fs(TOOLS / "009i5a-acceptance-a34.fs")
        self.assertIn("009I5A_A34_OK", out)


@unittest.skipUnless(MODEL_08B.exists(), "0.8B model not present")
class TestGroupB1(unittest.TestCase):
    def test_custom_op_fallback(self):
        out = run_fs(TOOLS / "009i5a-acceptance-b1.fs")
        self.assertIn("I5A_B1", out)
        self.assertIn("eff=1", out)
        self.assertIn("fb=custom-op", out)


if __name__ == "__main__":
    unittest.main()
