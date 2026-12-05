"""Experiment 009I.4D — Focused batched prefill contract, kernel, and integration tests."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
SMOLLM = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GFORTH = (
    shutil.which("gforth-fast")
    or "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"
)


def run_forth_file(path: Path, extra_env: dict[str, str] | None = None, timeout: int = 300) -> str:
    env = dict(os.environ)
    env["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{env.get('PATH', '')}"
    env["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    env["FORTHBRAIN_LIBDIR"] = str(BUILD)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [GFORTH, str(path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={proc.returncode}\n{out[-6000:]}")
    return out


class TestBatchedPrefill009I4D(unittest.TestCase):
    def test_01_batch_operation_contract_portable(self):
        out = run_forth_file(ROOT / "tests/batch-ops-contract-009i4d.fs")
        self.assertIn("009I4D_BATCH_CONTRACT_OK", out)

    def test_02_native_batched_gemm_exactness(self):
        out = run_forth_file(ROOT / "tests/gemm-native-009i4d.fs")
        self.assertIn("009I4D_NATIVE_GEMM_OK", out)


if __name__ == "__main__":
    unittest.main()
