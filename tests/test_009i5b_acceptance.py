#!/usr/bin/env python3
"""009I.5B — strict-parity kernel integration acceptance tests (009I.5B).

Validates the qualified strict-parity R002 BF16/FP16 GEMV candidates
(r002-bf16-f2-pw-ldnp, r002-f16-f2-pw-ldnp) against the production fused2
incumbents:

  E1  — candidate is a true FUSED2 drop-in: 0-byte complete-logit diff vs the
        incumbent on prefill and decode.
  E2  — batched prefill remains active with the candidates selected
        (effective batch > 1, fallback none).
  E4  — each contract change is isolated (one binding family changes; GEMM
        tokens unchanged; gate eligible; parity holds).
  E5  — numerical evidence is complete logits, not greedy tokens.
  F7  — durable candidate-specific regression coverage.

The heavy 27B runs live in the assignment archive
(experiments/009i5b-strict-parity-kernel-integration/); this suite is bounded
to model-free checks and Qwen3.5-0.8B runs so the broad regression stays
tractable. 27B bounded validation is driven by the archive's heavy runner.
"""
from __future__ import annotations

import itertools
import os
import tempfile
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


ROOT = Path(__file__).resolve().parents[1]
GFORTH = fb_config.resolve_gforth(fast=True)
ARCHIVE = ROOT / "experiments/009i5b-strict-parity-kernel-integration"
MODEL_08B = fb_config.qwen08b_model()

LOGIBS = 993280  # 248320 vocab x 4 bytes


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


def run_fs(script: Path, env_extra: dict | None = None, timeout: int = 1800) -> str:
    env = base_env()
    if env_extra:
        env.update(env_extra)
    proc = subprocess_run(script, env, timeout)
    if proc.returncode != 0:
        raise AssertionError(f"{script.name} exited {proc.returncode}:\n"
                             f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc.stdout


def subprocess_run(script: Path, env: dict, timeout: int):
    import subprocess
    return subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)


def state_case(case: str, order: str, batch: int, logits: Path,
              model: Path = MODEL_08B) -> bytes:
    out = run_fs(ROOT / "tests/r002-strict-state-009i5b.fs", {
        "TEST_STATE_CASE": case,
        "TEST_STATE_ORDER": order,
        "TEST_STATE_BATCH": str(batch),
        "REVIEW_MODEL": str(model),
        "REVIEW_LARGE": "0",
        "TEST_LOGITS": str(logits),
    })
    assert "009I5B_STATE_OK" in out, out[-2000:]
    return logits.read_bytes()


class TestModelFree(unittest.TestCase):
    def test_strict_selection_and_gate(self):
        out = run_fs(ARCHIVE / "probes/smoke.fs")
        self.assertIn("009I5B_SMOKE_OK", out)

    def test_canary_against_production_incumbents(self):
        out = run_fs(ARCHIVE / "tools/009i5b-canary.fs", timeout=2400)
        self.assertIn("009I5B_SUMMARY cases=198 fails=0", out)
        self.assertIn("status=PASS", out)

    def test_adversarial_binary64_control(self):
        out = run_fs(ARCHIVE / "tools/009i5b-adversarial.fs", timeout=900)
        self.assertIn("kernel=wrong.bf16.f32acc", out)
        self.assertIn("mismatches=8", out)          # control remains detectable
        self.assertIn("009I5B_ADV_SUMMARY cases=7 fails=0", out)


@unittest.skipUnless(MODEL_08B.exists(), "0.8B model not present")
class TestQwen08BParity(unittest.TestCase):
    def test_batch_size_parity_and_incumbent_identity(self):
        """B=1,2,4,8,16 requested chunk sizes, candidate and incumbent,
        sequential vs batched, incremental vs fresh: byte-identical complete
        logits everywhere; selection-change replay byte-identical too."""
        scratch = ROOT / "build/tmp/009i5b"
        scratch.mkdir(parents=True, exist_ok=True)
        vectors: dict[tuple, bytes] = {}
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            for case in ("cand-fresh", "unchanged"):
                for order in ("fresh", "incremental"):
                    for batch in (1, 2, 4, 8, 16):
                        capture = Path(tmp) / f"{case}-{order}-b{batch}.bin"
                        vectors[(case, order, batch)] = state_case(
                            case, order, batch, capture)
            # selection change mid-sequence: full replay, byte-identical
            for order in ("fresh", "incremental"):
                capture = Path(tmp) / f"cand-{order}.bin"
                vectors[(f"cand", order, 8)] = state_case(
                    "cand", order, 8, capture)
        self.assertEqual({len(v) for v in vectors.values()}, {LOGIBS})
        pairs = list(itertools.combinations(sorted(vectors), 2))
        for (a, b) in pairs:
            self.assertEqual(vectors[a], vectors[b],
                             f"{a} vs {b}: complete logits differ")


if __name__ == "__main__":
    unittest.main()