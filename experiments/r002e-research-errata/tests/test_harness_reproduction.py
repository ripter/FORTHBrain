#!/usr/bin/env python3
"""R002.E focused test — corrected harness reproduction.

Runs the five documented R002.P reproduction commands against the corrected
R002.E harness and asserts:

  * every command completes with exit status 0 (the historical driver crashed
    with SIGSEGV for the deliberately incorrect candidates);
  * the deliberately incorrect kernels are rejected for NUMERICAL reasons —
    FAIL verdicts with a non-zero byte difference — never by a process crash;
  * unsupported worker configurations are rejected BEFORE dispatch (SKIP lines
    carrying reason=candidate-not-pool-safe) when the candidate is not
    registered pool-safe;
  * valid multi-worker experimental kernels are still supported: a correct,
    re-entrant kernel passes at nw=1 and nw=8, and the memory-safe incorrect
    kernels are rejected at both worker counts;
  * the corrected fill words give full weight coverage (the historical fill
    covered 25.07% and left 3,069 output rows exactly zero).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002e-research-errata"
TOOLS = EXP / "tools"
HARNESS = TOOLS / "r002e-harness.fs"
ARCHIVED_WRONG = ROOT / "experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs"
CORRECTED_WRONG = TOOLS / "r002e-wrong-candidates.fs"
GFORTH = shutil.which("gforth-fast") or "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"


def env(**extra):
    e = dict(os.environ)
    e["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{e.get('PATH', '')}"
    e["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    e["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    e["OPENBLAS_NUM_THREADS"] = "1"
    e["TERM"] = "dumb"
    e.update(extra)
    return e


def run(env_extra):
    proc = subprocess.run([GFORTH, str(HARNESS)], cwd=ROOT, env=env(**env_extra),
                          capture_output=True, text=True, timeout=900)
    return proc.returncode, proc.stdout + proc.stderr


def counts(text):
    """Count case verdicts only.

    The harness also emits non-case informational lines (for example
    "R002E INFO no experimental kernel file"), which are not verdicts.
    """
    out = {"PASS": 0, "FAIL": 0, "SKIP": 0, "INFO": 0}
    for line in text.splitlines():
        for verdict in out:
            if line.startswith(f"R002E {verdict} GEMV ") or line.startswith(f"R002E {verdict} GEMM "):
                out[verdict] += 1
    return out


def case_lines(text, label):
    return [line for line in text.splitlines() if f"label={label} " in line]


class TestHarnessReproduction(unittest.TestCase):
    def test_01_selfcheck_19_of_19_byte_identical(self):
        rc, out = run({"FB_R002P_REF": "bf16.fused2", "FB_R002P_CANDIDATE": "bf16.fused2"})
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("R002E DONE", out)
        self.assertEqual(counts(out), {"PASS": 19, "FAIL": 0, "SKIP": 0, "INFO": 0})
        for line in out.splitlines():
            if line.startswith("R002E PASS "):
                self.assertIn("bytes_differ=0", line)

    def test_02_oracle_incumbent_passes(self):
        rc, out = run({"FB_R002P_REF": "bf16.portable", "FB_R002P_CANDIDATE": "bf16.fused2",
                       "FB_R002P_GATE": "oracle"})
        self.assertEqual(rc, 0, out[-3000:])
        self.assertEqual(counts(out), {"PASS": 19, "FAIL": 0, "SKIP": 0, "INFO": 0})

    def test_03_archived_wrong_candidates_rejected_numerically_and_skipped_at_nw8(self):
        for candidate in ("wrong.bf16.offset", "wrong.bf16.f32acc"):
            with self.subTest(candidate=candidate):
                rc, out = run({"FB_R002P_KERNEL_FILE": str(ARCHIVED_WRONG),
                               "FB_R002P_REF": "bf16.fused2",
                               "FB_R002P_CANDIDATE": candidate})
                self.assertEqual(rc, 0, f"{candidate} crashed: rc={rc}\n{out[-3000:]}")
                tally = counts(out)
                self.assertEqual(tally["SKIP"], 5, "all five nw=8 GEMV cases must be skipped")
                self.assertEqual(tally["FAIL"], 8, "all eight nw=1 GEMV cases must FAIL")
                self.assertIn("R002E DONE", out)
                for line in out.splitlines():
                    if line.startswith("R002E SKIP "):
                        self.assertIn("reason=candidate-not-pool-safe", line)
                # numerical rejection, not a crash: real byte differences at nw=1
                real = [line for line in case_lines(out, "real-attn-q")
                        if line.startswith("R002E FAIL")]
                self.assertTrue(real)
                for line in real:
                    differ = int(re.search(r"bytes_differ=(\d+)", line).group(1))
                    self.assertGreater(differ, 0)

    def test_04_archived_oracle_wrong_rejected(self):
        rc, out = run({"FB_R002P_KERNEL_FILE": str(ARCHIVED_WRONG),
                       "FB_R002P_REF": "bf16.portable",
                       "FB_R002P_CANDIDATE": "wrong.bf16.f32acc",
                       "FB_R002P_GATE": "oracle"})
        self.assertEqual(rc, 0, out[-3000:])
        tally = counts(out)
        self.assertEqual(tally["SKIP"], 5)
        self.assertGreater(tally["FAIL"], 0)
        self.assertIn("R002E DONE", out)

    def test_05_memory_safe_wrong_candidates_rejected_at_both_worker_counts(self):
        expectations = {
            "wrong.bf16.offset": (1.0, 1e-6),        # +1.0 on every row
            "wrong.bf16.f32acc": (0.0, 1e-5),        # binary32 accumulation, tiny but non-zero
        }
        for candidate, (target, tolerance) in expectations.items():
            with self.subTest(candidate=candidate):
                rc, out = run({"FB_R002P_KERNEL_FILE": str(CORRECTED_WRONG),
                               "FB_R002P_REF": "bf16.fused2",
                               "FB_R002P_CANDIDATE": candidate})
                self.assertEqual(rc, 0, out[-3000:])
                tally = counts(out)
                self.assertEqual(tally["SKIP"], 0, "pool-safe kernels must not be skipped")
                self.assertGreater(tally["FAIL"], 0)
                seen_nw = set()
                for line in case_lines(out, "real-attn-q"):
                    if not line.startswith("R002E FAIL"):
                        continue
                    nw = int(re.search(r"nw=(\d+)", line).group(1))
                    maxabs = float(re.search(r"maxabs=(\S+)", line).group(1))
                    seen_nw.add(nw)
                    if candidate == "wrong.bf16.offset":
                        self.assertAlmostEqual(maxabs, target, delta=tolerance)
                    else:
                        self.assertGreater(maxabs, 0.0)
                        self.assertLess(maxabs, tolerance)
                self.assertEqual(seen_nw, {1, 8}, "both worker counts must be exercised")

    def test_06_valid_multworker_experimental_kernel_still_supported(self):
        rc, out = run({"FB_R002P_KERNEL_FILE": str(CORRECTED_WRONG),
                       "FB_R002P_REF": "bf16.fused2",
                       "FB_R002P_CANDIDATE": "good.bf16.reentrant",
                       "FB_R002P_GATE": "oracle"})
        self.assertEqual(rc, 0, out[-3000:])
        self.assertEqual(counts(out), {"PASS": 19, "FAIL": 0, "SKIP": 0, "INFO": 0})
        nw = {int(re.search(r"nw=(\d+)", line).group(1))
              for line in case_lines(out, "real-attn-q")}
        self.assertEqual(nw, {1, 8})

    def test_07_unit_selftest_runs(self):
        rc, out = run({"FB_R002E_UNIT_SELFTEST": "1"})
        self.assertEqual(rc, 0, out[-2000:])
        self.assertIn("R002E UNITS_SELFTEST_BEGIN", out)
        self.assertIn("R002E UNITS_SELFTEST_END", out)
        self.assertIn("bytes=1000000000 us=1000000 gbs=1.", out)

    def test_08_fill_defect_evidence(self):
        text = (EXP / "evidence/fill-defect-probe.log").read_text()
        historical = re.search(r"fill=historical-fill-w-u16-finite.*"
                               r"nonzero_w_after_fill=(\d+)\s+zero_output_rows=(\d+)", text)
        corrected = re.search(r"fill=corrected-r002e-fill-w-u16-finite.*"
                              r"nonzero_w_after_fill=(\d+)\s+zero_output_rows=(\d+)", text)
        self.assertIsNotNone(historical)
        self.assertIsNotNone(corrected)
        self.assertEqual(int(historical.group(1)), 1_051_648)
        self.assertEqual(int(historical.group(2)), 3_069)
        self.assertEqual(int(corrected.group(1)), 4_194_304)
        self.assertEqual(int(corrected.group(2)), 0)

    def test_09_tail_m128_is_finite_with_corrected_inputs(self):
        # The historical fill wrote out of bounds for M < K, which produced
        # non-finite outputs in both archived and fresh runs.
        text = (EXP / "evidence/harness-selfcheck.log").read_text()
        line = [ln for ln in text.splitlines() if "label=tail-M128 " in ln]
        self.assertTrue(line)
        self.assertIn("nan=0", line[0])
        self.assertIn("bytes_differ=0", line[0])


if __name__ == "__main__":
    unittest.main()
