#!/usr/bin/env python3
"""Durable regressions for R003.G.2A strict output-parallel attention vsum.

Milestone 2 (kernel qualification) tests are present now; Milestone 3/4
integration tests are added below as integration lands.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/r003g2a-metal-parallel-vsum"
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


class TestMetalParallelVsumR003G2A(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(ROOT / "build/tmp/r003g2a"),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        })
        env.update(extra)
        return env

    def test_shader_assembly_and_archive_sources_unchanged(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/assemble_kernels.py"), "--check"],
            cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK ", proc.stdout)
        base = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"
        self.assertTrue(base.exists())

    def test_structured_qualification_evidence(self):
        d = json.loads((EV / "vsum-qualification.json").read_text())
        self.assertTrue(d["all_ok"])
        s = d["summary"]
        self.assertEqual(s["total_bit_differences"], 0)
        self.assertEqual(s["total_guard_violations"], 0)
        self.assertTrue(s["repeatability_all_identical"])
        self.assertTrue(s["negative_controls_detected"])
        self.assertGreaterEqual(s["detailed_cases"], 60)
        self.assertGreaterEqual(s["sequential_decode_steps"], 40)
        cats = s["by_category"]
        for cat in ("real_shape_contexts", "exceptional_values", "batched_causal",
                    "head_dims_tails", "gqa_mappings", "strides_offsets",
                    "context_isolation", "sequential_decode"):
            self.assertIn(cat, cats)
            self.assertEqual(cats[cat]["diffs"], 0, cat)
            self.assertEqual(cats[cat]["guards"], 0, cat)
        neg = d["negative_controls"]
        self.assertTrue(neg["all_detected"])
        self.assertEqual(len(neg["cases"]), 6)
        for c in neg["cases"]:
            self.assertTrue(c["detected"], c["name"])
        lens = {c["shape"]["L_max"] for c in d["cases"]
                if c.get("category") == "real_shape_contexts"}
        for required in (1, 2, 31, 32, 33, 55, 166, 547, 1352):
            self.assertIn(required, lens)
        self.assertTrue(any(x > 1352 for x in lens))

    def test_forth_stack_balance_and_resource_cleanup(self):
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-vsum-kernel.fs")],
            cwd=str(ROOT), env=self._env(), capture_output=True, text=True,
            check=False, timeout=180)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn(
            "VQ_FORTH_PASS diffs=0 repeat_opt_diffs=0 repeat_inc_diffs=0 "
            "depth_delta=0 fdepth_delta=0 live_bufs=0 live_grps=0",
            proc.stdout,
        )

    def test_quick_kernel_qualification_runs(self):
        outpath = ROOT / "build/tmp/r003g2a/test-quick-qual.json"
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/run_vsum_qualification.py"),
             "--quick", "--out", str(outpath)],
            cwd=str(ROOT), env=self._env(), capture_output=True, text=True,
            check=False, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stdout[-2000:] + proc.stderr[-2000:])
        self.assertIn("VSUM_QUALIFICATION all_ok=True", proc.stdout)
        self.assertIn("NEGATIVE_CONTROLS all_detected=True", proc.stdout)
        d = json.loads(outpath.read_text())
        self.assertTrue(d["all_ok"])
        self.assertEqual(d["summary"]["total_bit_differences"], 0)
        self.assertEqual(d["summary"]["total_guard_violations"], 0)


if __name__ == "__main__":
    unittest.main()
