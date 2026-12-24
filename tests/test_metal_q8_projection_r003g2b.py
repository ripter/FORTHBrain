#!/usr/bin/env python3
"""Durable regression tests for R003.G.2B strict Q8_0 projection optimization."""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "r003g2b-metal-q8-projection-optimization"
EV = EXP / "evidence"
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
))
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


class TestMetalQ8ProjectionR003G2B(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env.update({
            "TMPDIR": str(ROOT / "build/tmp/r003g2b"),
            "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        })
        env.update(extra)
        return env

    def test_shader_and_generated_modules_check(self):
        for tool, args in ((EXP / "tools/assemble_kernels.py", ["--check"]),
                           (EXP / "tools/assemble_production.py", ["--check"])):
            proc = subprocess.run([sys.executable, str(tool), *args], cwd=str(ROOT),
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("OK ", proc.stdout)

    def test_kernel_qualification_evidence(self):
        d = json.loads((EV / "q8-kernel-qualification.json").read_text())
        s = d["summary"]
        self.assertTrue(d["all_ok"])
        self.assertTrue(s["strict_contract_pass"])
        self.assertEqual(s["candidate_vs_b1_bit_differences"], 0)
        self.assertEqual(s["candidate_vs_native_cpu_finite_pattern_bit_differences"], 0)
        self.assertEqual(s["candidate_vs_python_binary32_ref_bit_differences"], 0)
        self.assertEqual(s["guard_failures"], 0)
        self.assertEqual(s["repeatability_failures"], 0)
        self.assertTrue(s["negative_controls_detected"])
        self.assertGreaterEqual(s["negative_controls"], 6)
        self.assertGreaterEqual(s["kernel_case_checks"], 300)
        for r in d["results"]["negative_controls"]:
            self.assertTrue(r["detected"], r)

    def test_forth_selector_units(self):
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-q8opt-units.fs")],
            cwd=str(ROOT), env=self._env(), capture_output=True, text=True,
            check=False, timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("PASS qualify-q8opt-units live_bufs=0 live_grps=0 depth=0 fdepth=0", out)
        self.assertIn("UNITS_SELECTED=q8opt", out)

    def test_cpu_only_startup_without_metal(self):
        script = (
            "require forthbrain.fs\n"
            "fb-gpu-graph-mode$ type cr\n"
            "fb-gpu-q8-decode$ type cr\n"
            '." CPU_ONLY_R003G2B_OK" cr bye\n'
        )
        proc = subprocess.run(
            [GFORTH, "-e", script], cwd=str(ROOT),
            env=self._env(FORTHBRAIN_LIBDIR=str(ROOT / "build/nonexistent-libdir")),
            capture_output=True, text=True, check=False,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("CPU_ONLY_R003G2B_OK", out)
        self.assertIn("none", proc.stdout)

    def test_whole_model_qualification_evidence(self):
        d = json.loads((EV / "whole-model/whole-model-qualification.json").read_text())
        self.assertTrue(d["all_ok"])
        self.assertEqual(len(d["results"]), 12)
        for k, v in d["results"].items():
            self.assertTrue(v["ok"], k)
        for tag in ("08b", "27b"):
            sel = d["results"][f"selectors-{tag}"]["parsed"]
            self.assertTrue(sel["ok"])
            self.assertTrue(sel["uses_ok"])
            self.assertTrue(sel["state_ok"])
            self.assertTrue(sel["switch_ok"])
            self.assertTrue(sel["inc_ok"] and sel["edit_ok"])
            for c in sel["cases"]:
                self.assertEqual(c["diffs"], 0, (tag, c))
                self.assertEqual(c["tok_diffs"], 0, (tag, c))
            g2 = d["results"][f"graph2_cpu-{tag}"]["parsed"]
            self.assertTrue(g2["ok"])
            for c in g2["cases"]:
                self.assertEqual(c["diffs"], 0, (tag, c))
                self.assertEqual(c["tok_diffs"], 0, (tag, c))

    def test_archive_integrity_evidence(self):
        d = json.loads((EV / "archive-integrity.json").read_text())
        self.assertTrue(d["ok"])
        self.assertEqual(d["changed"], [])
        self.assertEqual(d["missing"], [])

    def test_cli_q8opt_and_opt_diagnostics_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        base = dict(
            FORTHBRAIN_CONFIG="metal", FORTHBRAIN_STATS="1",
            FORTHBRAIN_MODEL="qwen35-0.8b",
            FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
            FORTHBRAIN_MODELS_DIR=str(MODEL_08B.parent) + "/",
            FORTHBRAIN_WORKERS="8", FORTHBRAIN_BATCH_SIZE="32",
            FORTHBRAIN_CONTEXT="128", FORTHBRAIN_STATE_REUSE="on",
            FORTHBRAIN_GEMM="r002", FORTHBRAIN_ELEM="native",
            FORTHBRAIN_METAL_MODE="grouped", FORTHBRAIN_METAL_WEIGHT_MODE="nocopy",
            FORTHBRAIN_METAL_BF16="auto", FORTHBRAIN_METAL_BF16_GROUP="1",
            FORTHBRAIN_METAL_GRAPH="2",
        )
        env_q8 = self._env(**base, FORTHBRAIN_METAL_KERNEL="q8opt")
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/chat.fs")],
            cwd=str(ROOT), env=env_q8,
            input="/max-tokens 2\nHello\n/stats\n/quit\n",
            capture_output=True, text=True, check=False, timeout=240)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("kernel=q8opt", proc.stdout)
        self.assertIn("q8_decode=s32_r1_u16", proc.stdout)
        stats = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("metal:")]
        self.assertTrue(stats, out[-2000:])
        self.assertIn("kernel=q8opt", stats[-1])
        self.assertIn("q8_decode=s32_r1_u16", stats[-1])
        self.assertIn("q8_fallbacks=0", stats[-1])
        self.assertRegex(stats[-1], r"q8_decode_calls=[1-9]")
        env_opt = self._env(**base, FORTHBRAIN_METAL_KERNEL="opt")
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/chat.fs")],
            cwd=str(ROOT), env=env_opt,
            input="/max-tokens 2\nHello\n/stats\n/quit\n",
            capture_output=True, text=True, check=False, timeout=240)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        stats = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("metal:")]
        self.assertTrue(stats, out[-2000:])
        self.assertIn("kernel=opt", stats[-1])
        self.assertIn("q8_decode=incumbent-opt-dispatch", stats[-1])
        self.assertIn("q8_decode_calls=0", stats[-1])
        self.assertIn("q8_fallbacks=0", stats[-1])


if __name__ == "__main__":
    unittest.main()
