"""R003.G.2C — durable focused regressions for the strict BF16 Metal projection
cascade (`bf16_a7_strict_dd_cert_s8_v4`) and its production integration.

Covers: strict candidate correctness (vs native CPU incumbent, Metal incumbent
and independent reference), certification-boundary / tree-order / lane-order
fixtures, FTZ and signed-zero behaviour, exact fallback, negative controls,
kernel selection policy and diagnostics wiring, graph=2/graph=4 compatibility,
persistent-state and incremental-reuse equality, taps/custom bindings,
interventions and fault/cancellation recovery (0.8B whole-model drivers).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization"
TMP = ROOT / "build/tmp/r003g2c"
ENV = dict(os.environ)
ENV.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build")})


def run(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    TMP.mkdir(parents=True, exist_ok=True)
    return subprocess.run(cmd, cwd=str(ROOT), env=ENV, capture_output=True, text=True, timeout=timeout)


class TestMetalBf16ProjectionR003G2C(unittest.TestCase):
    def test_generated_sources_current(self):
        for tool in ("assemble_kernels.py", "assemble_production.py"):
            p = run([sys.executable, str(EXP / "tools" / tool), "--check"])
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("OK", p.stdout)

    def test_kernel_qualification_reduced(self):
        out = TMP / "test-kernel-qualification.json"
        p = run([sys.executable, str(EXP / "tools/run_kernel_qualification.py"),
                 "--tiny", "--out", str(out)])
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        s = json.loads(out.read_text())["summary"]
        self.assertTrue(s["pass"])
        for key in ("a7_finite_bit_diffs_vs_cpu", "a7_all_bit_diffs_vs_cpu_including_nan_payloads",
                    "a7_bit_diffs_vs_python_ref", "a7_vs_metal_incumbent_bit_diffs",
                    "a8b2_vs_a7_bit_diffs", "a9_vs_a7_bit_diffs", "nonfinite_class_diffs_vs_cpu",
                    "canary_violations", "repeat_mismatches", "counter_diag_mismatches"):
            self.assertEqual(s[key], 0, key)
        self.assertTrue(s["negative_controls_all_detected"])
        self.assertEqual({n["variant"] for n in s["negative_controls"]},
                         {"nc1_fp32_accumulate", "nc2_unsound_certification", "nc3_lost_subnormals",
                          "nc4_wrong_rounding_order", "nc5_signed_zero", "nc6_out_of_bounds_write"})
        names = {n["variant"]: n for n in s["negative_controls"]}
        self.assertIn("rounding_boundary", names["nc2_unsound_certification"]["detections_by_class"])
        self.assertIn("subnormal", names["nc3_lost_subnormals"]["detections_by_class"])
        self.assertIn("lane_order", names["nc4_wrong_rounding_order"]["detections_by_class"])
        self.assertIn("signed_zero", names["nc5_signed_zero"]["detections_by_class"])

    def test_selector_policy_and_diagnostics_wiring(self):
        backend = (EXP / "forth/metal-backend-bf16opt.fs").read_text()
        for frag in ('s" FORTHBRAIN_METAL_BF16_KERNEL"', "1 constant MT-BF16K-A7",
                     "2 constant MT-BF16K-A7ALL", ": mt-bf16-a7-wanted?", "M 2048 <= if true exit then",
                     "B 1 <> if true exit then", "ping bf16_a7_strict_dd_cert_s8_v4",
                     "4 mt-bf16-nbuf !", ": metal-use-bf16-a7", "gx-sync else drop then then",
                     ": mt-gx-rec-bf16-proj-a7", "mlp-b @ M K mt-gx-rec-bf16-proj-a7"):
            self.assertIn(frag, backend)
        g4 = (EXP / "forth/metal-full-attention-bf16opt.fs").read_text()
        self.assertIn("g4-rec-bf16-proj-a7", g4)
        fb = (ROOT / "forthbrain.fs").read_text()
        self.assertIn("metal-backend-bf16opt.fs", fb)
        self.assertIn(": fb-gpu-bf16-kernel$", fb)
        self.assertIn("mt-req-bf16-l3-rows", fb)
        self.assertIn("bf16_kernel=", (ROOT / "tools/cli/cli.fs").read_text())
        api = (ROOT / "tools/server/api.fs").read_text()
        self.assertIn("metal_bf16_kernel", api)
        self.assertIn("gpu_bf16_l3_rows", api)

    def _whole_model(self, tag: str, drivers: list[str]):
        outdir = TMP / f"test-whole-model-{tag}"
        p = run([sys.executable, str(EXP / "tools/run_whole_model_qualification.py"),
                 "--models", tag, "--only", *drivers, "--outdir", str(outdir)], timeout=5400)
        doc = json.loads((outdir / "whole-model-qualification.json").read_text())
        self.assertTrue(doc["all_ok"], p.stdout[-3000:] + p.stderr[-2000:])
        return doc

    def test_whole_model_08b_compatibility(self):
        doc = self._whole_model("08b", ["selectors", "graph2_cpu", "graph4_model", "taps",
                                        "faults", "interventions"])
        p = doc["results"]["selectors-08b"]["parsed"]
        self.assertTrue(p["cases_ok"] and p["state_ok"] and p["switch_ok"] and p["inc_ok"] and p["edit_ok"])
        self.assertTrue(p["cleanup_ok"])

    @unittest.skipUnless(os.environ.get("FORTHBRAIN_R003G2C_TEST_27B") == "1",
                         "27B whole-model selectors require the 31.5 GB model (opt-in)")
    def test_whole_model_27b_selectors_state_and_switch(self):
        doc = self._whole_model("27b", ["selectors"])
        p = doc["results"]["selectors-27b"]["parsed"]
        self.assertTrue(p["uses_ok"])
        self.assertEqual(p["expect_a7"]["ok"], p["expect_a7"]["n"])


if __name__ == "__main__":
    unittest.main()
