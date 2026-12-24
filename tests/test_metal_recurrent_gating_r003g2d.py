"""R003.G.2D — durable focused regressions for the strict Metal recurrent
gating/decay/sigmoid optimization (TS certified gate/decay, libm exp/log
ports, tightened sigmoid certificate) and its production integration.

Covers: generated source freshness, reduced strict kernel qualification with
negative controls/canaries/fallbacks, negative-control detection classes,
archived incumbent defect records, selector policy and diagnostics wiring,
CPU-only startup without Metal, and 0.8B whole-model compatibility (complete
logits, persistent recurrent/conv/KV state, selector switch, incremental and
edited replay, taps/custom bindings, interventions, faults/cancellation).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/r003g2d-metal-recurrent-gating-optimization"
TMP = ROOT / "build/tmp/r003g2d"
ENV = dict(os.environ)
ENV.update({"TMPDIR": str(TMP), "XDG_CACHE_HOME": str(ROOT / "build/cache"),
            "FORTHBRAIN_LIBDIR": str(ROOT / "build")})
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


def run(cmd, timeout=1800, env=None):
    TMP.mkdir(parents=True, exist_ok=True)
    return subprocess.run(cmd, cwd=str(ROOT), env=env or ENV,
                          capture_output=True, text=True, timeout=timeout)


class TestMetalRecurrentGatingR003G2D(unittest.TestCase):
    def test_generated_sources_current(self):
        for tool in ("gen_tables.py", "extract_log_constants.py",
                     "assemble_kernels.py", "assemble_production.py"):
            p = run([sys.executable, str(EXP / "tools" / tool), "--check"])
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("OK", p.stdout)
        # driver generator is deterministic
        before = {n: (EXP / "forth" / n).read_text() for n in
                  ("qualify-rec-kernel-selectors.fs", "bench-driver-rec.fs",
                   "bench-paired-driver-rec.fs")}
        p = run([sys.executable, str(EXP / "tools/make_drivers.py")])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        after = {n: (EXP / "forth" / n).read_text() for n in before}
        self.assertEqual(before, after)

    def test_kernel_qualification_reduced_and_negative_controls(self):
        out = TMP / "test-kernel-qualification.json"
        p = run([sys.executable, str(EXP / "tools/run_kernel_qualification.py"),
                 "--tiny", "--out", str(out)])
        self.assertEqual(p.returncode, 0, p.stdout[-3000:] + p.stderr[-3000:])
        doc = json.loads(out.read_text())
        s = doc["totals"]
        self.assertTrue(doc["pass"])
        for key in ("opt_gate_g_diffs", "opt_gate_decay_diffs", "exact_gate_g_diffs",
                    "exact_gate_decay_diffs", "sigmoid_opt_diffs", "sigmoid_exact_diffs",
                    "decay_from_g_diffs", "canary_violations", "repeatability_failures"):
            self.assertEqual(s[key], 0, key)
        self.assertEqual(s["negative_controls_detected"], s["negative_controls_total"])
        self.assertEqual(s["negative_controls_total"], 7)
        names = {n["name"] for n in doc["negative_controls"]}
        self.assertIn("nc1_unsound_certification", names)
        self.assertIn("nc2_wrong_exp_rounding", names)
        self.assertIn("nc3_lost_subnormal", names)
        self.assertIn("nc4_wrong_saturation", names)
        self.assertIn("nc5_signed_zero", names)
        self.assertIn("nc6_wrong_indexing", names)
        self.assertIn("nc7_oob_write", names)
        oob = next(n for n in doc["negative_controls"] if n["name"] == "nc7_oob_write")
        self.assertTrue(oob["canary_violation"])
        # preserved archived-incumbent defect record on finite inputs
        ok, ok2 = doc["offsets_canaries"], doc["archived_incumbent_defect"]
        self.assertTrue(ok["gate_opt_canaries_ok"] and ok["gate_exact_canaries_ok"])
        self.assertTrue(ok["sigmoid_opt_canaries_ok"] and ok["sigmoid_exact_canaries_ok"])
        self.assertGreater(ok2["wide_boundary"]["g_word_diffs"] + ok2["wide_boundary"]["decay_word_diffs"], 0)

    def test_selector_policy_and_diagnostics_wiring(self):
        backend = (EXP / "forth/metal-backend-recgating.fs").read_text()
        for frag in ('s" FORTHBRAIN_METAL_REC_KERNEL"',
                     "0 constant MT-RECK-INC", "1 constant MT-RECK-OPT",
                     "Variable mt-rec-kernel-id MT-RECK-OPT mt-rec-kernel-id !",
                     ': metal-rec-kernel$', ': metal-use-rec-inc', ': metal-use-rec-opt',
                     ': mt-rec-stats-refresh', 's" ssm_gate_decay_f32_opt"',
                     's" ssm_sigmoid_f32_opt"', ': gx-rec-ssm-gate-decay-opt',
                     ': gx-rec-ssm-sigmoid-opt', "6 gx-params 16",
                     "mt-rec-stats 16 gx-rec-ssm-sigmoid-opt"):
            self.assertIn(frag, backend)
        g4 = (EXP / "forth/metal-full-attention-recgating.fs").read_text()
        self.assertIn("experiments/r003g2d-metal-recurrent-gating-optimization/metal/kernels.metal", g4)
        fb = (ROOT / "forthbrain.fs").read_text()
        self.assertIn("metal-backend-recgating.fs", fb)
        self.assertIn("metal-full-attention-recgating.fs", fb)
        self.assertIn(": fb-gpu-rec-kernel$", fb)
        self.assertIn("fb-last-gpu-rec-gate-fallback", fb)
        cli = (ROOT / "tools/cli/cli.fs").read_text()
        self.assertIn("rec_kernel=", cli)
        self.assertIn("rec_gate_req_fallback=", cli)
        api = (ROOT / "tools/server/api.fs").read_text()
        self.assertIn("metal_rec_kernel", api)
        self.assertIn("gpu_rec_gate_req_fallback", api)
        mk = (ROOT / "Makefile").read_text()
        self.assertIn("METAL_REC_KERNEL ?= opt", mk)
        self.assertIn("FORTHBRAIN_METAL_REC_KERNEL", mk)
        shader = (EXP / "metal/r003g2d-gate-kernels.metal").read_text()
        self.assertIn("ssm_gate_decay_f32_opt", shader)
        self.assertIn("ssm_gate_decay_f32_exact", shader)
        self.assertIn("ssm_sigmoid_f32_opt", shader)
        self.assertIn("r4d_libm_exp_bits", shader)
        self.assertIn("r2d_libm_log_bits", shader)
        self.assertIn("kernel void ssm_gate_decay_f32_exact_archived", (EXP / "metal/kernels.metal").read_text())

    def test_cpu_only_startup_without_metal_dylib(self):
        script = ('require forthbrain.fs\n'
                  '." CPU_ONLY_R003G2D_OK " fb-gpu-rec-kernel$ type cr bye\n')
        env = dict(ENV)
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build/nonexistent-libdir")
        p = run([GFORTH, "-e", script], env=env, timeout=180)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("CPU_ONLY_R003G2D_OK", p.stdout)

    def _whole_model(self, tag, drivers):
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
        self.assertTrue(p["cases_ok"] and p["uses_ok"] and p["state_ok"] and p["switch_ok"]
                        and p["inc_ok"] and p["edit_ok"] and p["cleanup_ok"])
        st = p["state"]
        self.assertEqual(st.get("conv_diffs"), 0)
        self.assertEqual(st.get("rec_diffs"), 0)
        self.assertEqual(st.get("kv_diffs"), 0)
        tot = sum(u.get("req_total", 0) for u in p["rec_use"])
        fb = sum(u.get("req_fallback", 0) for u in p["rec_use"])
        self.assertLessEqual(fb, max(1, int(tot * 1e-4)))
        self.assertTrue(all(u.get("tst_a7fb", 0) == u.get("req_fallback", 0) for u in p["rec_use"]))

    @unittest.skipUnless(os.environ.get("FORTHBRAIN_R003G2D_TEST_27B") == "1",
                         "27B whole-model selectors require the 31.5 GB model (opt-in)")
    def test_whole_model_27b_selectors_state_and_switch(self):
        doc = self._whole_model("27b", ["selectors"])
        p = doc["results"]["selectors-27b"]["parsed"]
        self.assertTrue(p["ok"], p)


if __name__ == "__main__":
    unittest.main()
