#!/usr/bin/env python3
"""Durable regressions for R003.G.2A strict output-parallel attention vsum.

Milestone 2 (kernel qualification) tests are present now; Milestone 3/4
integration tests are added below as integration lands.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/r003g2a-metal-parallel-vsum"
EV = EXP / "evidence"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
))
ARCH_G4 = ROOT / "experiments/r003f4d-metal-full-attention/forth"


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

    def test_generated_production_module_current(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/assemble_production.py"), "--check"],
            cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK ", proc.stdout)

    def test_cli_vsum_selector_and_diagnostics_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(
            FORTHBRAIN_CONFIG="metal", FORTHBRAIN_STATS="1",
            FORTHBRAIN_MODEL="qwen35-0.8b",
            FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
            FORTHBRAIN_MODELS_DIR=str(MODEL_08B.parent) + "/",
            FORTHBRAIN_WORKERS="8", FORTHBRAIN_BATCH_SIZE="32",
            FORTHBRAIN_CONTEXT="128", FORTHBRAIN_STATE_REUSE="on",
            FORTHBRAIN_GEMM="r002", FORTHBRAIN_ELEM="native",
            FORTHBRAIN_METAL_MODE="grouped", FORTHBRAIN_METAL_WEIGHT_MODE="nocopy",
            FORTHBRAIN_METAL_KERNEL="opt", FORTHBRAIN_METAL_BF16="auto",
            FORTHBRAIN_METAL_BF16_GROUP="1", FORTHBRAIN_METAL_GRAPH="4",
            FORTHBRAIN_METAL_VSUM="incumbent",
        )
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/chat.fs")],
            cwd=str(ROOT), env=env,
            input="/vsum\n/max-tokens 2\nHello\n/vsum optimized\n/max-tokens 2\nHello there\n/quit\n",
            capture_output=True, text=True, check=False, timeout=240)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("vsum: incumbent selector=incumbent", proc.stdout)
        self.assertIn("vsum selected: optimized", proc.stdout)
        self.assertIn("selector optimized, state reset", proc.stdout)
        stats = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("metal:")]
        self.assertGreaterEqual(len(stats), 2, out[-2000:])
        self.assertIn("vsum=incumbent", stats[0])
        self.assertIn("vsum_selector=incumbent", stats[0])
        self.assertRegex(stats[0], r"vsum_inc_calls=[1-9]")
        self.assertIn("vsum=optimized", stats[1])
        self.assertIn("vsum_selector=optimized", stats[1])
        self.assertRegex(stats[1], r"vsum_opt_calls=[1-9]")
        self.assertIn("vsum_fallbacks=0", stats[1])

    def test_default_vsum_selector_is_optimized_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(
            FORTHBRAIN_CONFIG="metal", FORTHBRAIN_STATS="1",
            FORTHBRAIN_MODEL="qwen35-0.8b",
            FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
            FORTHBRAIN_MODELS_DIR=str(MODEL_08B.parent) + "/",
            FORTHBRAIN_WORKERS="8", FORTHBRAIN_BATCH_SIZE="32",
            FORTHBRAIN_CONTEXT="128", FORTHBRAIN_STATE_REUSE="on",
            FORTHBRAIN_GEMM="r002", FORTHBRAIN_ELEM="native",
            FORTHBRAIN_METAL_MODE="grouped", FORTHBRAIN_METAL_WEIGHT_MODE="nocopy",
            FORTHBRAIN_METAL_KERNEL="opt", FORTHBRAIN_METAL_BF16="auto",
            FORTHBRAIN_METAL_BF16_GROUP="1", FORTHBRAIN_METAL_GRAPH="4",
        )
        env.pop("FORTHBRAIN_METAL_VSUM", None)
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/chat.fs")],
            cwd=str(ROOT), env=env,
            input="/vsum\n/max-tokens 1\nHi\n/quit\n",
            capture_output=True, text=True, check=False, timeout=240)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("vsum: optimized selector=optimized", proc.stdout)
        stats = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("metal:")]
        self.assertTrue(stats, out[-2000:])
        self.assertIn("vsum=optimized", stats[0])
        self.assertIn("vsum_selector=optimized", stats[0])
        self.assertRegex(stats[0], r"vsum_opt_calls=[1-9]")
        self.assertIn("vsum_inc_calls=0", stats[0])
        self.assertIn("vsum_fallbacks=0", stats[0])

    def test_selector_whole_model_parity_state_and_switch_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(G4_MODEL=str(MODEL_08B), G4_WORKERS="8", G4_IS27B="0")
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph4-vsum-selectors.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=600)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("VSUM_SEL_DONE", proc.stdout)
        cases = [ln for ln in proc.stdout.splitlines() if ln.startswith("CASE ")]
        self.assertEqual(len(cases), 7, out[-2000:])
        for ln in cases:
            self.assertIn("diffs=0", ln)
            self.assertIn("nonfin=0", ln)
            self.assertIn("tok_diffs=0", ln)
            self.assertIn("ngen_eq=1", ln)
        uses = [ln for ln in proc.stdout.splitlines() if ln.startswith("VSUM_USE ")]
        self.assertEqual(len(uses), 7, out[-2000:])
        for ln in uses:
            vals = dict(tok.split("=", 1) for tok in ln.split()[2:] if "=" in tok)
            self.assertGreater(int(vals["ref_inc_calls"]), 0, ln)
            self.assertEqual(int(vals["ref_opt_calls"]), 0, ln)
            self.assertGreater(int(vals["tst_opt_calls"]), 0, ln)
            self.assertEqual(int(vals["tst_inc_calls"]), 0, ln)
            self.assertEqual(int(vals["tst_fallbacks"]), 0, ln)
        st = [ln for ln in proc.stdout.splitlines() if ln.startswith("STATE_SELECTORS ")]
        self.assertEqual(len(st), 1, out[-2000:])
        for key in ("conv_diffs=0", "rec_diffs=0", "kv_diffs=0",
                    "logit_diffs=0", "tok_diffs=0"):
            self.assertIn(key, st[0])
        sw = [ln for ln in proc.stdout.splitlines() if ln.startswith("SWITCH_INC ")]
        ratio = dict(tok.split("=", 1) for tok in sw[0].split()[1:] if "=" in tok)
        self.assertNotEqual(ratio["valid_before"], "0")
        self.assertEqual(ratio["valid_after"], "0")
        self.assertEqual(ratio["reused"], "0")
        self.assertNotEqual(ratio["full_replay"], "0")
        self.assertEqual(ratio["reason"], "state-invalidated")
        swd = [ln for ln in proc.stdout.splitlines() if ln.startswith("SWITCH_INC_DIFF ")]
        self.assertIn("diffs=0", swd[0])
        self.assertIn("tok_diffs=0", swd[0])
        self.assertIn("VSUM_SEL_CLOSED_BUFS=0  LIVE_GRPS=0  DEPTH=0  FDEPTH=0", proc.stdout)

    def test_interventions_set_add_mul_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(G4_MODEL=str(MODEL_08B), G4_WORKERS="8")
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-vsum-interventions.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=240)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("INT_DONE", proc.stdout)
        obs = [ln for ln in proc.stdout.splitlines() if "INT_OBS" in ln]
        self.assertTrue(obs and "logit_diffs=0" in obs[0])
        ops = [ln for ln in proc.stdout.splitlines() if "INT_OP" in ln]
        self.assertEqual(len(ops), 3, out[-2000:])
        for name in ("mul", "add", "set"):
            self.assertTrue(any(f"name={name}" in ln for ln in ops), out[-2000:])
        for ln in ops:
            fields = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
            self.assertGreater(int(fields["effect_diffs"]), 0, ln)
            self.assertEqual(int(fields["restore_diffs"]), 0, ln)
        self.assertIn("INT_LIVE_BUFS_CLOSED=0 INT_LIVE_GRPS_CLOSED=0 INT_DEPTH=0 INT_FDEPTH=0",
                      proc.stdout)

    def test_faults_and_cancellation_recovery_optimized_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(G4_MODEL=str(MODEL_08B), G4_WORKERS="8",
                        FORTHBRAIN_METAL_VSUM="optimized")
        proc = subprocess.run(
            [GFORTH, str(ARCH_G4 / "qualify-graph4-faults.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=300)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("GF4_DONE", proc.stdout)
        for key in ("FAULT_DL", "FAULT_UP", "FAULT_MID", "CANCEL_PREFILL", "FAULT_ALLOC"):
            self.assertIn(f"{key} caught=-1", proc.stdout)
        self.assertIn("UPLOAD_OK caught=0 upload_attempts=1", proc.stdout)
        for key in ("FAULT_DL_RECOVER_DIFFS", "FAULT_UP_RECOVER_DIFFS",
                    "MID_FAULT_RESET_DIFFS", "CANCEL_DECODE_RESET_DIFFS",
                    "CANCEL_PREFILL_RESET_DIFFS", "ALLOC_FAULT_RESET_DIFFS"):
            self.assertIn(f"{key}=0", proc.stdout)
        self.assertIn("CANCEL_DECODE ngen=2", proc.stdout)
        self.assertIn("UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0",
                      proc.stdout)

    def test_taps_and_custom_bindings_optimized_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(G4_MODEL=str(MODEL_08B), G4_WORKERS="8",
                        FORTHBRAIN_METAL_VSUM="optimized")
        proc = subprocess.run(
            [GFORTH, str(ARCH_G4 / "qualify-graph4-taps-custom.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=300)
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out[-2000:])
        self.assertIn("GC_DONE", proc.stdout)
        self.assertIn("TAP_OBS name=attn_gated tap=16 nelem=2048 expected=2048 logit_diffs=0",
                      proc.stdout)
        self.assertIn("TAP_INT name=attn_gated tap=16", proc.stdout)
        self.assertIn("restore_diffs=0", proc.stdout)
        for line in proc.stdout.splitlines():
            if line.startswith(("CUSTOM_ATTN", "CUSTOM_SIGMOID",
                                "CUSTOM_RMSNORM", "CUSTOM_GATE_HOOK")):
                self.assertIn("logit_diffs=0", line)
                m = re.search(r"hits=(\d+)", line)
                self.assertIsNotNone(m, line)
                self.assertGreater(int(m.group(1)), 0, line)
        self.assertIn("GC_LIVE_BUFS_CLOSED=0 GC_LIVE_GRPS_CLOSED=0 GC_DEPTH=0 GC_FDEPTH=0",
                      proc.stdout)

    def test_structured_whole_model_evidence(self):
        d = json.loads((EV / "whole-model-qualification.json").read_text())
        self.assertTrue(d["all_ok"])
        self.assertTrue(d["no_owned_remain"])
        for tag in ("08b", "27b"):
            for kind in ("graph4_model", "selectors", "taps", "faults", "interventions"):
                key = f"{kind}-{tag}-optimized"
                self.assertIn(key, d["results"])
                self.assertTrue(d["results"][key]["ok"], key)

    def test_isolated_benchmark_evidence(self):
        d = json.loads((EV / "isolated-vsum-bench.json").read_text())
        self.assertTrue(d["summary"]["all_ok"])
        for tag in ("27b", "08b"):
            bm = d["summary"]["by_model"][tag]
            self.assertTrue(bm["all_bit_differences_zero"])
            self.assertGreater(bm["max_speedup"], 1.0)
            self.assertGreater(len(bm["decode_speedups"]), 0)
            self.assertGreater(len(bm["batch_speedups"]), 0)

    def test_whole_engine_bench_evidence_and_primary_gain(self):
        d = json.loads((EV / "whole-engine-bench.json").read_text())
        self.assertTrue(d["all_ok"])
        self.assertTrue(d["no_owned_remain"])
        s = d["summary"]
        for wl in ("w3_short", "card185", "long512", "long1200"):
            for eng in ("metal_g4_inc", "metal_g4_opt"):
                k = f"27b/{wl}/{eng}"
                self.assertIn(k, s)
                self.assertEqual(s[k]["runs"], 3, k)
            self.assertIn(f"27b/{wl}/metal_g4_opt", s)
            key = f"27b/{wl}"
            self.assertTrue(d["token_agreement"][key]["match"], key)
        for wl in ("w3_short", "card185", "long512"):
            for eng in ("cpu_r002", "metal_g2", "metal_g3"):
                self.assertIn(f"27b/{wl}/{eng}", s)
        for wl in ("w3_short", "card185", "long512"):
            for eng in ("cpu_r002", "metal_g2", "metal_g3",
                        "metal_g4_inc", "metal_g4_opt"):
                self.assertIn(f"08b/{wl}/{eng}", s)
            self.assertTrue(d["token_agreement"][f"08b/{wl}"]["match"])
        for r in d["runs"]:
            self.assertTrue(r["ok"], r["log_file"])
            if r["engine"].startswith("metal_g4_"):
                want = "incumbent" if r["engine"].endswith("inc") else "optimized"
                self.assertEqual(r["measured"]["vsum_kernel"], want)
                self.assertEqual(r["measured"]["vsum_selector"], want)
                self.assertEqual(r["measured"]["vsum_fallbacks"], 0)
                self.assertEqual(r["measured"]["kv_upload_b"], 0)
                self.assertEqual(r["measured"]["kv_download_b"], 0)
                if r["model"] == "27b":
                    self.assertEqual(r["waits_per_forward"], 1.0)
                    self.assertEqual(r["measured"]["attn_fallbacks"], 0)
        # Primary production performance gate: graph=4 optimized must improve
        # median committed decode throughput at card185 and long512 without a
        # prefill regression beyond measurement noise.
        for wl in ("card185", "long512"):
            inc = s[f"27b/{wl}/metal_g4_inc"]["decode_tps"]["median"]
            opt = s[f"27b/{wl}/metal_g4_opt"]["decode_tps"]["median"]
            self.assertGreater(opt, inc, f"{wl}: {inc} -> {opt}")
            pinc = s[f"27b/{wl}/metal_g4_inc"]["prefill_tps"]["median"]
            popt = s[f"27b/{wl}/metal_g4_opt"]["prefill_tps"]["median"]
            self.assertGreater(popt, 0.9 * pinc, f"{wl} prefill {pinc} -> {popt}")

    def test_performance_analysis_evidence(self):
        d = json.loads((EV / "performance-analysis.json").read_text())
        self.assertTrue(d["whole_engine"]["all_runs_ok"])
        for wl in ("w3_short", "card185", "long512", "long1200"):
            self.assertIn(f"27b/{wl}", d["whole_engine"]["primary"])
            self.assertIn(f"27b/{wl}", d["predictions"])
            p = d["predictions"][f"27b/{wl}"]
            self.assertIsNotNone(p["predicted_decode_speedup_ratio"])
            self.assertIsNotNone(p["observed_decode_speedup_ratio"])
        self.assertGreater(d["r003g1_amdahl_547_diagnostic_bound"]["bound"], 1.0)
        self.assertGreater(d["isolated"]["archived_diagnostic_speedup_23b"], 20.0)

    def test_profile_and_categories_evidence(self):
        pd = json.loads((EV / "profile" / "profiles.json").read_text())
        self.assertTrue(pd["all_ok"])
        self.assertTrue(pd["no_owned_remain"])
        for name in ("27b-g4-opt-card185-full", "27b-g4-inc-card185-full",
                     "27b-g4-opt-long512-full", "27b-g4-inc-long512-full"):
            self.assertIn(name, pd["cases"])
            self.assertTrue(pd["cases"][name]["ok"], name)
        opt_kp = pd["cases"]["27b-g4-opt-card185-full"]["kprof"]
        inc_kp = pd["cases"]["27b-g4-inc-card185-full"]["kprof"]
        self.assertIn("r4d_attn_vsum_f32_exact_perdim", opt_kp)
        self.assertNotIn("r4d_attn_vsum_f32_exact", opt_kp)
        self.assertIn("r4d_attn_vsum_f32_exact", inc_kp)
        cd = json.loads((EV / "profile-categories.json").read_text())
        self.assertTrue(cd["all_ok"])
        for sel in ("incumbent", "optimized"):
            self.assertIn(f"27b/card185/{sel}", cd["cases"])
        ri = {r["key"]: r for r in cd["cases"]["27b/card185/incumbent"]["decode"]["rows"]}
        ro = {r["key"]: r for r in cd["cases"]["27b/card185/optimized"]["decode"]["rows"]}
        self.assertLess(ro["attention_value_accum"]["gpu_ms_estimate"],
                        ri["attention_value_accum"]["gpu_ms_estimate"])
        self.assertGreater(cd["cases"]["27b/card185/optimized"]["decode"]["measured_gpu_active_ms"], 0)

    def test_archive_integrity_and_charts(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/verify_archive_integrity.py")],
            cwd=str(ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        ai = json.loads((EV / "archive-integrity.json").read_text())
        self.assertTrue(ai["ok"])
        import xml.etree.ElementTree as ET
        for name in ("chart-a-attention-value-accumulation",
                     "chart-b-whole-engine-progress",
                     "chart-c-remaining-bottlenecks"):
            svg = EV / f"{name}.svg"
            png = EV / f"{name}.png"
            self.assertTrue(svg.exists(), svg)
            self.assertTrue(png.exists(), png)
            ET.parse(svg)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
