#!/usr/bin/env python3
"""R003.G.1 focused regression tests for profiling tools and evidence."""
from __future__ import annotations

import json
import math
import struct
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/r003g1-metal-performance-characterization"
EV = EXP / "evidence"


class R003G1Tests(unittest.TestCase):
    def test_deliverables_present(self):
        required = [
            "REPORT.md", "HOST-AND-MEASUREMENT-METHODOLOGY.md", "BASELINE-COMPARISON.md",
            "WHOLE-ENGINE-PROFILE.md", "GRAPH4-DECODE-ROOT-CAUSE.md",
            "NUMERICAL-FIDELITY-COST.md", "BANDWIDTH-AND-COMPUTE-ANALYSIS.md",
            "OPTIMIZATION-ROADMAP.md", "FAST-CONTRACT-PROPOSAL.md", "R003G2-HANDOFF.md",
        ]
        for name in required:
            p = EXP / name
            self.assertTrue(p.exists(), f"missing {name}")
            self.assertGreater(p.stat().st_size, 500, f"too small {name}")

    def test_archived_baseline_verification(self):
        d = json.loads((EV / "archived-baseline-verification.json").read_text())
        self.assertTrue(d["all_ok"])
        self.assertTrue(all(d["matches"].values()))
        self.assertTrue(all(d["historical_llamacpp_r3f3b"]["matches"].values()))
        self.assertTrue(all(d["waits_claims"].values()))

    def test_performance_summary(self):
        d = json.loads((EV / "performance-summary.json").read_text())
        self.assertTrue(d["all_ok"])
        for tag in ("27b", "08b"):
            m = d["models"][tag]
            self.assertTrue(m["all_runs_ok"])
            for wl, v in m["token_agreement"].items():
                self.assertTrue(v["match"], f"token mismatch {tag}/{wl}")
            for wl, blk in m["workloads"].items():
                for eng in ("cpu_r002", "metal_g2", "metal_g3", "metal_g4"):
                    if eng in blk["engines"]:
                        e = blk["engines"][eng]
                        self.assertTrue(e["all_ok"])
                        self.assertGreater(e["prefill_tps"]["median"], 0)
                        self.assertGreater(e["decode_tps"]["median"], 0)
                        if eng != "cpu_r002":
                            self.assertTrue(e["waits_verified"])
                # primary 27B/0.8B workloads have all 4 engines
                if wl in ("w3_short", "card185", "long512"):
                    self.assertEqual(set(blk["engines"].keys()),
                                     {"cpu_r002", "metal_g2", "metal_g3", "metal_g4"})
        self.assertIn("llamacpp", d)
        self.assertIsNotNone(d["llamacpp"])
        for tag in ("27b", "08b"):
            ll = d["llamacpp"][tag]
            for wl, e in ll["workloads"].items():
                self.assertIsNotNone(e["internal_prefill_tps"])
                self.assertIsNotNone(e["sse_committed_decode_tps"])
                self.assertIsNone(e["gpu_exec_ms"])
                self.assertIsNone(e["blocking_sync_waits"])

    def test_profiling_invariance(self):
        d = json.loads((EV / "profiling-invariance.json").read_text())
        self.assertTrue(d["all_ok"])
        self.assertTrue(d["no_owned_remain"])
        self.assertGreaterEqual(len(d["cases"]), 4)
        for tag, c in d["cases"].items():
            self.assertTrue(c["ok"], tag)
            self.assertEqual(c["fields"].get("logit_diffs"), 0)
            self.assertEqual(c["fields"].get("token_diffs"), 0)
            self.assertGreater(c["fields"].get("kprof_entries", 0), 0)

    def test_whole_engine_profile(self):
        d = json.loads((EV / "whole-engine-profile.json").read_text())
        chk = d.get("decode_count_verification")
        self.assertIsNotNone(chk)
        self.assertTrue(chk["all_expected_match"], chk)
        for tag in ("w3_short", "card185", "long512"):
            b = d["workload_breakdowns"][tag]
            for phase in ("prefill", "decode"):
                p = b[phase]
                self.assertGreater(p["measured_gpu_active_ms"], 0)
                self.assertGreater(p["modeled_gpu_ms_sum"], 0)
                s = sum(r["gpu_ms_estimate"] for r in p["rows"])
                self.assertAlmostEqual(s, p["modeled_gpu_ms_sum"], places=3)
                # model and measured should reconcile within a generous bound
                self.assertLess(abs(p["unaccounted_ms"]) / p["measured_gpu_active_ms"], 0.5)

    def test_fidelity_cost(self):
        d = json.loads((EV / "fidelity-cost.json").read_text())
        ex = d["experiments"]
        for key in ("attention_scores_L547", "attention_softmax_L547",
                    "attention_vsum_L547", "attention_gate_qdim6144",
                    "attention_rope", "attention_rmsnorm_head", "full_rmsnorm",
                    "deltanet"):
            self.assertIn(key, ex)
        # numeric metric sanity
        m = ex["attention_scores_L547"]["errors_native_vs_strict"]
        self.assertGreaterEqual(m["max_abs_error"], 0.0)
        self.assertGreaterEqual(m["max_scaled_relative_error"], 0.0)
        self.assertGreater(ex["attention_vsum_L547"]["timings"]["strict_over_native_perdim_speedup"], 1.0)
        self.assertTrue(d.get("all_ok"))

    def test_bandwidth_analysis(self):
        d = json.loads((EV / "bandwidth-analysis.json").read_text())
        for key in ("read_reps1", "copy_1GiB", "write_1GiB"):
            self.assertGreater(d["device_stream_measurements"][key]["logical_gb_s"], 50.0)
        inv = d["model_inventory"]["27b"]
        self.assertGreater(inv["trunk_q8_weight_bytes"], 20_000_000_000)
        self.assertGreater(inv["trunk_bf16_weight_bytes"], 4_000_000_000)
        self.assertTrue(d["bandwidth_ceiling_estimates"])

    def test_archive_integrity(self):
        d = json.loads((EV / "archive-integrity.json").read_text())
        self.assertTrue(d["ok"])
        self.assertEqual(d["changed"], [])
        self.assertEqual(d["missing"], [])
        self.assertEqual(d["untracked_historical"], [])
        self.assertEqual(d["top_level_production_files_changed"], [])
        self.assertTrue(all(d["cited_prior_evidence_unchanged"].values()))

    def test_charts_valid(self):
        for name in ("chart-a-forthbrain-vs-llamacpp", "chart-b-where-time-goes",
                     "chart-c-strict-arithmetic-cost", "chart-d-optimization-opportunities"):
            svg = EV / f"{name}.svg"
            png = EV / f"{name}.png"
            self.assertTrue(svg.exists(), f"missing {svg.name}")
            self.assertTrue(png.exists(), f"missing {png.name}")
            ET.parse(svg)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(png.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
