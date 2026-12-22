#!/usr/bin/env python3
"""Durable regression tests for R003.F.4D graph=4 strict full attention + KV."""
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "r003f4d-metal-full-attention"
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
))
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


class TestMetalFullAttentionR003F4D(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["TMPDIR"] = str(ROOT / "build" / "tmp" / "r003f4d")
        env.update(extra)
        return env

    def test_cpu_only_startup_and_g4_diagnostics(self):
        script = (
            "require forthbrain.fs\n"
            "fb-gpu-graph-mode$ type cr\n"
            "fb-g4-graph-enabled? . fb-g4-attn-blocks . fb-g4-kv-allocated-bytes . cr\n"
            '." CPU_ONLY_R003F4D_OK" cr bye\n'
        )
        proc = subprocess.run(
            [GFORTH, "-e", script], cwd=str(ROOT),
            env=self._env(FORTHBRAIN_LIBDIR=str(ROOT / "build" / "nonexistent-libdir")),
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("CPU_ONLY_R003F4D_OK", proc.stdout)
        self.assertIn("0 0 0", proc.stdout)

    def test_shader_assembly_check(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/assemble_kernels.py"), "--check"],
            cwd=str(ROOT), capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OK ", proc.stdout)

    def test_kernel_qualification_strict_and_negative_controls(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/run_kernel_qualification.py")],
            cwd=str(ROOT), env=self._env(), capture_output=True, text=True,
            check=False, timeout=300,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("RESULT PASS", out)
        data = json.loads((EXP / "evidence" / "kernel-qualification.json").read_text())
        res = data["results"]
        for name, row in res.items():
            if "negative-control" in name:
                self.assertGreater(row["diffs"], 0, name)
            else:
                self.assertEqual(row["diffs"], 0, name)
        self.assertEqual(res["f32-fma-normal-domain"]["hw_vs_exact_diffs"], 0)
        self.assertGreater(res["f32-fma-normal-domain"]["cases"], 10000)

    def test_persistent_kv_state_units(self):
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph4-state-units.fs")],
            cwd=str(ROOT), env=self._env(MTL_DEBUG_LAYER="1"),
            capture_output=True, text=True, check=False, timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn(
            "SUMMARY passed=58 failed=0 baseline_bufs=0 live_bufs=0 live_grps=0 depth=0 fdepth=0",
            proc.stdout,
        )

    def test_taps_custom_and_faults_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(
            MTL_DEBUG_LAYER="1",
            G4_MODEL=str(MODEL_08B),
            G4_WORKERS="8",
        )
        taps = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph4-taps-custom.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=240,
        )
        tout = taps.stdout + taps.stderr
        self.assertEqual(taps.returncode, 0, tout)
        self.assertIn("GC_DONE", taps.stdout)
        self.assertIn("GC_LIVE_BUFS_CLOSED=0 GC_LIVE_GRPS_CLOSED=0 GC_DEPTH=0 GC_FDEPTH=0", taps.stdout)
        for ln in taps.stdout.splitlines():
            if ln.startswith(("TAP_OBS", "TAP_INT", "CUSTOM_")):
                if ln.startswith("TAP_INT"):
                    self.assertIn("restore_diffs=0", ln, tout)
                else:
                    self.assertIn("logit_diffs=0", ln, tout)
        self.assertIn("TAP_OBS name=attn_gated tap=16 nelem=2048 expected=2048 logit_diffs=0", taps.stdout)
        self.assertIn("CUSTOM_ATTN hits=6 logit_diffs=0", taps.stdout)
        self.assertIn("CUSTOM_RMSNORM hits=397 logit_diffs=0", taps.stdout)
        self.assertIn("CUSTOM_GATE_HOOK hits=6 logit_diffs=0", taps.stdout)

        faults = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph4-faults.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
            check=False, timeout=240,
        )
        fout = faults.stdout + faults.stderr
        self.assertEqual(faults.returncode, 0, fout)
        self.assertIn("GF4_DONE", faults.stdout)
        for key in ("FAULT_DL", "FAULT_MID", "CANCEL_PREFILL", "FAULT_ALLOC"):
            self.assertIn(f"{key} caught=-1", faults.stdout)
        self.assertIn("FAULT_UP caught=-1", faults.stdout)
        self.assertIn("FAULT_UP_RECOVER_DIFFS=0", faults.stdout)
        self.assertIn("UPLOAD_OK caught=0 upload_attempts=1", faults.stdout)
        self.assertIn("CANCEL_DECODE ngen=2", faults.stdout)
        self.assertIn("CANCEL_PREFILL_RESET_DIFFS=0", faults.stdout)
        self.assertIn("UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0", faults.stdout)

    def test_whole_model_graph4_08b_qualification(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph4-model.fs")],
            cwd=str(ROOT),
            env=self._env(
                MTL_DEBUG_LAYER="1",
                G4_MODEL=str(MODEL_08B),
                G4_WORKERS="8",
                G4_IS27B="0",
            ),
            capture_output=True, text=True, check=False, timeout=600,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("NQ_DONE", proc.stdout)
        cases = [ln for ln in proc.stdout.splitlines() if ln.startswith("CASE ")]
        self.assertEqual(len(cases), 17, out[-1500:])
        for ln in cases:
            self.assertIn("diffs=0", ln)
            self.assertIn("nonfin=0", ln)
            self.assertIn("tok_diffs=0", ln)
            self.assertIn("ngen_eq=1", ln)
        states = [ln for ln in proc.stdout.splitlines() if ln.startswith("STATE ")]
        self.assertEqual(len(states), 2)
        for st in states:
            self.assertIn("conv_diffs=0", st)
            self.assertIn("rec_diffs=0", st)
            self.assertIn("kv_diffs=0", st)
        self.assertIn("NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0", proc.stdout)
        self.assertIn("caught=1", proc.stdout)

    def test_cli_graph4_selector_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(
            FORTHBRAIN_CONFIG="metal",
            FORTHBRAIN_STATS="1",
            FORTHBRAIN_MODEL="qwen35-0.8b",
            FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
            FORTHBRAIN_MODELS_DIR=str(MODEL_08B.parent) + "/",
            FORTHBRAIN_WORKERS="8",
            FORTHBRAIN_BATCH_SIZE="32",
            FORTHBRAIN_CONTEXT="256",
            FORTHBRAIN_STATE_REUSE="on",
            FORTHBRAIN_GEMM="r002",
            FORTHBRAIN_ELEM="native",
            FORTHBRAIN_METAL_MODE="grouped",
            FORTHBRAIN_METAL_WEIGHT_MODE="nocopy",
            FORTHBRAIN_METAL_KERNEL="opt",
            FORTHBRAIN_METAL_BF16="auto",
            FORTHBRAIN_METAL_BF16_GROUP="1",
            FORTHBRAIN_METAL_GRAPH="2",
        )
        proc = subprocess.run(
            [GFORTH, str(ROOT / "experiments/r003f4c3-metal-deltanet-integration/forth/chat.fs")],
            cwd=str(ROOT), env=env,
            input="/max-tokens 2\n/graph\n/graph 4\n/graph\nHello\n/quit\n",
            capture_output=True, text=True, check=False, timeout=240,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("Effective graph: layer-conn", proc.stdout)
        self.assertIn("graph: layer-conn", proc.stdout)
        self.assertIn("graph selected: attn-full(state reset)", proc.stdout)
        self.assertIn("graph: attn-full", proc.stdout)
        self.assertIn("graph_mode=attn-full", proc.stdout)
        self.assertIn("attn_blocks=", proc.stdout)
        self.assertIn("cpu_q8_fallbacks=0", proc.stdout)

    def test_archived_whole_model_and_memory_evidence_consistency(self):
        for tag in ("08b", "27b"):
            log = (EXP / "evidence" / "whole-model" / f"qualify-{tag}.log").read_text(errors="replace")
            cases = [ln for ln in log.splitlines() if ln.startswith("CASE ")]
            self.assertEqual(len(cases), 17, tag)
            for ln in cases:
                self.assertIn("diffs=0", ln, f"{tag}: {ln}")
                self.assertIn("tok_diffs=0", ln, f"{tag}: {ln}")
            acc = [ln for ln in log.splitlines() if ln.startswith("ACCOUNTING ")]
            self.assertGreaterEqual(len(acc), 1 if tag == "27b" else 2, tag)
            if tag == "08b":
                self.assertIn("long08b_p400_b32", log)
                self.assertTrue(any("kv_cap=512" in ln for ln in acc), acc)
        mem = json.loads((EXP / "evidence" / "memory-characterization.json").read_text())
        self.assertTrue(mem["all_ok"])
        by_key = {(r["model"], r["graph"]): r for r in mem["runs"]}
        self.assertEqual(by_key[("08b", 4)]["memory"]["kv_alloc_b"], 100663296)
        self.assertEqual(by_key[("27b", 4)]["memory"]["kv_alloc_b"], 536870912)
        self.assertEqual(by_key[("08b", 4)]["memory"]["gx_rec_b"], 20201472)
        self.assertEqual(by_key[("27b", 4)]["memory"]["gx_rec_b"], 156893184)


if __name__ == "__main__":
    unittest.main()
