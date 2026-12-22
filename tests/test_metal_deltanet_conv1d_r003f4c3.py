#!/usr/bin/env python3
"""Durable regression tests for R003.F.4C.3 graph=3 GPU-resident DeltaNet/Conv1D."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "r003f4c3-metal-deltanet-integration"
MODEL_08B = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
))
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))


class TestMetalDeltanetConv1dR003F4C3(unittest.TestCase):
    def _env(self, **extra):
        env = os.environ.copy()
        env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["TMPDIR"] = str(ROOT / "build" / "tmp" / "r003f4c3")
        env.update(extra)
        return env

    def test_cpu_only_startup_without_metal_dylib(self):
        script = (
            "require forthbrain.fs\n"
            "fb-gpu-graph-mode$ type cr\n"
            '." CPU_ONLY_R003F4C3_OK" cr bye\n'
        )
        proc = subprocess.run(
            [GFORTH, "-e", script],
            cwd=str(ROOT),
            env=self._env(FORTHBRAIN_LIBDIR=str(ROOT / "build" / "nonexistent-libdir")),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("CPU_ONLY_R003F4C3_OK", proc.stdout)

    def test_shader_assembly_check(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/assemble_kernels.py"), "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("merged_current=yes matches=True", proc.stdout)

    def test_evidence_summary_all_pass(self):
        proc = subprocess.run(
            [sys.executable, str(EXP / "tools/summarize_evidence.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('"programmability_all_pass": true', proc.stdout)
        self.assertIn('"cli_server_all_pass": true', proc.stdout)

    def test_graph3_fault_phase_group_commit(self):
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph3-fault-phases.fs")],
            cwd=str(ROOT),
            env=self._env(MTL_DEBUG_LAYER="1", FORTHBRAIN_METAL_FAIL="group_commit"),
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("FAULT_PHASE caught=-1", proc.stdout)
        self.assertIn("live_bufs_closed=0 live_grps_closed=0 depth=0 fdepth=0", proc.stdout)

    def test_state_units_under_validation(self):
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-state-units.fs")],
            cwd=str(ROOT),
            env=self._env(MTL_DEBUG_LAYER="1"),
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("SUMMARY passed=20 failed=0 live_bufs=0 live_grps=0 depth=0 fdepth=0", proc.stdout)

    def test_rmsnorm_ftz_archived_counterexamples(self):
        for name, pipeline in (
            ("ftz-counterexample-full-row0.bin", "rmsnorm_f32_exact"),
            ("ftz-counterexample-head-row279.bin", "rmsnorm_head_f32_exact"),
        ):
            fx = EXP / "evidence" / name
            self.assertTrue(fx.exists(), f"missing archived fixture {fx}")
            res = ROOT / "build/tmp/r003f4c3" / f"test-{name}.results.bin"
            log = ROOT / "build/tmp/r003f4c3" / f"test-{name}.log"
            proc = subprocess.run(
                [sys.executable, str(EXP / "tools/rmsnorm_fixture_tool.py"), "run",
                 "--fixture", str(fx), "--pipeline", pipeline,
                 "--shader", str(EXP / "metal/kernels.metal"),
                 "--results", str(res), "--log", str(log), "--debug-layer"],
                cwd=str(ROOT), env=self._env(), capture_output=True, text=True,
                check=False, timeout=180,
            )
            out = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, out)
            summ = {}
            for ln in proc.stdout.splitlines():
                if ln.startswith("SUMMARY ") or ln.startswith("LIVE "):
                    for tok in ln.split()[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            try:
                                summ[k] = int(v)
                            except ValueError:
                                summ[k] = v
            self.assertEqual(summ.get("diffs_gpu_neon"), 0, out)
            self.assertEqual(summ.get("diffs_gpu_cpu"), 0, out)
            self.assertEqual(summ.get("live_bufs"), 0, out)
            self.assertEqual(summ.get("live_grps"), 0, out)
            self.assertEqual(summ.get("depth"), 0, out)
            self.assertEqual(summ.get("fdepth"), 0, out)

    def test_minimax_deltanet_guard_defects_f1_f2(self):
        fixture_forth = (ROOT / "experiments/r003f4c2-metal-deltanet-qualification/"
                         "forth/qualify-delta-fixture.fs")
        for name in ("small-subnormal-residue.bin", "signed-zero.bin"):
            fx = EXP / "evidence/recurrent-defects" / name
            self.assertTrue(fx.exists(), f"missing fixture {fx}")
            res = ROOT / "build/tmp/r003f4c3" / f"test-{name}.results.bin"
            env = self._env(
                MTL_DEBUG_LAYER="1",
                R4C2_FIXTURE=str(fx),
                R4C2_RESULTS=str(res),
                R4C2_SHADER=str(EXP / "metal/kernels.metal"),
            )
            proc = subprocess.run(
                [GFORTH, str(fixture_forth)], cwd=str(ROOT), env=env,
                capture_output=True, text=True, check=False, timeout=180,
            )
            out = proc.stdout + proc.stderr
            self.assertEqual(proc.returncode, 0, out)
            summ = {}
            for ln in proc.stdout.splitlines():
                if ln.startswith("SUMMARY ") or ln.startswith("LEAKS "):
                    for tok in ln.split()[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            try:
                                summ[k] = int(v)
                            except ValueError:
                                summ[k] = v
            for key in ("out_diffs", "state_diffs", "repeat_out_diffs",
                        "repeat_state_diffs", "live_bufs", "live_grps", "depth", "fdepth"):
                self.assertEqual(summ.get(key), 0, f"{name} {key}: {out}")

    def test_graph3_whole_model_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph3-model.fs")],
            cwd=str(ROOT),
            env=self._env(
                MTL_DEBUG_LAYER="1",
                G3_MODEL=str(MODEL_08B),
                G3_WORKERS="8",
                FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
            ),
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("NQ_DONE", proc.stdout)
        cases = [ln for ln in proc.stdout.splitlines() if ln.startswith("CASE ")]
        self.assertEqual(len(cases), 14, proc.stdout[-1200:])
        for ln in cases:
            self.assertIn("diffs=0", ln)
            self.assertIn("nonfin=0", ln)
            self.assertIn("tok_diffs=0", ln)
            self.assertIn("ngen_eq=1", ln)
        state = [ln for ln in proc.stdout.splitlines() if ln.startswith("STATE ")]
        self.assertEqual(len(state), 1)
        self.assertIn("conv_diffs=0", state[0])
        self.assertIn("rec_diffs=0", state[0])
        self.assertIn("NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0", proc.stdout)
        self.assertIn("caught=1", proc.stdout)

    def test_graph2_does_not_allocate_or_upload_recurrent_state(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        prompt = ROOT / "build/tmp/r003f4c3/test-graph2-prompt.ids"
        prompt.parent.mkdir(parents=True, exist_ok=True)
        prompt.write_text("760 198\n")
        env = self._env(
            MTL_DEBUG_LAYER="1",
            B4C3_MODEL=str(MODEL_08B),
            B4C3_PROMPT_FILE=str(prompt),
            B4C3_BACKEND="metal",
            B4C3_WORKERS="8",
            B4C3_BATCH="32",
            B4C3_CONTEXT="256",
            B4C3_MAX_NEW="2",
            B4C3_GRAPH="2",
            B4C3_WARMUP="1",
        )
        proc = subprocess.run(
            [GFORTH, str(EXP / "forth/bench-driver.fs")],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MEASURED ")), "")
        self.assertTrue(line, out)
        self.assertIn(" rec_arena_b=0 ", line)
        self.assertIn(" rec_core_gpu_layers=0 ", line)
        self.assertIn(" rec_cpu_fallbacks=0 ", line)
        self.assertIn(" rec_state_uploads=0 ", line)
        self.assertIn(" rec_state_downloads=0 ", line)
        self.assertIn(" sync_waits=54 ", line)

    def test_graph3_taps_custom_and_faults_08b(self):
        if not MODEL_08B.exists():
            self.skipTest(f"Missing model: {MODEL_08B}")
        env = self._env(
            MTL_DEBUG_LAYER="1",
            G3_MODEL=str(MODEL_08B),
            G3_WORKERS="8",
            FORTHBRAIN_QWEN35_08B=str(MODEL_08B),
        )
        taps = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph3-taps-custom.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False, timeout=240,
        )
        out = taps.stdout + taps.stderr
        self.assertEqual(taps.returncode, 0, out)
        self.assertIn("GI_DONE", taps.stdout)
        self.assertIn("GI_LIVE_BUFS_CLOSED=0 GI_LIVE_GRPS_CLOSED=0 GI_DEPTH=0 GI_FDEPTH=0", taps.stdout)
        self.assertEqual(taps.stdout.count("TAP_OBS name="), 8, out)
        for ln in taps.stdout.splitlines():
            if ln.startswith("TAP_OBS") or ln.startswith("CUSTOM_DELTA") or ln.startswith("CUSTOM_RMSNORM"):
                self.assertIn("logit_diffs=0", ln, out)
        self.assertIn("TAP_OBS name=pre_convtap=8 nelem=6144 expected=6144 logit_diffs=0", taps.stdout)
        self.assertIn("CUSTOM_DELTA hits=18 logit_diffs=0 chains_delta=0", taps.stdout)
        self.assertIn("CUSTOM_RMSNORM hits=397 logit_diffs=0", taps.stdout)
        self.assertIn("SIG_INT before=-1 after_set=0 after_reset=-1", taps.stdout)
        faults = subprocess.run(
            [GFORTH, str(EXP / "forth/qualify-graph3-faults.fs")],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False, timeout=240,
        )
        fout = faults.stdout + faults.stderr
        self.assertEqual(faults.returncode, 0, fout)
        self.assertIn("GF_DONE", faults.stdout)
        for key in ("FAULT_DL", "FAULT_UP", "FAULT_MID", "FAULT_ALLOC"):
            self.assertIn(f"{key} caught=-1", faults.stdout)
        self.assertIn("MID_FAULT_RESET_DIFFS=0", faults.stdout)
        self.assertIn("ALLOC_FAULT_RESET_DIFFS=0", faults.stdout)
        self.assertIn("CANCEL_RESET_DIFFS=0", faults.stdout)
        self.assertIn("UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0", faults.stdout)

    def test_cli_graph_selector_08b(self):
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
            [GFORTH, str(EXP / "forth/chat.fs")],
            cwd=str(ROOT),
            env=env,
            input="/max-tokens 2\n/graph\n/graph 3\n/graph\nHello\n/quit\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        out = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("Effective graph: layer-conn", proc.stdout)
        self.assertIn("graph: layer-conn", proc.stdout)
        self.assertIn("graph selected: rec-deltanet(state reset)", proc.stdout)
        self.assertIn("graph: rec-deltanet", proc.stdout)
        self.assertIn("cpu_q8_fallbacks=0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
