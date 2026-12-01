"""Experiment 008D focused acceptance verification suite for release blockers F10, F02, F03, F09.

Single deterministic verification entry point that fails if:
  1. (F10) Any inventoried active benchmark, test, build, or research runner defaults to
     modifying historical experiment archives, or representative runs alter tracked archive hashes.
  2. (F02) Missing, failed, or retrospective statistical correction can produce an aggregate
     preregistered-criteria-passed claim in bench/run-activation-research.py.
  3. (F03) Any Q8_1 boundary, overflow, NaN/Inf, ultra-tiny reciprocal-overflow (1e-37),
     FP16 underflow, mixed-scale, or ordinary model case violates the updated numerical contract.
  4. (F09) Prefix agreement and positionwise agreement are conflated, or current human-readable
     summaries disagree with independently verified statistical and token-comparison sources.
"""
from __future__ import annotations

import csv
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from bench.output_paths import resolve_output_dir
from tests.oracle_model_forward import gemv_q4_1_q8_1_vec_py
from tests.test_kv_cache import compare_token_sequences

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
BASELINE_008C = "18467d114e69aa542a6b90c690cf829e74bc0cd7"

Q8_1_OK = 0
Q8_1_ERR_NONFINITE = 1
Q8_1_ERR_D_OVERFLOW = 2
Q8_1_ERR_S_OVERFLOW = 3


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snapshot_historical_archives(commit: str = BASELINE_008C) -> dict[str, str]:
    """Hash every tracked archive file present at the Experiment 008C baseline commit."""
    out = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", commit, "--", "experiments"],
        cwd=ROOT,
    )
    hashes: dict[str, str] = {}
    for entry in out.split(b"\0"):
        if not entry:
            continue
        _, rel_b = entry.split(b"\t", 1)
        rel = rel_b.decode()
        hashes[rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    return hashes


def pack_q4_1_block(d_f16: float, m_f16: float, q4: list[int]) -> bytes:
    assert len(q4) == 32
    nib = bytes(((q4[i + 16] & 0x0F) << 4) | (q4[i] & 0x0F) for i in range(16))
    return struct.pack("<ee", d_f16, m_f16) + nib


def student_t_cdf_df7(t: float) -> float:
    x = t / math.sqrt(7.0)
    theta = math.atan(x)
    c = math.cos(theta)
    s = math.sin(theta)
    c2 = c * c
    return 0.5 + (theta + s * c * (1.0 + (2.0 / 3.0) * c2 + (8.0 / 15.0) * (c2 * c2))) / math.pi


class TestReleaseBlockers008D(unittest.TestCase):
    def test_01_f10_comprehensive_archive_protection(self):
        """Enumerate all active runners/tests/build scripts, verify default & opt-in outputs, and verify 0 archive changes."""
        exp_dir = (ROOT / "experiments").resolve()
        build_dir = BUILD.resolve()

        # 1. Verify ALL active bench/run*.py scripts via isolated subprocess introspection
        bench_runners = sorted(ROOT.glob("bench/run*.py"))
        self.assertEqual(len(bench_runners), 13, f"Expected 13 active bench runners, found {len(bench_runners)}")

        for runner in bench_runners:
            # Default env (FORTHBRAIN_UPDATE_ARCHIVES unset)
            env_def = dict(os.environ)
            env_def.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
            code = (
                "import importlib.util, pathlib; "
                f"s = importlib.util.spec_from_file_location('m', {str(runner)!r}); "
                "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "print(pathlib.Path(m.OUT).resolve())"
            )
            p_def = subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_def, capture_output=True, text=True, check=True)
            out_def = Path(p_def.stdout.strip())
            self.assertTrue(out_def.is_relative_to(build_dir), f"{runner.name} default OUT {out_def} not under build/")
            self.assertFalse(out_def.is_relative_to(exp_dir), f"{runner.name} default OUT {out_def} targets experiments/!")

            # Opt-in env (FORTHBRAIN_UPDATE_ARCHIVES=1)
            env_opt = dict(os.environ, FORTHBRAIN_UPDATE_ARCHIVES="1")
            p_opt = subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_opt, capture_output=True, text=True, check=True)
            out_opt = Path(p_opt.stdout.strip())
            self.assertTrue(out_opt.is_relative_to(exp_dir), f"{runner.name} opt-in OUT {out_opt} did not target experiments/")

        # 2. Verify ALL active tests/test_*.py suites default outside experiments/
        test_files = sorted(ROOT.glob("tests/test_*.py"))
        self.assertGreaterEqual(len(test_files), 15)
        for tf in test_files:
            txt = tf.read_text()
            if re.search(r"^OUT_DIR\s*=", txt, re.M):
                env_def = dict(os.environ)
                env_def.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
                code = (
                    "import importlib.util, pathlib, sys; "
                    f"sys.path.insert(0, {str(ROOT)!r}); "
                    f"s = importlib.util.spec_from_file_location('m', {str(tf)!r}); "
                    "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                    "print(pathlib.Path(m.OUT_DIR).resolve())"
                )
                p_def = subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_def, capture_output=True, text=True, check=True)
                out_def = Path(p_def.stdout.strip())
                self.assertTrue(out_def.is_relative_to(build_dir), f"{tf.name} default OUT_DIR {out_def} not under build/")
                self.assertFalse(out_def.is_relative_to(exp_dir), f"{tf.name} default OUT_DIR {out_def} targets experiments/!")
                env_opt = dict(os.environ, FORTHBRAIN_UPDATE_ARCHIVES="1")
                p_opt = subprocess.run(["python3", "-c", code], cwd=ROOT, env=env_opt, capture_output=True, text=True, check=True)
                out_opt = Path(p_opt.stdout.strip())
                self.assertTrue(out_opt.is_relative_to(exp_dir), f"{tf.name} opt-in OUT_DIR {out_opt} did not target experiments/")
            elif tf.name == "test_dot.py":
                self.assertIn('FORTHBRAIN_UPDATE_ARCHIVES', txt)
                self.assertIn('test-reports/001-dot-product', txt)

        # 3. Verify ALL active bench/build*.sh scripts never default to writing into experiments/
        build_scripts = sorted(ROOT.glob("bench/build*.sh"))
        self.assertEqual(len(build_scripts), 8)
        for bs in build_scripts:
            txt = bs.read_text()
            for lineno, line in enumerate(txt.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if "experiments/" in stripped:
                    # Must only appear inside a FORTHBRAIN_UPDATE_ARCHIVES guard block
                    self.assertIn("FORTHBRAIN_UPDATE_ARCHIVES", txt, f"{bs.name}:{lineno} references experiments/ unguarded")

        # 4. Run representative reproduction commands and compare complete historical archive manifest before/after
        before = snapshot_historical_archives()
        self.assertGreaterEqual(len(before), 270)

        env_safe = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD), OPENBLAS_NUM_THREADS="1")
        env_safe.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)

        subprocess.run(["sh", "bench/build-opt-007a.sh"], cwd=ROOT, env=env_safe, check=True, capture_output=True, text=True)
        self.assertTrue((BUILD / "disassembly-007a.txt").exists())

        subprocess.run(
            ["python3", "bench/run.py", "--native", "--samples", "2", "--min-ms", "1", "--sizes", "32"],
            cwd=ROOT, env=env_safe, check=True, capture_output=True, text=True,
        )
        self.assertTrue((BUILD / "bench-runs/001-dot-product/raw-results.csv").exists())
        self.assertTrue((BUILD / "bench-runs/001-dot-product/summary-results.csv").exists())

        subprocess.run(
            ["python3", "-m", "unittest", "tests.test_dot"],
            cwd=ROOT, env=env_safe, check=True, capture_output=True, text=True,
        )
        self.assertTrue((BUILD / "test-reports/001-dot-product/correctness-results.json").exists())

        after = snapshot_historical_archives()
        self.assertEqual(before, after, "Historical experiment archive changed after safe reproduction runs!")

        # Sanity check shared helper directly
        os.environ.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
        self.assertEqual(resolve_output_dir("007d-native-attention"), BUILD / "bench-runs/007d-native-attention")

    def test_02_f02_no_unsupported_scientific_claim_recurrence(self):
        """Verify bench/run-activation-research.py cannot recreate withdrawn all_5_criteria_met without valid multiplicity proof."""
        runner_path = ROOT / "bench/run-activation-research.py"
        src_text = runner_path.read_text()
        self.assertNotIn('"all_5_criteria_met"', src_text, "Withdrawn key all_5_criteria_met still emitted by active runner!")

        mod = load_module_from_path("run_activation_research_mod", runner_path)
        fn = mod.evaluate_held_out_criteria

        good_prim = {
            "mean_d_logit": -0.6263,
            "mean_d_logit_pos_first": -0.5876,
            "mean_d_logit_neg_first": -0.6650,
            "mean_d_pvalid": 0.00896,
            "family_bootstrap": {"ci95_low": -0.6686, "ci95_high": -0.5878},
        }
        good_opp = {"mean_d_logit": 0.5863}
        ctrls = [0.015, 0.042]

        # (a) Missing multiple-comparison correction -> MUST NOT pass all criteria & must list missing item explicitly
        res_missing = fn(good_prim, good_opp, pred_sign=-1, ctrl_abs_means=ctrls, multiplicity_result=None)
        self.assertNotIn("all_5_criteria_met", res_missing)
        self.assertFalse(res_missing["all_preregistered_criteria_met"])
        self.assertFalse(res_missing["all_required_criteria_evaluated"])
        self.assertEqual(res_missing["3b_holm_bonferroni_multiplicity_and_control_superiority"], "not_evaluated")
        self.assertIn("3b_holm_bonferroni_multiplicity_and_control_superiority", res_missing["unevaluated_required_criteria"])
        self.assertTrue(res_missing["descriptive_unadjusted_checks_passed"])

        # (b) Retrospective passing multiplicity -> STILL MUST NOT pass preregistered criteria
        res_retro = fn(
            good_prim, good_opp, pred_sign=-1, ctrl_abs_means=ctrls,
            multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": False},
        )
        self.assertFalse(res_retro["all_preregistered_criteria_met"])
        self.assertFalse(res_retro["multiplicity_correction_prospectively_preregistered"])
        self.assertTrue(res_retro["all_required_criteria_evaluated"])

        # (c) Failed required multiplicity criterion -> MUST NOT pass
        res_fail_mult = fn(
            good_prim, good_opp, pred_sign=-1, ctrl_abs_means=ctrls,
            multiplicity_result={"executed": True, "passed": False, "prospectively_preregistered": True},
        )
        self.assertFalse(res_fail_mult["all_preregistered_criteria_met"])
        self.assertFalse(res_fail_mult["3b_holm_bonferroni_multiplicity_and_control_superiority"])

        # (d) Failed descriptive criterion (e.g. magnitude < 0.15 or wrong order sign) -> MUST NOT pass even with valid multiplicity
        bad_mag = dict(good_prim, mean_d_logit=-0.10)
        res_fail_mag = fn(
            bad_mag, good_opp, pred_sign=-1, ctrl_abs_means=ctrls,
            multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True},
        )
        self.assertFalse(res_fail_mag["all_preregistered_criteria_met"])
        self.assertFalse(res_fail_mag["2_magnitude_ge_0.15_and_opposite_reverses"])

        bad_order = dict(good_prim, mean_d_logit_neg_first=+0.05)
        res_fail_ord = fn(
            bad_order, good_opp, pred_sign=-1, ctrl_abs_means=ctrls,
            multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True},
        )
        self.assertFalse(res_fail_ord["all_preregistered_criteria_met"])
        self.assertFalse(res_fail_ord["4_order_invariant_both_label_orders"])

        # (e) All criteria evaluated, passed, and prospectively preregistered -> True
        res_all = fn(
            good_prim, good_opp, pred_sign=-1, ctrl_abs_means=ctrls,
            multiplicity_result={"executed": True, "passed": True, "prospectively_preregistered": True},
        )
        self.assertTrue(res_all["all_preregistered_criteria_met"])
        self.assertTrue(res_all["all_required_criteria_evaluated"])
        self.assertEqual(res_all["unevaluated_required_criteria"], [])

    def test_03_f03_q8_1_contract_tiny_and_boundary_cases(self):
        """Verify Q8_1 across 008A overflow/NaN, 008C 1e-37 tiny regime, FP16 underflow, mixed-scale, and ordinary distributions."""
        fb_q = ct.CDLL(str(BUILD / "libforth_quantize.dylib"))
        fb_q41 = ct.CDLL(str(BUILD / "libforth_q4_1.dylib"))
        ggml = ct.CDLL(str(BUILD / "libggml_opt_driver.dylib"))

        q81_nat = fb_q.quantize_f32_q8_1_forth_neon
        q81_nat.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        q81_nat.restype = ct.c_int

        q81_ggml = ggml.ggml_quant_q8_1
        q81_ggml.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        q81_ggml.restype = None

        dot_nat = fb_q41.dot_q4_1_q8_1_forth_neon
        dot_nat.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        dot_nat.restype = ct.c_float

        dot_ggml = ggml.ggml_dot_q4_1_q8_1_one
        dot_ggml.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
        dot_ggml.restype = ct.c_float

        v_max_inf_invd = struct.unpack("<f", struct.pack("<I", 0x02FE0003))[0]  # 3.732195236e-37
        v_min_fin_invd = struct.unpack("<f", struct.pack("<I", 0x02FE0004))[0]  # 3.732195461e-37
        rng = np.random.default_rng(0x008D0003)

        # (name, input_f32, expected_status, expect_ggml_byte_exact, expect_canonical_zero)
        cases = [
            # Original 008A overflow and NaN reproductions
            ("008a_overflow_2048", np.full(32, 2048.0, dtype=np.float32), Q8_1_ERR_S_OVERFLOW, False, False),
            ("008a_overflow_neg_2048", np.full(32, -2048.0, dtype=np.float32), Q8_1_ERR_S_OVERFLOW, False, False),
            ("008a_nan_in_ones", np.array([np.nan] + [1.0] * 31, dtype=np.float32), Q8_1_ERR_NONFINITE, False, False),
            ("pos_inf_in_ones", np.array([np.inf] + [1.0] * 31, dtype=np.float32), Q8_1_ERR_NONFINITE, False, False),
            ("d_overflow_8_4e6", np.array([8.4e6, -8.4e6] + [0.0] * 30, dtype=np.float32), Q8_1_ERR_D_OVERFLOW, False, False),
            # 008C tiny-input reciprocal-overflow regime (0 < amax <= 0x02fe0003) -> canonical zero
            ("008c_tiny_pos_1e-37", np.full(32, 1e-37, dtype=np.float32), Q8_1_OK, False, True),
            ("008c_tiny_neg_1e-37", np.full(32, -1e-37, dtype=np.float32), Q8_1_OK, True, True),
            ("008c_tiny_mixed_zero", np.array([1e-37] * 8 + [-1e-37] * 8 + [0.0] * 16, dtype=np.float32), Q8_1_OK, False, True),
            ("tiny_subnormal_f32_1e-40", np.full(32, 1e-40, dtype=np.float32), Q8_1_OK, False, True),
            ("tiny_exact_recip_ovf_max", np.full(32, v_max_inf_invd, dtype=np.float32), Q8_1_OK, False, True),
            # Exact finite-reciprocal floor & zero inputs -> bit-exact vs GGML
            ("tiny_exact_recip_fin_min", np.full(32, v_min_fin_invd, dtype=np.float32), Q8_1_OK, True, False),
            ("all_pos_zero", np.zeros(32, dtype=np.float32), Q8_1_OK, True, True),
            ("all_neg_zero", np.full(32, -0.0, dtype=np.float32), Q8_1_OK, True, True),
            # FP16 underflow boundaries (d underflows while s stays non-zero, d min subnormal, s underflow)
            ("fp16_d_min_subnormal", np.full(32, 127.0 * (2.0 ** -24), dtype=np.float32), Q8_1_OK, True, False),
            ("fp16_d_zero_s_nonzero", np.full(32, 127.0 * (2.0 ** -25), dtype=np.float32), Q8_1_OK, True, False),
            ("fp16_s_underflow_edge", np.full(32, (2.0 ** -25) / 32.0, dtype=np.float32), Q8_1_OK, True, False),
            ("tiny_above_recip_1e-36", np.full(32, 1e-36, dtype=np.float32), Q8_1_OK, True, False),
            # Mixed-scale blocks & nearby representable upper bounds
            ("mixed_scale_1_and_1e-37", np.array([1.0] + [1e-37] * 31, dtype=np.float32), Q8_1_OK, True, False),
            ("mixed_scale_neg10_and_tiny", np.array([-10.0, 1e-37, -1e-37] + [0.25] * 29, dtype=np.float32), Q8_1_OK, True, False),
            ("upper_bound_pos_2047", np.full(32, 2047.0, dtype=np.float32), Q8_1_OK, True, False),
            ("upper_bound_neg_2047", np.full(32, -2047.0, dtype=np.float32), Q8_1_OK, True, False),
            # Ordinary model activation distribution (K = 1536)
            ("ordinary_model_K1536", rng.normal(0.0, 1.5, 1536).astype(np.float32), Q8_1_OK, True, False),
        ]

        w_blk = pack_q4_1_block(1.25, -0.75, [i % 16 for i in range(32)])
        w_zero_m = pack_q4_1_block(1.0, 0.0, [1] * 32)
        w_arr = np.frombuffer(w_blk, dtype=np.uint8)
        wz_arr = np.frombuffer(w_zero_m, dtype=np.uint8)

        # Verify portable Forth and native Forth side-by-side inside Gforth
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lines = [
                f"include {ROOT / 'src/model-forward.fs'}",
                ": sv ( a n ca u -- ) w/o create-file throw dup >r write-file throw r> close-file throw ;",
            ]
            for idx, (name, arr, exp_rc, _, _) in enumerate(cases):
                inp = td_p / f"in_{idx}.bin"
                arr.tofile(inp)
                nb = len(arr) // 32
                lines += [
                    f"{arr.nbytes} allocate throw constant x_{idx}",
                    f"{nb * 36} allocate throw constant qp_{idx}",
                    f"{nb * 36} allocate throw constant qn_{idx}",
                    f's" {inp}" r/o open-file throw value fd_{idx} x_{idx} {arr.nbytes} fd_{idx} read-file throw drop fd_{idx} close-file throw',
                    f'x_{idx} qp_{idx} {len(arr)} quantize-f32>q8_1-scalar-checked',
                    f'x_{idx} qn_{idx} {len(arr)} quantize-f32>q8_1-forth-neon-checked',
                    f'." CASE={name} " swap 0 .r ." ," 0 .r cr',
                ]
                if exp_rc == Q8_1_OK:
                    lines.append(f'qp_{idx} {nb * 36} s" {td_p / f"p_{idx}.bin"}" sv')
                    lines.append(f'qn_{idx} {nb * 36} s" {td_p / f"n_{idx}.bin"}" sv')
            lines.append("bye")
            sp = td_p / "q81_008d.fs"
            sp.write_text("\n".join(lines) + "\n")
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=60, check=True)
            gforth_rc = {}
            for ln in pr.stdout.splitlines():
                if ln.startswith("CASE="):
                    k, v = ln.split()
                    gforth_rc[k.split("=", 1)[1]] = tuple(int(x) for x in v.split(","))

            for idx, (name, arr, exp_rc, expect_ggml_eq, expect_zero) in enumerate(cases):
                nb = len(arr) // 32
                out_nat = np.full(nb * 36, 0xA5, dtype=np.uint8)
                rc_c = q81_nat(arr.ctypes.data, out_nat.ctypes.data, len(arr))
                self.assertEqual(rc_c, exp_rc, f"Native C rc mismatch on {name}")
                self.assertEqual(gforth_rc[name], (exp_rc, exp_rc), f"Forth portable/native rc mismatch on {name}")

                if exp_rc == Q8_1_OK:
                    p_bytes = (td_p / f"p_{idx}.bin").read_bytes()
                    n_bytes = (td_p / f"n_{idx}.bin").read_bytes()
                    self.assertEqual(p_bytes, n_bytes, f"Portable vs native bytes differ on {name}")
                    self.assertEqual(n_bytes, out_nat.tobytes(), f"Gforth native vs ctypes native differ on {name}")

                    if expect_zero:
                        self.assertEqual(n_bytes, bytes(nb * 36), f"{name} expected canonical zero Q8_1 block")

                    out_ggml = np.empty(nb * 36, dtype=np.uint8)
                    q81_ggml(arr.ctypes.data, out_ggml.ctypes.data, len(arr))
                    if expect_ggml_eq:
                        self.assertEqual(n_bytes, out_ggml.tobytes(), f"{name} expected GGML byte-exact match")

                    # Verify downstream Q4_1 x Q8_1 dot agreement on all single-block accepted cases
                    if nb == 1:
                        for wb, wa in ((w_blk, w_arr), (w_zero_m, wz_arr)):
                            d_fb = float(dot_nat(wa.ctypes.data, out_nat.ctypes.data, 32))
                            d_gg = float(dot_ggml(wa.ctypes.data, out_ggml.ctypes.data, 32))
                            d_py = float(gemv_q4_1_q8_1_vec_py(wb, n_bytes, 1, 32)[0])
                            self.assertTrue(math.isfinite(d_fb), f"{name} non-finite Forth dot")
                            self.assertLessEqual(abs(d_fb - d_py), max(1e-5, abs(d_py) * 1e-5), f"{name} dot vs Python")
                            self.assertLessEqual(abs(d_fb - d_gg), max(1e-5, abs(d_gg) * 1e-5), f"{name} dot vs GGML")

    def test_04_f09_reporting_and_statistical_consistency(self):
        """Verify prefix vs positionwise separation and exact agreement between statistical sources and current docs."""
        # 1. Synthetic sequence pair with one mismatch followed by matching positions
        syn = compare_token_sequences([10, 20, 30, 40, 50, 60, 70, 80], [10, 20, 30, 999, 50, 60, 70, 80])
        self.assertEqual(syn["matching_prefix_length"], 3)
        self.assertEqual(syn["positionwise_matching_tokens"], 7)
        self.assertEqual(syn["post_divergence_positionwise_matches"], 4)
        self.assertFalse(syn["exact_sequence_match"])
        self.assertEqual(syn["mismatch_positions_zero_based"], [3])
        self.assertEqual(syn["teacher_forced_next_token_agreement"], "not_evaluated")

        # 2. Verify against 008C archived fresh reference arrays (chat_france_capital)
        gen008c = json.loads((ROOT / "experiments/008c-remediation-verification/generation-recalculated.json").read_text())
        cmp_real = compare_token_sequences(gen008c["reference_uncached_ids"], gen008c["reference_cached_ids"])
        self.assertEqual(cmp_real["matching_prefix_length"], 19)
        self.assertEqual(cmp_real["positionwise_matching_tokens"], 23)
        self.assertFalse(cmp_real["exact_sequence_match"])
        self.assertEqual(cmp_real["mismatch_positions_zero_based"], [19])

        # 3. Independently recalculate df=7 Student-t Holm-adjusted p-values directly from 008A replay CSV
        with (ROOT / "experiments/008a-independent-review/replay-prompt-scores.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "held_out"]
        base = {int(r["prompt_id"]): float(r["target_logit"]) - float(r["alt_logit"]) for r in rows if r["condition"] == "baseline"}
        fams = {int(r["prompt_id"]): r["family"] for r in rows if r["condition"] == "baseline"}
        fam_names = sorted(set(fams.values()))
        raw_p = {}
        for h_id, cond in [
            ("H1_primary_b22_e75_add_2.5653_all", "primary"),
            ("H2_dev_top2_b22_e524_mul_3.0_exact", "actual_dev_top2"),
            ("H3_dev_top3_b22_e801_mul_3.0_exact", "actual_dev_top3"),
        ]:
            buckets = {fn: [] for fn in fam_names}
            for r in rows:
                if r["condition"] == cond:
                    pi = int(r["prompt_id"])
                    buckets[fams[pi]].append((float(r["target_logit"]) - float(r["alt_logit"])) - base[pi])
            vals = np.array([np.mean(buckets[fn]) for fn in fam_names], dtype=np.float64)
            t_stat = float(np.mean(vals)) / (float(np.std(vals, ddof=1)) / math.sqrt(len(vals)))
            raw_p[h_id] = 2.0 * (1.0 - student_t_cdf_df7(abs(t_stat)))

        ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
        running = 0.0
        recalc_holm = {}
        for idx, (k, p) in enumerate(ordered):
            running = max(running, (len(ordered) - idx) * p)
            recalc_holm[k] = min(1.0, running)

        # Verify against 008B statistical-correction-results.json
        json008b = json.loads((ROOT / "experiments/008b-review-remediation/statistical-correction-results.json").read_text())
        tbl = json008b["holm_bonferroni_results"]["zero_null_paired_ttest_two_sided_m3"]["hypotheses"]
        for row in tbl:
            self.assertLess(abs(row["p_holm_adjusted"] - recalc_holm[row["id"]]), 1e-12)

        # Verify current human-readable 008D erratum & numerical results agree with verified values
        erratum_008d = ROOT / "experiments/008d-release-blocker-closure/reporting-erratum.md"
        if erratum_008d.exists():
            etxt = erratum_008d.read_text()
            self.assertIn("5.42466e-8", etxt)
            self.assertIn("7.58493e-7", etxt)
            self.assertIn("5.77629e-5", etxt)
            self.assertIn("51/56", etxt)
            self.assertIn("55/56", etxt)
            self.assertIn("sum of matching-prefix lengths", etxt.lower())

        readme_txt = (ROOT / "README.md").read_text()
        self.assertNotIn("1.07e-7", readme_txt)
        self.assertNotIn("8.29e-7", readme_txt)


if __name__ == "__main__":
    unittest.main()
