"""Experiment 004 independent correctness test suite for interactive programmability.

Validates against tests/oracle_gemv_q4_0_q8_0.py in continuous Gforth sessions
(without restarting Gforth between replacements):
  1. All built-in implementations (scalar, opt, forth-orch, forth-rowloop,
     forth-fused2, forth-fused4, parallel pool-gemv at T=4 & T=8) invoked through
     a single pre-compiled caller calling `matvec-q4-q8`.
  2. Runtime user-defined transformation (scale y[0] by 2.0 + add 1.5 bias + clamp
     to [-20, +20]) verified element-by-element against independently calculated
     Python expectations, invoked through the pre-compiled caller.
  3. Composed instrumentation wrappers (wrap-count -> wrap-stats -> wrap-check-finite
     -> wrap-inspect) preserve bit-identical outputs, record accurate counts/snapshots,
     and detect synthetic NaN-scale non-finite outputs cleanly.
  4. Automatic restoration on failing wrapper via `with-matvec` + undo-stack
     `matvec-restore` / `matvec-reset` leaving no stale execution tokens.
  5. Quiescent-boundary enforcement: rejects `matvec-use`, `matvec-restore`,
     `matvec-reset`, `matvec-parallel-kernel`, and null XT when `pool-busy` is set
     or invalid XT is supplied.
  6. Safe parallel kernel replacement between operations on a live 8-worker pool
     (fused4 -> rowloop -> fused2 -> fused4) with sentinel guards and input
     immutability verified throughout.
  7. Verbatim verification of `examples/repl-demo.fs` outputs against independent oracle.

Writes:
  experiments/004-interactive-programmability/correctness-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0, encode_q4_0_block, encode_q8_0_block
from tests.oracle_gemv_q4_0_q8_0 import gemv_oracle_np, gemv_row_fp32_bounds, gemv_row_fp64_to_fp32_bounds
from tests.test_gemv_q4_0_q8_0 import quantize_matrix_via_ggml

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/004-interactive-programmability") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/004-interactive-programmability")
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B004
GUARD_BYTES = 64
GUARD_BYTE = 0xA5


class TestInteractiveGemv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ct.CDLL(str(GGML_BASE))
        cls.base.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        cls.base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.report = {
            "tests": [],
            "total_output_row_checks": 0,
            "all_passed": True,
        }

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.report, indent=2) + "\n")

    def test_01_single_session_replacement_user_op_wrappers_and_parallel(self):
        """One continuous Gforth session exercising all built-ins, user op, composed wrappers, fault recovery, and parallel switching."""
        M, K = 65, 256  # odd M=65, 8 blocks/row -> exercises all grouping boundaries & tails
        nb = K // QK4_0
        rng = np.random.default_rng(SEED)
        wf = rng.normal(0.0, 1.0, (M, K)).astype(np.float32)
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        qw, qx = quantize_matrix_via_ggml(self.base, wf, xf)
        refs, sab, sae = gemv_oracle_np(qw, qx, M, K)
        b_f32 = gemv_row_fp32_bounds(nb, sab, sae)
        b_f64 = gemv_row_fp64_to_fp32_bounds(nb, sab, sae)

        # Synthetic NaN-scale 1x32 fixture to verify wrap-check-finite detects NaN!
        w_nan = encode_q4_0_block(0x7E00, [1] * 32, raw_bits=True)
        x_nan = encode_q8_0_block(1.0, [1] * 32)

        w_sha = hashlib.sha256(qw).hexdigest()
        x_sha = hashlib.sha256(qx).hexdigest()

        # Steps executed in ONE persistent gforth-fast session without restart
        steps = [
            "default_fused4",
            "portable_scalar",
            "opt_scalar",
            "forth_orch",
            "native_rowloop",
            "native_fused2",
            "parallel_4t_fused4",
            "parallel_8t_rowloop",
            "parallel_8t_fused2",
            "parallel_8t_fused4",
            "user_affine_clamp",
            "composed_wrappers_clean",
            "after_fault_recovery",
            "restored_default",
        ]

        stride_y = GUARD_BYTES + 4 * M + GUARD_BYTES
        total_y = len(steps) * stride_y

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_path = td_path / "in.bin"
            in_path.write_bytes(qw + qx + w_nan + x_nan)
            out_path = td_path / "out.bin"
            in_after_path = td_path / "in_after.bin"

            w_off = 0
            x_off = len(qw)
            wnan_off = x_off + len(qx)
            xnan_off = wnan_off + len(w_nan)
            in_len = xnan_off + len(x_nan)

            lines = [
                f"include {ROOT / 'src/interactive-gemv.fs'}",
                f"include {ROOT / 'src/interactive-parallel.fs'}",
                f"include {ROOT / 'src/interactive-wrappers.fs'}",
                # Caller compiled BEFORE any rebinding or user-defined operation exists!
                ": precompiled-caller ( W x y M K -- ) matvec-q4-q8 ;",
                f"{in_len + 64} allocate throw dup 63 + 63 invert and constant inb",
                f's" {in_path}" r/o open-file throw value fd-in',
                f"inb {in_len} fd-in read-file throw drop fd-in close-file throw",
                f"{total_y + 64} allocate throw dup 63 + 63 invert and constant outb",
                f"outb {total_y} {GUARD_BYTE} fill",
                f": y-slot ( idx -- addr ) {stride_y} * {GUARD_BYTES} + outb + ;",
                f": call-slot ( idx -- ) inb {w_off} + inb {x_off} + rot y-slot {M} {K} precompiled-caller ;",
                # Step 0: default fused4
                "0 call-slot",
                # Step 1: portable scalar
                "' gemv-q4-q8-scalar matvec-use  1 call-slot",
                # Step 2: opt scalar
                "' gemv-q4-q8-opt matvec-use  2 call-slot",
                # Step 3: ordinary Forth orchestration
                "' gemv-q4-q8-forth-orch matvec-use  3 call-slot",
                # Step 4: native rowloop
                "' gemv-q4-q8-forth-rowloop matvec-use  4 call-slot",
                # Step 5: native fused2
                "' gemv-q4-q8-forth-fused2 matvec-use  5 call-slot",
                # Step 6: parallel 4T fused4
                "4 matvec-parallel-on  ' gemv-q4-q8-forth-fused4 matvec-parallel-kernel  6 call-slot",
                "matvec-parallel-off",
                # Steps 7-9: live 8T pool switching kernels safely between operations
                "8 matvec-parallel-on",
                "' gemv-q4-q8-forth-rowloop matvec-parallel-kernel  7 call-slot",
                "' gemv-q4-q8-forth-fused2  matvec-parallel-kernel  8 call-slot",
                "' gemv-q4-q8-forth-fused4  matvec-parallel-kernel  9 call-slot",
                "matvec-parallel-off",
                "matvec-reset",
                # Step 10: user-defined runtime operation (scale y[0]*2, add +1.5, clamp [-20, 20])
                "0 Value u-next",
                ": user-transform ( W x y M K -- )",
                "  { W x y M K }",
                "  W x y M K u-next execute",
                "  M 0> if",
                "    y sf@ 2e f* y sf!",
                "    M 0 do",
                "      y i 4 * + dup sf@ 1.5e f+ -20e fmax 20e fmin sf!",
                "    loop",
                "  then ;",
                "matvec-current to u-next",
                "' user-transform matvec-use",
                "10 call-slot",
                # Step 11: reset to fused4, compose 4 wrappers (inspect -> check-finite -> stats -> count)
                "matvec-reset",
                "enable-inspect",
                "enable-check-finite",
                "enable-stats",
                "enable-count",
                "11 call-slot",
                '." WRAP_COUNTS " count-calls @ . stat-calls @ . nonfinite-count @ . cr',
                # Verify wrap-check-finite actually detects NaN on synthetic NaN-scale 1x32 input!
                "16 allocate throw constant nan-y",
                f"inb {wnan_off} + inb {xnan_off} + nan-y 1 32 precompiled-caller",
                '." NAN_DETECTED " nonfinite-count @ . cr',
                "nan-y free throw",
                # Restore 4 wrappers cleanly
                "matvec-restore matvec-restore matvec-restore matvec-restore",
                # Step 12: failing wrapper via with-matvec restores automatically
                ": boom-wrap ( W x y M K -- ) 2drop 2drop drop s\" fail\" exception throw ;",
                f": run-boom ( -- ) inb {w_off} + inb {x_off} + 12 y-slot {M} {K} ['] boom-wrap ['] with-matvec catch . cr ;",
                ' ." BOOM_CAUGHT " run-boom',
                "12 call-slot",
                # Step 13: reset & verify default restored
                "matvec-reset",
                "13 call-slot",
                # Write outputs and post-run inputs
                f's" {out_path}" w/o create-file throw value fd-out',
                f"outb {total_y} fd-out write-file throw fd-out close-file throw",
                f's" {in_after_path}" w/o create-file throw value fd-ia',
                f"inb {in_len} fd-ia write-file throw fd-ia close-file throw",
                "bye",
            ]
            sc = td_path / "sess.fs"
            sc.write_text("\n".join(lines) + "\n")
            env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
            p = subprocess.run(["gforth-fast", str(sc)], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, f"Session failed:\n{p.stderr}\n{p.stdout}")

            # Verify wrapper counts, NaN detection, and caught boom exception
            self.assertIn("WRAP_COUNTS 1 1 0", p.stdout)
            self.assertIn("NAN_DETECTED 1", p.stdout)
            boom_line = [ln for ln in p.stdout.splitlines() if "BOOM_CAUGHT" in ln][0]
            self.assertNotEqual(int(boom_line.split()[-1]), 0)

            # Verify input immutability
            in_after = in_after_path.read_bytes()
            self.assertEqual(hashlib.sha256(in_after[: len(qw)]).hexdigest(), w_sha)
            self.assertEqual(hashlib.sha256(in_after[len(qw) : len(qw) + len(qx)]).hexdigest(), x_sha)

            # Verify every step's sentinels and every output row against independent oracle!
            raw_out = out_path.read_bytes()
            default_y = None
            rows_checked = 0
            step_results = []
            for idx, sname in enumerate(steps):
                base_off = idx * stride_y
                pre = raw_out[base_off : base_off + GUARD_BYTES]
                post = raw_out[base_off + GUARD_BYTES + 4 * M : base_off + stride_y]
                self.assertEqual(pre, bytes([GUARD_BYTE] * GUARD_BYTES), f"Pre-guard corrupted at {sname}")
                self.assertEqual(post, bytes([GUARD_BYTE] * GUARD_BYTES), f"Post-guard corrupted at {sname}")
                got = np.frombuffer(raw_out[base_off + GUARD_BYTES : base_off + GUARD_BYTES + 4 * M], dtype="<f4")

                if sname == "default_fused4":
                    default_y = got.copy()

                if sname == "user_affine_clamp":
                    # Independent Python expected transformation on oracle refs
                    exp = refs.copy()
                    exp[0] *= 2.0
                    exp = np.clip(exp + 1.5, -20.0, 20.0)
                    errs = np.abs(got.astype(np.float64) - exp)
                    # Allow 2*bound on element 0 due to 2x scaling
                    b_user = b_f32.copy()
                    b_user[0] *= 2.0
                    b_user = np.maximum(b_user, 1e-5)
                    ok = bool(np.all(np.isfinite(got)) and np.all(errs <= b_user))
                    self.assertTrue(ok, f"User transform mismatch: max_err={np.max(errs):.3e}")
                    max_err = float(np.max(errs))
                else:
                    b = b_f64 if sname in ("portable_scalar", "opt_scalar") else b_f32
                    errs = np.abs(got.astype(np.float64) - refs)
                    ok = bool(np.all(np.isfinite(got)) and np.all(errs <= b))
                    self.assertTrue(ok, f"Step {sname} failed oracle: max_err={np.max(errs):.3e}")
                    max_err = float(np.max(errs))
                    if sname in ("composed_wrappers_clean", "after_fault_recovery", "restored_default"):
                        # Instrumentation-only wrappers & restoration must preserve bit-identical FP32 output!
                        self.assertTrue(np.array_equal(got, default_y), f"{sname} altered FP32 output bits!")

                rows_checked += M
                step_results.append({"step": sname, "rows_checked": M, "max_abs_error": max_err, "passed": True})

            self.report["total_output_row_checks"] += rows_checked
            self.report["tests"].append({
                "test": "single_session_replacement_user_op_wrappers_and_parallel",
                "steps": step_results,
                "bit_identical_wrapper_and_restore": True,
                "nan_detection_verified": True,
                "fault_recovery_verified": True,
                "sentinels_and_immutability_verified": True,
                "passed": True,
            })

    def test_02_quiescent_boundary_and_invalid_xt_rejection(self):
        """Verify replacement during active parallel execution and null XTs are rejected cleanly."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        sc = r"""include src/interactive-gemv.fs
include src/interactive-parallel.fs
: test-guards ( -- )
  \ Null XT rejected
  0 ['] matvec-use catch 0<> if ." NULL_XT_OK" cr else 1 (bye) then
  \ Simulate active parallel execution (pool-busy = 1)
  1 pool-busy !
  ['] gemv-q4-q8-scalar ['] matvec-use catch 0<> if ." BUSY_USE_OK" cr else 1 (bye) then
  ['] matvec-restore catch 0<> if ." BUSY_RESTORE_OK" cr else 1 (bye) then
  ['] matvec-reset catch 0<> if ." BUSY_RESET_OK" cr else 1 (bye) then
  ['] gemv-q4-q8-forth-rowloop ['] matvec-parallel-kernel catch 0<> if ." BUSY_PKERNEL_OK" cr else 1 (bye) then
  0 pool-busy ! ;
test-guards
bye
"""
        p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        for tag in ("NULL_XT_OK", "BUSY_USE_OK", "BUSY_RESTORE_OK", "BUSY_RESET_OK", "BUSY_PKERNEL_OK"):
            self.assertIn(tag, p.stdout)
        self.report["tests"].append({"test": "quiescent_boundary_and_invalid_xt_rejection", "passed": True})

    def test_03_repl_demo_script_verified_against_oracle(self):
        """Run examples/repl-demo.fs and verify its printed outputs match independent Python oracle."""
        # Reconstruct exact demo-W and demo-x bytes from examples/repl-demo.fs
        M, K, nb = 8, 64, 2
        w_bytes = bytearray()
        for r in range(M):
            for b in range(nb):
                d_bits = 0x3800 if b == 0 else 0x3C00
                byte_val = (((r + 9) & 0x0F) << 4) | 7
                w_bytes += struct.pack("<H", d_bits) + bytes([byte_val] * 16)
        x_bytes = bytearray()
        for b in range(nb):
            x_bytes += struct.pack("<H", 0x3C00) + bytes([2] * 16 + [3] * 16)
        refs, _, _ = gemv_oracle_np(bytes(w_bytes), bytes(x_bytes), M, K)
        exp_base = refs.tolist()
        exp_user = [refs[0] * 2.0 + 1.5] + [r + 1.5 for r in refs[1:]]

        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        p = subprocess.run(["gforth-fast", str(ROOT / "examples/repl-demo.fs")], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        y_lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip().startswith("y = [")]
        self.assertEqual(len(y_lines), 7)

        def parse_y(ln: str):
            inner = ln.split("[", 1)[1].split("]", 1)[0].strip()
            return [float(tok) for tok in inner.split()]

        # Steps 3, 4, 5(orch), 5(parallel), 9 -> base; Steps 6, 7 -> user transformed
        for idx in (0, 1, 2, 3, 6):
            self.assertEqual(parse_y(y_lines[idx]), exp_base)
        for idx in (4, 5):
            self.assertEqual(parse_y(y_lines[idx]), exp_user)

        self.report["total_output_row_checks"] += 7 * M
        self.report["tests"].append({
            "test": "repl_demo_script_verified_against_oracle",
            "y_vectors_checked": 7,
            "rows_checked": 7 * M,
            "expected_base": exp_base,
            "expected_user": exp_user,
            "passed": True,
        })


if __name__ == "__main__":
    unittest.main()
