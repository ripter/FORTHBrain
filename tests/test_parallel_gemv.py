"""Experiment 003A independent correctness and concurrency stress test suite.

Validates:
  - Pure-Forth persistent worker pool (src/parallel-gemv-q4_0-q8_0.fs) in both
    blocking (spin=0) and bounded-hybrid (spin=5000) synchronization modes
  - Pure-Forth temporary worker mode (gemv-q4-q8-temp-workers)
  - All Forth-authored kernels (rowloop, fused2, fused4, plus portable gemv-q4-q8-scalar)
    and both Forth partitioners (partition-align4, partition-uniform)
  - Non-reentrancy enforcement (pool-busy CAS check)
  - Independent C persistent pool (rowloop, fused2, fused4; blocking and hybrid)
  - Pinned multithreaded GGML persistent threadpool (Q8_0 and end-to-end F32)
  - Concurrency edge cases: M=0, K=0, T=1, M<T (empty worker assignments), odd rows,
    grouping boundaries, repeated changing shapes/addresses/kernels, sentinel guards,
    input immutability, stale-state NaN-fill detection, startup/shutdown cycles,
    deadlock watchdog timeout, and ThreadSanitizer race check on C reference.

Writes:
  experiments/003a-parallel-gemv/correctness-results.json
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from typing import Dict, List, Tuple

import numpy as np

from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0
from tests.oracle_gemv_q4_0_q8_0 import (
    gemv_oracle_np,
    gemv_row_fp32_bounds,
    gemv_row_fp64_to_fp32_bounds,
)
from tests.test_gemv_q4_0_q8_0 import quantize_matrix_via_ggml

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
OUT_DIR = (ROOT / "experiments/003a-parallel-gemv") if os.environ.get("FORTHBRAIN_UPDATE_ARCHIVES") == "1" else (BUILD / "test-reports/003a-parallel-gemv")
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B03A
GUARD_BYTES = 64
GUARD_BYTE = 0xA5


def load_parallel_libs():
    libs = {}
    base = ct.CDLL(str(GGML_BASE))
    base.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    libs["ggml_base"] = base

    c_par = ct.CDLL(str(BUILD / "libparallel_gemv_c.dylib"))
    c_par.c_pool_create.argtypes = [ct.c_size_t, ct.c_int, ct.c_int]
    c_par.c_pool_create.restype = ct.c_void_p
    c_par.c_pool_destroy.argtypes = [ct.c_void_p]
    c_par.c_pool_destroy.restype = None
    c_par.c_pool_gemv.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_int]
    c_par.c_pool_gemv.restype = ct.c_int
    libs["c_par"] = c_par

    ggml_mt = ct.CDLL(str(BUILD / "libggml_parallel_driver.dylib"))
    ggml_mt.ggml_mt_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_int]
    ggml_mt.ggml_mt_plan_create.restype = ct.c_void_p
    ggml_mt.ggml_mt_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float)]
    ggml_mt.ggml_mt_plan_run.restype = None
    ggml_mt.ggml_mt_plan_destroy.argtypes = [ct.c_void_p]
    ggml_mt.ggml_mt_plan_destroy.restype = None
    libs["ggml_mt"] = ggml_mt

    ggml_drv = ct.CDLL(str(BUILD / "libggml_gemv_driver.dylib"))
    ggml_drv.ggml_quantize_x_q8_0.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
    libs["ggml_drv"] = ggml_drv
    return libs


class TestParallelGemv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.libs = load_parallel_libs()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.report = {
            "tests": [],
            "total_output_row_checks": 0,
            "all_passed": True,
        }
        # Prebuild deterministic quantized fixtures for all concurrency cases
        rng = np.random.default_rng(SEED)
        cls.shapes = [
            (0, 64),   # zero rows
            (5, 0),    # zero cols
            (1, 32),   # M < T (empty workers)
            (3, 96),   # odd M < T, odd K blocks
            (7, 128),  # M < T for T=8,12,16; 4+3 grouping boundary
            (15, 224), # odd M, odd nb=7
            (65, 512), # 64+1 odd row boundary
            (129, 256),# 128+1 uneven partition across 4,6,8,12,16
            (257, 512),# medium odd matrix
        ]
        cls.fixtures = []
        for M, K in cls.shapes:
            if M == 0 or K == 0:
                qw = b""
                qx = b"" if K == 0 else quantize_matrix_via_ggml(cls.libs["ggml_base"], np.zeros((1, K), np.float32), rng.normal(0, 1, K).astype(np.float32))[1]
                xf = np.zeros(K, dtype=np.float32)
            else:
                wf = rng.normal(0.0, 1.0, (M, K)).astype(np.float32)
                xf = rng.normal(0.0, 1.0, K).astype(np.float32)
                qw, qx = quantize_matrix_via_ggml(cls.libs["ggml_base"], wf, xf)
            refs, sab, sae = gemv_oracle_np(qw, qx, M, K)
            nb = K // QK4_0
            b_f32 = gemv_row_fp32_bounds(nb, sab, sae)
            b_f64 = gemv_row_fp64_to_fp32_bounds(nb, sab, sae)
            cls.fixtures.append((M, K, qw, qx, xf, refs, b_f32, b_f64))

    @classmethod
    def tearDownClass(cls):
        (OUT_DIR / "correctness-results.json").write_text(json.dumps(cls.report, indent=2) + "\n")

    def test_01_forth_non_reentrancy_and_programmability(self):
        """Verify pool-busy CAS rejects reentrant submission and pool-info/programmability work."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        sc = r"""include src/parallel-gemv-q4_0-q8_0.fs
: test-prog ( -- )
  4 pool-init
  pool-info
  \ Simulate busy pool and verify pool-gemv throws cleanly
  1 pool-busy !
  0 0 0 1 32 ['] pool-gemv catch
  0 pool-busy !
  0<> if ." REENTRANT_REJECTED_OK" cr else ." REENTRANT_FAIL" cr 1 (bye) then
  \ Verify auto kernel selector rule
  4096 4096 8 pool-select-kernel-auto ['] gemv-q4-q8-forth-fused4 = if ." AUTO_F4_OK" cr else 1 (bye) then
  4096 14336 8 pool-select-kernel-auto ['] gemv-q4-q8-forth-fused2 = if ." AUTO_F2_OK" cr else 1 (bye) then
  pool-destroy ;
test-prog
bye
"""
        p = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.assertIn("REENTRANT_REJECTED_OK", p.stdout)
        self.assertIn("AUTO_F4_OK", p.stdout)
        self.assertIn("AUTO_F2_OK", p.stdout)
        self.report["tests"].append({"test": "forth_non_reentrancy_and_programmability", "passed": True})

    def test_02_forth_persistent_and_temp_workers_all_cases(self):
        """Test pure-Forth pool across T=1,2,4,6,8,12,16, blocking & hybrid, all kernels, sentinels, immutability."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_blob = bytearray()
            meta = []
            for M, K, qw, qx, _, _, _, _ in self.fixtures:
                pad1 = (64 - (len(in_blob) % 64)) % 64
                in_blob.extend(b"\x00" * pad1)
                w_off = len(in_blob)
                in_blob.extend(qw)
                pad2 = (64 - (len(in_blob) % 64)) % 64
                in_blob.extend(b"\x00" * pad2)
                x_off = len(in_blob)
                in_blob.extend(qx)
                meta.append((M, K, w_off, x_off))
            in_path = td_path / "in.bin"
            in_path.write_bytes(bytes(in_blob))
            in_sha_before = hashlib.sha256(bytes(in_blob)).hexdigest()

            # Build one comprehensive Forth session testing:
            # - Persistent pool across nw in (1, 2, 4, 6, 8, 12, 16)
            # - Blocking (spin=0) and hybrid (spin=5000)
            # - Kernels: rowloop, fused2, fused4, plus portable scalar on small shapes
            # - Both partition-align4 and partition-uniform
            # - Temporary workers (gemv-q4-q8-temp-workers) at nw=4, 8
            # Every invocation writes into a freshly sentinel-filled buffer (pre + y + post)
            jobs = []
            for nw in (1, 2, 4, 6, 8, 12, 16):
                for spin in (0, 5000):
                    if nw == 1 and spin == 5000:
                        continue
                    for kname in ("gemv-q4-q8-forth-rowloop", "gemv-q4-q8-forth-fused2", "gemv-q4-q8-forth-fused4"):
                        part = "partition-uniform" if (nw == 6 and kname.endswith("fused2")) else "partition-align4"
                        jobs.append(("pool", nw, spin, kname, part))
            # Substitute portable Forth scalar word into parallel pool (programmability test!)
            jobs.append(("pool", 4, 0, "gemv-q4-q8-scalar", "partition-uniform"))
            # Temporary worker execution (Candidate B)
            jobs.append(("temp", 4, 0, "gemv-q4-q8-forth-fused4", "partition-align4"))
            jobs.append(("temp", 8, 0, "gemv-q4-q8-forth-fused2", "partition-uniform"))

            out_offsets = []
            total_out = 0
            lines = [
                f"include {ROOT / 'src/parallel-gemv-q4_0-q8_0.fs'}",
                f"{len(in_blob) + 64} allocate throw dup 63 + 63 invert and constant in-buf",
                f's" {in_path}" r/o open-file throw value fd-in',
                f"in-buf {len(in_blob)} fd-in read-file throw drop fd-in close-file throw",
            ]
            # Calculate total output buffer size
            planned_runs = []
            for jidx, (kind, nw, spin, kname, part) in enumerate(jobs):
                for fidx, (M, K, w_off, x_off) in enumerate(meta):
                    if kname == "gemv-q4-q8-scalar" and M * K > 65536:
                        continue
                    y_off = total_out + GUARD_BYTES
                    total_out += GUARD_BYTES + 4 * M + GUARD_BYTES
                    planned_runs.append((jidx, kind, nw, spin, kname, part, fidx, M, K, w_off, x_off, y_off))

            out_path = td_path / "out.bin"
            in_after_path = td_path / "in_after.bin"
            lines += [
                f"{total_out + 64} allocate throw dup 63 + 63 invert and constant out-buf",
                f"out-buf {total_out} {GUARD_BYTE} fill",
            ]

            # Emit Forth commands grouped by job (reusing each persistent pool across all shapes!)
            cur_pool = None
            for jidx, kind, nw, spin, kname, part, fidx, M, K, w_off, x_off, y_off in planned_runs:
                if kind == "pool":
                    if cur_pool != (nw, spin):
                        if cur_pool is not None:
                            lines.append("pool-destroy")
                        lines.append(f"{spin} pool-set-spin")
                        lines.append(f"{nw} pool-init")
                        cur_pool = (nw, spin)
                    lines.append(f"' {part} pool-set-partitioner")
                    lines.append(f"' {kname} pool-set-kernel")
                    lines.append(f"in-buf {w_off} + in-buf {x_off} + out-buf {y_off} + {M} {K} pool-gemv")
                else:
                    if cur_pool is not None:
                        lines.append("pool-destroy")
                        cur_pool = None
                    lines.append(f"' {part} pool-set-partitioner")
                    lines.append(f"in-buf {w_off} + in-buf {x_off} + out-buf {y_off} + {M} {K} {nw} ' {kname} gemv-q4-q8-temp-workers")
            if cur_pool is not None:
                lines.append("pool-destroy")

            lines += [
                f's" {out_path}" w/o create-file throw value fd-out',
                f"out-buf {total_out} fd-out write-file throw fd-out close-file throw",
                f's" {in_after_path}" w/o create-file throw value fd-ia',
                f"in-buf {len(in_blob)} fd-ia write-file throw fd-ia close-file throw",
                "bye",
            ]
            sc_path = td_path / "test_par.fs"
            sc_path.write_text("\n".join(lines) + "\n")

            proc = subprocess.run(["gforth-fast", str(sc_path)], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(proc.returncode, 0, f"Forth parallel test failed:\n{proc.stderr}\n{proc.stdout}")

            # Verify input immutability
            self.assertEqual(hashlib.sha256(in_after_path.read_bytes()).hexdigest(), in_sha_before)

            raw_out = out_path.read_bytes()
            rows_checked = 0
            max_ratio_f32 = 0.0
            for jidx, kind, nw, spin, kname, part, fidx, M, K, _, _, y_off in planned_runs:
                pre = raw_out[y_off - GUARD_BYTES : y_off]
                post = raw_out[y_off + 4 * M : y_off + 4 * M + GUARD_BYTES]
                self.assertEqual(pre, bytes([GUARD_BYTE] * GUARD_BYTES), f"Pre-guard corrupted: {kind} nw={nw} {kname} {M}x{K}")
                self.assertEqual(post, bytes([GUARD_BYTE] * GUARD_BYTES), f"Post-guard corrupted: {kind} nw={nw} {kname} {M}x{K}")
                if M == 0:
                    continue
                got = np.frombuffer(raw_out[y_off : y_off + 4 * M], dtype="<f4")
                _, _, _, _, _, refs, b_f32, b_f64 = self.fixtures[fidx]
                b = b_f64 if kname == "gemv-q4-q8-scalar" else b_f32
                errs = np.abs(got.astype(np.float64) - refs)
                self.assertTrue(bool(np.all(np.isfinite(got))), f"Non-finite output: {kind} nw={nw} {kname} {M}x{K}")
                self.assertTrue(
                    bool(np.all(errs <= b)),
                    f"Accuracy fail: {kind} nw={nw} spin={spin} {kname} {M}x{K}: max_err={np.max(errs):.3e}",
                )
                if kname != "gemv-q4-q8-scalar":
                    max_ratio_f32 = max(max_ratio_f32, float(np.max(errs / b)))
                rows_checked += M

            self.report["total_output_row_checks"] += rows_checked
            self.report["tests"].append({
                "test": "forth_persistent_and_temp_workers_all_cases",
                "configs": len(jobs),
                "runs": len(planned_runs),
                "rows_checked": rows_checked,
                "max_err_over_bound_f32": max_ratio_f32,
                "sentinels_and_immutability_verified": True,
                "passed": True,
            })

    def test_03_forth_concurrency_stress_200_rapid_dispatches(self):
        """Stress test: 200 rapid randomized-shape/kernel/address dispatches + repeated init/destroy with watchdog."""
        env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # Pack non-empty fixtures
            ne_fixtures = [f for f in self.fixtures if f[0] > 0 and f[1] > 0]
            in_blob = bytearray()
            meta = []
            for M, K, qw, qx, _, _, _, _ in ne_fixtures:
                pad1 = (64 - (len(in_blob) % 64)) % 64
                in_blob.extend(b"\x00" * pad1)
                w_off = len(in_blob)
                in_blob.extend(qw)
                pad2 = (64 - (len(in_blob) % 64)) % 64
                in_blob.extend(b"\x00" * pad2)
                x_off = len(in_blob)
                in_blob.extend(qx)
                meta.append((M, K, w_off, x_off))
            in_path = td_path / "stress_in.bin"
            in_path.write_bytes(bytes(in_blob))

            rng = np.random.default_rng(SEED + 4242)
            kernels = ["gemv-q4-q8-forth-rowloop", "gemv-q4-q8-forth-fused2", "gemv-q4-q8-forth-fused4"]
            max_M = max(f[0] for f in ne_fixtures)

            # 200 rapid dispatches across 8 pool cycles (T=4,8,12,16 x spin=0,5000)
            lines = [
                f"include {ROOT / 'src/parallel-gemv-q4_0-q8_0.fs'}",
                f"{len(in_blob) + 64} allocate throw dup 63 + 63 invert and constant in-buf",
                f's" {in_path}" r/o open-file throw value fd-in',
                f"in-buf {len(in_blob)} fd-in read-file throw drop fd-in close-file throw",
                f"{4 * max_M + 256} allocate throw dup 63 + 63 invert and constant out-buf",
            ]
            # Write each dispatch's exact output to a concatenated file for independent oracle check
            out_path = td_path / "stress_out.bin"
            lines.append(f's" {out_path}" w/o create-file throw value fd-out')

            recorded = []
            for nw in (4, 8, 12, 16):
                for spin in (0, 5000):
                    lines.append(f"{spin} pool-set-spin")
                    lines.append(f"{nw} pool-init")
                    for _ in range(25):
                        fidx = int(rng.integers(0, len(ne_fixtures)))
                        kname = kernels[int(rng.integers(0, len(kernels)))]
                        M, K, w_off, x_off = meta[fidx]
                        # Fill output with NaN-like 0xFF bytes before dispatch to detect missed rows!
                        lines.append(f"out-buf {4 * M} $ff fill")
                        lines.append(f"' {kname} pool-set-kernel")
                        lines.append(f"in-buf {w_off} + in-buf {x_off} + out-buf {M} {K} pool-gemv")
                        lines.append(f"out-buf {4 * M} fd-out write-file throw")
                        recorded.append((nw, spin, kname, fidx, M))
                    lines.append("pool-destroy")
            lines += ["fd-out close-file throw", "bye"]

            sc_path = td_path / "stress.fs"
            sc_path.write_text("\n".join(lines) + "\n")
            proc = subprocess.run(["gforth-fast", str(sc_path)], capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(proc.returncode, 0, f"Stress test failed:\n{proc.stderr}\n{proc.stdout}")

            raw = out_path.read_bytes()
            pos = 0
            rows_checked = 0
            for nw, spin, kname, fidx, M in recorded:
                got = np.frombuffer(raw[pos : pos + 4 * M], dtype="<f4")
                pos += 4 * M
                _, _, _, _, _, refs, b_f32, _ = ne_fixtures[fidx]
                errs = np.abs(got.astype(np.float64) - refs)
                self.assertTrue(bool(np.all(np.isfinite(got))), f"Stress NaN/Inf at nw={nw} spin={spin} {kname}")
                self.assertTrue(bool(np.all(errs <= b_f32)), f"Stress mismatch at nw={nw} spin={spin} {kname}")
                rows_checked += M
            self.assertEqual(pos, len(raw))

            self.report["total_output_row_checks"] += rows_checked
            self.report["tests"].append({
                "test": "forth_concurrency_stress_200_dispatches",
                "dispatches": len(recorded),
                "pool_cycles": 8,
                "rows_checked": rows_checked,
                "stale_state_overwrite_verified": True,
                "passed": True,
            })

    def test_04_c_pool_ggml_mt_and_tsan_race_check(self):
        """Verify independent C pool, multithreaded GGML persistent threadpool, and TSan C race detector."""
        rows_checked = 0
        # 1. Independent C persistent pool across T=1,2,4,6,8,12,16 x blocking/hybrid x 3 kernels
        for nw in (1, 2, 4, 6, 8, 12, 16):
            for spin in (0, 5000):
                if nw == 1 and spin == 5000:
                    continue
                pool = self.libs["c_par"].c_pool_create(nw, spin, 0)
                self.assertIsNotNone(pool)
                try:
                    for kid in (0, 1, 2):
                        for M, K, qw, qx, _, refs, b_f32, _ in self.fixtures:
                            out_bytes = 4 * M
                            y_raw = (ct.c_uint8 * (GUARD_BYTES + out_bytes + GUARD_BYTES))()
                            ct.memset(y_raw, GUARD_BYTE, len(y_raw))
                            y_ptr = ct.cast(ct.addressof(y_raw) + GUARD_BYTES, ct.POINTER(ct.c_float))
                            rc = self.libs["c_par"].c_pool_gemv(pool, qw, qx, y_ptr, M, K, kid)
                            self.assertEqual(rc, 0)
                            self.assertEqual(bytes(y_raw[:GUARD_BYTES]), bytes([GUARD_BYTE] * GUARD_BYTES))
                            self.assertEqual(bytes(y_raw[GUARD_BYTES + out_bytes :]), bytes([GUARD_BYTE] * GUARD_BYTES))
                            if M > 0:
                                got = np.frombuffer(bytes(y_raw[GUARD_BYTES : GUARD_BYTES + out_bytes]), dtype="<f4")
                                errs = np.abs(got.astype(np.float64) - refs)
                                self.assertTrue(bool(np.all(np.isfinite(got)) and np.all(errs <= b_f32)))
                                rows_checked += M
                finally:
                    self.libs["c_par"].c_pool_destroy(pool)

        # 2. Pinned GGML persistent threadpool (Q8_0 and F32 e2e) across T=1,2,4,8,12,16
        for nw in (1, 2, 4, 8, 12, 16):
            for M, K, qw, qx, xf, refs, b_f32, _ in self.fixtures:
                if M == 0 or K == 0:
                    continue
                plan = self.libs["ggml_mt"].ggml_mt_plan_create(M, K, nw, 0)
                self.assertIsNotNone(plan)
                try:
                    y = np.full(M, np.nan, dtype=np.float32)
                    self.libs["ggml_mt"].ggml_mt_plan_run(plan, qw, qx, y.ctypes.data_as(ct.POINTER(ct.c_float)))
                    errs = np.abs(y.astype(np.float64) - refs)
                    self.assertTrue(bool(np.all(np.isfinite(y)) and np.all(errs <= b_f32)))
                    rows_checked += M
                finally:
                    self.libs["ggml_mt"].ggml_mt_plan_destroy(plan)

            # End-to-end F32 activation check on 65x512
            M, K, qw, _, xf, _, _, _ = [f for f in self.fixtures if f[0] == 65 and f[1] == 512][0]
            qx_neon = np.empty((K // 32) * Q8_0_BLOCK_BYTES, dtype=np.uint8)
            self.libs["ggml_drv"].ggml_quantize_x_q8_0(xf.ctypes.data_as(ct.POINTER(ct.c_float)), qx_neon.ctypes.data, K)
            refs_e, sab_e, sae_e = gemv_oracle_np(qw, memoryview(qx_neon), M, K)
            be = gemv_row_fp32_bounds(K // 32, sab_e, sae_e)
            plan_f = self.libs["ggml_mt"].ggml_mt_plan_create(M, K, nw, 1)
            try:
                y = np.full(M, np.nan, dtype=np.float32)
                self.libs["ggml_mt"].ggml_mt_plan_run(plan_f, qw, xf.ctypes.data, y.ctypes.data_as(ct.POINTER(ct.c_float)))
                errs = np.abs(y.astype(np.float64) - refs_e)
                self.assertTrue(bool(np.all(np.isfinite(y)) and np.all(errs <= be)))
                rows_checked += M
            finally:
                self.libs["ggml_mt"].ggml_mt_plan_destroy(plan_f)

        # 3. ThreadSanitizer (-fsanitize=thread) race check on C pool Dekker protocol & parallel GEMV
        tsan_src = """
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct c_pool c_pool_t;
extern c_pool_t *c_pool_create(size_t nw, int spin_limit, int use_qos);
extern void c_pool_destroy(c_pool_t *p);
extern int c_pool_gemv(c_pool_t *p, const void *W, const void *x, float *y, size_t M, size_t K, int kid);
int main(void) {
    size_t M = 129, K = 256, nb = K / 32;
    uint8_t *W = (uint8_t *)calloc(M * nb * 18, 1);
    uint8_t *x = (uint8_t *)calloc(nb * 34, 1);
    float *y = (float *)calloc(M, sizeof(float));
    int nws[3] = {4, 8, 12};
    int spins[2] = {0, 2000};
    for (int i = 0; i < 3; ++i) {
        for (int s = 0; s < 2; ++s) {
            c_pool_t *p = c_pool_create((size_t)nws[i], spins[s], 0);
            for (int r = 0; r < 40; ++r) {
                c_pool_gemv(p, W, x, y, M, K, r % 3);
            }
            c_pool_destroy(p);
        }
    }
    free(W); free(x); free(y);
    return 0;
}
"""
        tsan_passed = False
        with tempfile.TemporaryDirectory() as td:
            c_file = Path(td) / "tsan_main.c"
            bin_file = Path(td) / "tsan_main"
            c_file.write_text(tsan_src)
            subprocess.run([
                "clang", "-O2", "-g", "-fsanitize=thread", "-arch", "arm64", "-pthread",
                str(c_file), str(BUILD / "libparallel_gemv_c_tsan.dylib"),
                "-Wl,-rpath," + str(BUILD), "-o", str(bin_file),
            ], check=True)
            tp = subprocess.run([str(bin_file)], capture_output=True, text=True, timeout=60)
            self.assertEqual(tp.returncode, 0, f"TSan failed:\n{tp.stderr}")
            self.assertNotIn("WARNING: ThreadSanitizer", tp.stderr)
            tsan_passed = True

        self.report["total_output_row_checks"] += rows_checked
        self.report["tests"].append({
            "test": "c_pool_ggml_mt_and_tsan_race_check",
            "rows_checked": rows_checked,
            "tsan_c_pool_zero_races": tsan_passed,
            "tsan_note": "TSan verified zero data races in C pool Dekker synchronization and parallel GEMV; prebuilt Gforth binary lacks TSan instrumentation.",
            "passed": True,
        })


if __name__ == "__main__":
    unittest.main()
