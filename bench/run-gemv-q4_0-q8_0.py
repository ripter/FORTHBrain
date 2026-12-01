"""Experiment 003 benchmark runner & full benchmark-buffer validator for Q4_0 x Q8_0 GEMV.

Measures:
  1. Native in-process GEMV candidates (15 interleaved randomized samples/config, >=15 ms/sample):
       forth-rowloop, forth-fused2, forth-fused4,
       c-dot-loop, c-rowloop, c-fused4,
       ggml-vecdot-loop, ggml-mulmat-q8 (prequantized Q8_0, n_threads=1)
  2. End-to-end GGML FP32-activation GEMV (warm, n_threads=1):
       ggml-mulmat-f32-e2e (includes internal F32->Q8_0 quantization)
  3. Separate overhead benchmarks (15 samples each):
       - Input activation quantization (quantize_row_q8_0) for each distinct K
       - GGML graph construction + planning overhead (ggml_gemv_plan_create/destroy)
  4. Direct Gforth candidates (persistent processes, utime batches, 15 samples/config, warm):
       - Candidate A: gforth/gemv-forth-orch, gforth-fast/gemv-forth-orch (all 16 shapes)
       - Candidate B/C via libcc: gforth*/gemv-forth-rowloop, gforth*/gemv-forth-fused4 (all 16 shapes)
       - Portable/opt scalar Forth: gforth*/gemv-scalar, gforth*/gemv-opt (practical sizes <= 1024x1024)

Independently validates EVERY distinct timed (W, x) pair and EVERY output row y[0..M-1]
against tests/oracle_gemv_q4_0_q8_0.py OUTSIDE all timed regions.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0
from tests.oracle_gemv_q4_0_q8_0 import (
    gemv_oracle_np,
    gemv_row_fp32_bounds,
    gemv_row_fp64_to_fp32_bounds,
)

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("003-matrix-vector")
GGML_CPU = Path(os.environ.get("GGML_CPU_LIB", str(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib")))
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B003

# 16 shapes: 13 prompt-suggested shapes + 3 odd-row/grouping boundaries (15x224, 65x512, 4097x4096)
SHAPES: List[Tuple[int, int]] = [
    (1, 32),
    (3, 96),
    (7, 128),
    (15, 224),
    (64, 512),
    (65, 512),
    (256, 256),
    (1024, 1024),
    (1024, 4096),
    (4096, 4096),
    (4097, 4096),
    (8192, 4096),
    (14336, 4096),
    (4096, 14336),
    (32768, 4096),
    (131072, 4096),
]

# Scalar portable/opt Forth runs on practical shapes (M*K <= 1,048,576)
SCALAR_FORTH_MAX_MK = 1048576

# Direct kernel-only native candidates compared on identical Q4_0 / Q8_0 buffers
NATIVE_KERNEL_NAMES = [
    "forth-rowloop",
    "forth-fused2",
    "forth-fused4",
    "c-dot-loop",
    "c-rowloop",
    "c-fused4",
    "ggml-vecdot-loop",
    "ggml-mulmat-q8",
]


def sha256_file(path: Path) -> str | None:
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_checksums() -> Dict[str, str]:
    out = {}
    for d in ("experiments/001-dot-product", "experiments/001a-validation", "experiments/002-quantized-dot-product"):
        p = ROOT / d
        if p.exists():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[f"{d}/{f.name}"] = sha256_file(f) or ""
    return out


def run_cmd(cmd: List[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (p.stdout + p.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def snapshot_processes() -> Dict[str, object]:
    ps_out = run_cmd(["ps", "aux"])
    ai_lines = []
    top_cpu = []
    for ln in ps_out.splitlines()[1:]:
        low = ln.lower()
        if any(k in low for k in ("llama", "ollama", "mlx", "luallm", "vllm", "lmstudio", "gforth")):
            ai_lines.append(ln)
        parts = ln.split(None, 10)
        if len(parts) >= 11:
            try:
                if float(parts[2]) >= 1.0:
                    top_cpu.append(ln)
            except ValueError:
                pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ai_or_forth_processes": ai_lines,
        "processes_ge_1pct_cpu": top_cpu,
    }


def buffer_count_for(M: int, K: int, condition: str) -> int:
    if condition == "warm":
        return 1
    w_bytes = M * (K // QK4_0) * Q4_0_BLOCK_BYTES
    # Target ~64 MiB rotating weight working set, bounded at [2, 256] buffers.
    # For large matrices (32768x4096 = 72 MiB, 131072x4096 = 288 MiB), uses 2 rotating matrices.
    return max(2, min(256, (64 * 1024 * 1024) // max(w_bytes, 1)))


def load_all_libraries():
    base = ct.CDLL(str(GGML_BASE))
    base.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]

    sig_gemv = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t]

    forth_lib = ct.CDLL(str(BUILD / "libforth_gemv_q4q8.dylib"))
    for fn in ("gemv_q4_0_q8_0_forth_rowloop", "gemv_q4_0_q8_0_forth_fused2", "gemv_q4_0_q8_0_forth_fused4"):
        getattr(forth_lib, fn).argtypes = sig_gemv
        getattr(forth_lib, fn).restype = None

    c_lib = ct.CDLL(str(BUILD / "libc_gemv_q4q8.dylib"))
    for fn in ("gemv_q4_0_q8_0_c_dot_loop", "gemv_q4_0_q8_0_c_rowloop", "gemv_q4_0_q8_0_c_fused4"):
        getattr(c_lib, fn).argtypes = sig_gemv
        getattr(c_lib, fn).restype = None

    drv = ct.CDLL(str(BUILD / "libggml_gemv_driver.dylib"))
    drv.ggml_gemv_vecdot_loop.argtypes = sig_gemv
    drv.ggml_gemv_vecdot_loop.restype = None
    drv.ggml_gemv_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int]
    drv.ggml_gemv_plan_create.restype = ct.c_void_p
    drv.ggml_gemv_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float)]
    drv.ggml_gemv_plan_run.restype = None
    drv.ggml_gemv_plan_work_size.argtypes = [ct.c_void_p]
    drv.ggml_gemv_plan_work_size.restype = ct.c_size_t
    drv.ggml_gemv_plan_destroy.argtypes = [ct.c_void_p]
    drv.ggml_gemv_plan_destroy.restype = None
    drv.ggml_quantize_x_q8_0.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]
    drv.ggml_quantize_x_q8_0.restype = None

    timer = ct.CDLL(str(BUILD / "libtimer_gemv_q4q8.dylib"))
    timer.timed_batch_gemv.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    timer.timed_batch_gemv.restype = ct.c_double
    timer.timed_batch_ggml_plan.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    timer.timed_batch_ggml_plan.restype = ct.c_double
    timer.timed_batch_quant_q8.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t, ct.c_size_t]
    timer.timed_batch_quant_q8.restype = ct.c_double
    timer.timed_batch_ggml_build.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_size_t]
    timer.timed_batch_ggml_build.restype = ct.c_double
    timer.observed_result_gemv.restype = ct.c_double

    handles = [base, forth_lib, c_lib, drv, timer]
    direct_funcs = {
        "forth-rowloop": forth_lib.gemv_q4_0_q8_0_forth_rowloop,
        "forth-fused2": forth_lib.gemv_q4_0_q8_0_forth_fused2,
        "forth-fused4": forth_lib.gemv_q4_0_q8_0_forth_fused4,
        "c-dot-loop": c_lib.gemv_q4_0_q8_0_c_dot_loop,
        "c-rowloop": c_lib.gemv_q4_0_q8_0_c_rowloop,
        "c-fused4": c_lib.gemv_q4_0_q8_0_c_fused4,
        "ggml-vecdot-loop": drv.ggml_gemv_vecdot_loop,
    }
    return handles, base, drv, timer, direct_funcs


def generate_quantized_gemv_dataset(base_lib, M: int, K: int, buffers: int):
    """Generate deterministic realistic Q4_0 W matrices and Q8_0 (plus FP32) x vectors."""
    nb = K // QK4_0
    w_stride = M * nb * Q4_0_BLOCK_BYTES
    x_stride = nb * Q8_0_BLOCK_BYTES
    rng = np.random.default_rng(SEED + M * 1009 + K * 37 + buffers)

    qw = np.empty(buffers * w_stride, dtype=np.uint8)
    qx = np.empty(buffers * x_stride, dtype=np.uint8)
    xf_all = np.empty(buffers * K, dtype=np.float32)

    # Quantize in chunks (up to 16M elements) to bound peak temporary FP32 memory
    chunk_rows = max(1, min(M, (16 * 1024 * 1024) // max(K, 1)))
    for b in range(buffers):
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        xf_all[b * K : (b + 1) * K] = xf
        base_lib.quantize_row_q8_0_ref(
            xf.ctypes.data_as(ct.POINTER(ct.c_float)),
            ct.c_void_p(qx.ctypes.data + b * x_stride),
            K,
        )
        r0 = 0
        while r0 < M:
            r1 = min(M, r0 + chunk_rows)
            wf = rng.normal(0.0, 1.0, (r1 - r0) * K).astype(np.float32)
            base_lib.quantize_row_q4_0_ref(
                wf.ctypes.data_as(ct.POINTER(ct.c_float)),
                ct.c_void_p(qw.ctypes.data + b * w_stride + r0 * nb * Q4_0_BLOCK_BYTES),
                (r1 - r0) * K,
            )
            r0 = r1

    h = hashlib.sha256()
    h.update(qw.data)
    h.update(qx.data)
    return qw, qx, xf_all, h.hexdigest()


def validate_gemv_dataset_all_pairs(
    M: int, K: int, condition: str, buffers: int,
    qw: np.ndarray, qx: np.ndarray, xf_all: np.ndarray, digest: str,
    direct_funcs, drv, plan_q8, plan_f32,
):
    """Independently validate EVERY distinct (W_j, x_j) pair and EVERY output row y[0..M-1]."""
    nb = K // QK4_0
    w_stride = M * nb * Q4_0_BLOCK_BYTES
    x_stride = nb * Q8_0_BLOCK_BYTES
    w_mv = memoryview(qw)
    x_mv = memoryview(qx)
    y_buf = np.empty(M, dtype=np.float32)
    y_ptr = y_buf.ctypes.data_as(ct.POINTER(ct.c_float))

    all_cands = list(direct_funcs.keys()) + ["ggml-mulmat-q8"]
    if plan_f32 is not None:
        all_cands.append("ggml-mulmat-f32-e2e")
    max_abs_err = {c: 0.0 for c in all_cands}
    max_err_over_bound = {c: 0.0 for c in all_cands}
    total_row_checks = 0
    failures = 0

    for j in range(buffers):
        ws = w_mv[j * w_stride : (j + 1) * w_stride]
        xs = x_mv[j * x_stride : (j + 1) * x_stride]
        refs, sab, sae = gemv_oracle_np(ws, xs, M, K)
        bounds = gemv_row_fp32_bounds(nb, sab, sae)
        w_ptr = qw.ctypes.data + j * w_stride
        x_ptr = qx.ctypes.data + j * x_stride

        for cname, fn in direct_funcs.items():
            fn(w_ptr, x_ptr, y_ptr, M, K)
            errs = np.abs(y_buf.astype(np.float64) - refs)
            ok = bool(np.all(np.isfinite(y_buf)) and np.all(errs <= bounds))
            if not ok:
                failures += 1
            total_row_checks += M
            me = float(np.max(errs))
            mr = float(np.max(errs / bounds))
            if me > max_abs_err[cname]:
                max_abs_err[cname] = me
            if mr > max_err_over_bound[cname]:
                max_err_over_bound[cname] = mr

        # Validate ggml-mulmat-q8
        drv.ggml_gemv_plan_run(plan_q8, w_ptr, x_ptr, y_ptr)
        errs = np.abs(y_buf.astype(np.float64) - refs)
        ok = bool(np.all(np.isfinite(y_buf)) and np.all(errs <= bounds))
        if not ok:
            failures += 1
        total_row_checks += M
        max_abs_err["ggml-mulmat-q8"] = max(max_abs_err["ggml-mulmat-q8"], float(np.max(errs)))
        max_err_over_bound["ggml-mulmat-q8"] = max(max_err_over_bound["ggml-mulmat-q8"], float(np.max(errs / bounds)))

        # Validate ggml-mulmat-f32-e2e on warm pair (against independent oracle of GGML NEON-quantized x)
        if plan_f32 is not None and j == 0:
            xf_j = xf_all[j * K : (j + 1) * K]
            qx_neon = np.empty(x_stride, dtype=np.uint8)
            drv.ggml_quantize_x_q8_0(xf_j.ctypes.data_as(ct.POINTER(ct.c_float)), qx_neon.ctypes.data, K)
            refs_e, sab_e, sae_e = gemv_oracle_np(ws, memoryview(qx_neon), M, K)
            bounds_e = gemv_row_fp32_bounds(nb, sab_e, sae_e)
            drv.ggml_gemv_plan_run(plan_f32, w_ptr, xf_j.ctypes.data, y_ptr)
            errs_e = np.abs(y_buf.astype(np.float64) - refs_e)
            ok_e = bool(np.all(np.isfinite(y_buf)) and np.all(errs_e <= bounds_e))
            if not ok_e:
                failures += 1
            total_row_checks += M
            max_abs_err["ggml-mulmat-f32-e2e"] = float(np.max(errs_e))
            max_err_over_bound["ggml-mulmat-f32-e2e"] = float(np.max(errs_e / bounds_e))

    if failures > 0:
        raise RuntimeError(f"Validation FAILED on {M}x{K} {condition}: {failures} failures!")

    return {
        "M": M,
        "K": K,
        "nb": nb,
        "condition": condition,
        "buffers": buffers,
        "weight_bytes_per_matrix": w_stride,
        "working_set_bytes": buffers * (w_stride + x_stride) + 4 * M,
        "sha256": digest,
        "total_output_row_checks": total_row_checks,
        "failures": failures,
        "max_abs_error": max_abs_err,
        "max_error_over_bound": max_err_over_bound,
    }


def run_native_and_validate(samples: int, min_ms: float, shapes: List[Tuple[int, int]]):
    handles, base_lib, drv, timer, direct_funcs = load_all_libraries()
    raw_rows = []
    val_summaries = []
    total_distinct_pairs = 0
    total_row_checks = 0

    for M, K in shapes:
        nb = K // QK4_0
        w_stride = M * nb * Q4_0_BLOCK_BYTES
        x_stride = nb * Q8_0_BLOCK_BYTES
        y_buf = np.zeros(M, dtype=np.float32)
        y_ptr = y_buf.ctypes.data_as(ct.POINTER(ct.c_float))

        plan_q8 = drv.ggml_gemv_plan_create(M, K, 0)
        plan_f32 = drv.ggml_gemv_plan_create(M, K, 1)

        try:
            for condition in ("warm", "rotating"):
                buffers = buffer_count_for(M, K, condition)
                qw, qx, xf_all, digest = generate_quantized_gemv_dataset(base_lib, M, K, buffers)
                ws_bytes = buffers * (w_stride + x_stride) + 4 * M
                print(
                    f"[validate] {M:6d}x{K:<5d} {condition:8s} bufs={buffers:3d} ws={ws_bytes/1048576:7.2f} MiB",
                    flush=True,
                )

                vsum = validate_gemv_dataset_all_pairs(
                    M, K, condition, buffers, qw, qx, xf_all, digest,
                    direct_funcs, drv, plan_q8, plan_f32 if condition == "warm" else None,
                )
                val_summaries.append(vsum)
                total_distinct_pairs += buffers
                total_row_checks += vsum["total_output_row_checks"]

                wp = (ct.c_void_p * buffers)(*(qw.ctypes.data + w_stride * j for j in range(buffers)))
                xp = (ct.c_void_p * buffers)(*(qx.ctypes.data + x_stride * j for j in range(buffers)))
                xfp = (ct.c_void_p * buffers)(*(xf_all.ctypes.data + 4 * K * j for j in range(buffers)))

                cands_to_run = list(NATIVE_KERNEL_NAMES)
                if condition == "warm":
                    cands_to_run.append("ggml-mulmat-f32-e2e")

                # Calibrate + warm up
                iters = {}
                for cname in cands_to_run:
                    if cname == "ggml-mulmat-q8":
                        t0 = timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_q8, wp, xp, y_ptr, M, buffers, 2)
                        iters[cname] = min(500000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_q8, wp, xp, y_ptr, M, buffers, min(iters[cname], 20))
                    elif cname == "ggml-mulmat-f32-e2e":
                        t0 = timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_f32, wp, xfp, y_ptr, M, buffers, 2)
                        iters[cname] = min(500000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_f32, wp, xfp, y_ptr, M, buffers, min(iters[cname], 20))
                    else:
                        fn = direct_funcs[cname]
                        t0 = timer.timed_batch_gemv(fn, wp, xp, y_ptr, M, K, buffers, 2)
                        iters[cname] = min(500000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        timer.timed_batch_gemv(fn, wp, xp, y_ptr, M, K, buffers, min(iters[cname], 20))

                # 15 interleaved randomized-order samples
                for s in range(samples):
                    order = list(cands_to_run)
                    random.Random(SEED + M * 13 + K * 7 + s + (0 if condition == "warm" else 999)).shuffle(order)
                    for cname in order:
                        if cname == "ggml-mulmat-q8":
                            ns = timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_q8, wp, xp, y_ptr, M, buffers, iters[cname])
                            scope = "kernel-only"
                        elif cname == "ggml-mulmat-f32-e2e":
                            ns = timer.timed_batch_ggml_plan(drv.ggml_gemv_plan_run, plan_f32, wp, xfp, y_ptr, M, buffers, iters[cname])
                            scope = "end-to-end-f32"
                        else:
                            ns = timer.timed_batch_gemv(direct_funcs[cname], wp, xp, y_ptr, M, K, buffers, iters[cname])
                            scope = "kernel-only"
                        raw_rows.append(dict(
                            candidate=cname,
                            scope=scope,
                            mode="fp32",
                            condition=condition,
                            M=M,
                            K=K,
                            nb=nb,
                            buffers=buffers,
                            weight_bytes=w_stride,
                            working_set_bytes=ws_bytes,
                            sha256=digest,
                            sample=s,
                            iterations=iters[cname],
                            ns_per_gemv=ns,
                            observed=timer.observed_result_gemv(),
                            timer="mach_absolute_time/batch",
                        ))

                f_rl = st.median([r["ns_per_gemv"] for r in raw_rows if r["candidate"] == "forth-rowloop" and r["M"] == M and r["K"] == K and r["condition"] == condition])
                f_f4 = st.median([r["ns_per_gemv"] for r in raw_rows if r["candidate"] == "forth-fused4" and r["M"] == M and r["K"] == K and r["condition"] == condition])
                c_f4 = st.median([r["ns_per_gemv"] for r in raw_rows if r["candidate"] == "c-fused4" and r["M"] == M and r["K"] == K and r["condition"] == condition])
                g_mm = st.median([r["ns_per_gemv"] for r in raw_rows if r["candidate"] == "ggml-mulmat-q8" and r["M"] == M and r["K"] == K and r["condition"] == condition])
                print(
                    f"[timed   ] {M:6d}x{K:<5d} {condition:8s} f_rl={f_rl:10.1f} f_f4={f_f4:10.1f} c_f4={c_f4:10.1f} ggml_mm={g_mm:10.1f} ns",
                    flush=True,
                )
        finally:
            drv.ggml_gemv_plan_destroy(plan_q8)
            drv.ggml_gemv_plan_destroy(plan_f32)

    # Separate overhead measurements: input quantization (quantize_row_q8_0) + GGML graph build/plan
    overhead_rows = []
    distinct_ks = sorted({K for _, K in shapes})
    for K in distinct_ks:
        rng = np.random.default_rng(SEED + 50000 + K)
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        xq = np.empty((K // QK4_0) * Q8_0_BLOCK_BYTES, dtype=np.uint8)
        t0 = timer.timed_batch_quant_q8(drv.ggml_quantize_x_q8_0, xf.ctypes.data_as(ct.POINTER(ct.c_float)), xq.ctypes.data, K, 5)
        iters_q = min(500000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
        timer.timed_batch_quant_q8(drv.ggml_quantize_x_q8_0, xf.ctypes.data_as(ct.POINTER(ct.c_float)), xq.ctypes.data, K, min(iters_q, 50))
        vals = [
            timer.timed_batch_quant_q8(drv.ggml_quantize_x_q8_0, xf.ctypes.data_as(ct.POINTER(ct.c_float)), xq.ctypes.data, K, iters_q)
            for _ in range(samples)
        ]
        vals.sort()
        q = st.quantiles(vals, n=4, method="inclusive")
        overhead_rows.append({
            "kind": "input_quantize_q8_0",
            "M": 1, "K": K, "samples": samples, "iterations": iters_q,
            "median_ns": st.median(vals), "min_ns": vals[0], "max_ns": vals[-1], "iqr_ns": q[2] - q[0],
        })

    for M, K in [(1, 32), (64, 512), (4096, 4096), (131072, 4096)]:
        for is_f32, label in ((0, "ggml_graph_build_plan_q8"), (1, "ggml_graph_build_plan_f32")):
            t0 = timer.timed_batch_ggml_build(drv.ggml_gemv_plan_create, drv.ggml_gemv_plan_destroy, M, K, is_f32, 5)
            iters_b = min(50000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
            vals = [
                timer.timed_batch_ggml_build(drv.ggml_gemv_plan_create, drv.ggml_gemv_plan_destroy, M, K, is_f32, iters_b)
                for _ in range(samples)
            ]
            vals.sort()
            q = st.quantiles(vals, n=4, method="inclusive")
            overhead_rows.append({
                "kind": label,
                "M": M, "K": K, "samples": samples, "iterations": iters_b,
                "median_ns": st.median(vals), "min_ns": vals[0], "max_ns": vals[-1], "iqr_ns": q[2] - q[0],
            })

    return raw_rows, {
        "total_conditions": len(val_summaries),
        "total_distinct_pairs_validated": total_distinct_pairs,
        "total_native_output_row_checks": total_row_checks,
        "all_passed": True,
        "conditions": val_summaries,
    }, overhead_rows


def run_forth_and_validate(samples: int, shapes: List[Tuple[int, int]]):
    handles, base_lib, _, _, _ = load_all_libraries()
    raw_rows = []
    forth_val_rows = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    for M, K in shapes:
        nb = K // QK4_0
        w_stride = M * nb * Q4_0_BLOCK_BYTES
        x_stride = nb * Q8_0_BLOCK_BYTES
        ws_bytes = w_stride + x_stride + 4 * M
        qw, qx, _, digest = generate_quantized_gemv_dataset(base_lib, M, K, 1)

        # Independent oracle reference for ALL M rows of this warm matrix
        refs, sab, sae = gemv_oracle_np(memoryview(qw), memoryview(qx), M, K)
        b_f32 = gemv_row_fp32_bounds(nb, sab, sae)
        b_f64_f32 = gemv_row_fp64_to_fp32_bounds(nb, sab, sae)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            data_path = td_path / "data.bin"
            with data_path.open("wb") as f:
                f.write(qw.data)
                f.write(qx.data)
            out_path = td_path / "y.bin"

            for engine in ("gforth", "gforth-fast"):
                words = [
                    ("gemv-forth-orch", "gemv-q4-q8-forth-orch", "fp32"),
                    ("gemv-forth-rowloop", "gemv-q4-q8-forth-rowloop", "fp32"),
                    ("gemv-forth-fused4", "gemv-q4-q8-forth-fused4", "fp32"),
                ]
                if M * K <= SCALAR_FORTH_MAX_MK:
                    words = [
                        ("gemv-scalar", "gemv-q4-q8-scalar", "fp64->fp32"),
                        ("gemv-opt", "gemv-q4-q8-opt", "fp64->fp32"),
                    ] + words

                for short_name, word, mode in words:
                    header = f"""include {ROOT / 'src/gemv-q4_0-q8_0.fs'}
include {ROOT / 'src/arm64/bind-gemv-q4_0-q8_0.fs'}
{w_stride + x_stride + 64} allocate throw dup 63 + 63 invert and constant inb
s" {data_path}" r/o open-file throw value fd-in
inb {w_stride + x_stride} fd-in read-file throw drop fd-in close-file throw
{4 * M + 64} allocate throw dup 63 + 63 invert and constant outb
: run-one ( -- ) inb inb {w_stride} + outb {M} {K} {word} ;
: obs-sum ( -- ) ( F: -- r ) 0e {M} 0 ?do outb i 4 * + sf@ f+ loop ;
: sample ( iters -- ) utime drop swap 0 ?do run-one loop utime drop swap - obs-sum f. . cr ;
"""
                    # Step 1: validate EVERY output row against independent oracle outside timed region
                    cal_iters = 1 if (M * K >= 1048576 or mode != "fp32" and M * K >= 65536) else max(1, min(100, 100000 // max(M * nb, 1)))
                    val_script = header + f"""run-one
s" {out_path}" w/o create-file throw value fd-out
outb {4 * M} fd-out write-file throw fd-out close-file throw
{cal_iters} sample
bye
"""
                    p = subprocess.run([engine, "-e", val_script], capture_output=True, text=True, env=env)
                    if p.returncode != 0:
                        raise RuntimeError(f"Gforth calibration/val failed ({engine}/{word} {M}x{K}): {p.stderr}")
                    y_got = np.frombuffer(out_path.read_bytes(), dtype="<f4")
                    assert len(y_got) == M
                    errs = np.abs(y_got.astype(np.float64) - refs)
                    b = b_f32 if mode == "fp32" else b_f64_f32
                    if not (bool(np.all(np.isfinite(y_got))) and bool(np.all(errs <= b))):
                        raise RuntimeError(f"Forth validation FAILED {engine}/{short_name} {M}x{K}: max_err={np.max(errs):.3e}")
                    forth_val_rows.append({
                        "M": M, "K": K, "candidate": f"{engine}/{short_name}", "mode": mode,
                        "sha256": digest, "rows_checked": M,
                        "max_abs_error": float(np.max(errs)),
                        "max_error_over_bound": float(np.max(errs / b)),
                        "passed": True,
                    })

                    elapsed_us = int(p.stdout.strip().splitlines()[-1].split()[-1])
                    iters = min(500000, max(1, int(20000 * cal_iters / max(elapsed_us, 1))))

                    run_script = header + (f"{iters} sample\n" * samples) + "bye\n"
                    p2 = subprocess.run([engine, "-e", run_script], capture_output=True, text=True, env=env)
                    if p2.returncode != 0:
                        raise RuntimeError(f"Gforth timing failed ({engine}/{word} {M}x{K}): {p2.stderr}")
                    lines = [ln.strip() for ln in p2.stdout.strip().splitlines() if ln.strip()]
                    assert len(lines) == samples, f"Expected {samples} lines, got {len(lines)}"
                    for s, line in enumerate(lines):
                        parts = line.split()
                        us = int(parts[-1])
                        raw_rows.append(dict(
                            candidate=f"{engine}/{short_name}",
                            scope="kernel-only",
                            mode=mode,
                            condition="warm",
                            M=M,
                            K=K,
                            nb=nb,
                            buffers=1,
                            weight_bytes=w_stride,
                            working_set_bytes=ws_bytes,
                            sha256=digest,
                            sample=s,
                            iterations=iters,
                            ns_per_gemv=1000.0 * us / iters,
                            observed=parts[0],
                            timer="Gforth utime/batch",
                        ))
                    med_ns = st.median([r["ns_per_gemv"] for r in raw_rows[-samples:]])
                    print(f"[forth   ] {M:6d}x{K:<5d} {engine:11s}/{short_name:18s} iters={iters:6d} med={med_ns:11.1f} ns", flush=True)

    return raw_rows, forth_val_rows


def summarize(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, int, int], List[Dict[str, object]]] = {}
    for r in raw_rows:
        groups.setdefault((str(r["candidate"]), str(r["condition"]), int(r["M"]), int(r["K"])), []).append(r)

    output = []
    for (name, cond, M, K), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2] * kv[0][3], kv[0][2], kv[0][0])):
        nb = K // QK4_0
        w_bytes = M * nb * Q4_0_BLOCK_BYTES
        x_bytes = nb * Q8_0_BLOCK_BYTES
        y_bytes = 4 * M
        total_io_bytes = w_bytes + x_bytes + y_bytes
        vals = sorted(float(r["ns_per_gemv"]) for r in rows)
        med = st.median(vals)
        q = st.quantiles(vals, n=4, method="inclusive") if len(vals) > 1 else [med, med, med]
        output.append(dict(
            candidate=name,
            scope=rows[0]["scope"],
            mode=rows[0]["mode"],
            condition=cond,
            M=M,
            K=K,
            nb=nb,
            buffers=int(rows[0]["buffers"]),
            weight_bytes=w_bytes,
            total_io_bytes=total_io_bytes,
            working_set_bytes=int(rows[0]["working_set_bytes"]),
            samples=len(rows),
            iterations=int(rows[0]["iterations"]),
            median_ns=med,
            min_ns=vals[0],
            max_ns=vals[-1],
            iqr_ns=q[2] - q[0],
            ns_per_row=med / M,
            rows_per_sec=M / (med * 1e-9),
            weight_elems_per_sec=(M * K) / (med * 1e-9),
            effective_weight_gbs=w_bytes / med,
            effective_io_gbs=total_io_bytes / med,
            effective_int8_gops=(2.0 * M * K) / med,
        ))

    lookup = {(r["candidate"], r["condition"], r["M"], r["K"]): r["median_ns"] for r in output}
    for r in output:
        for other, key in (
            ("c-rowloop", "relative_c_rowloop"),
            ("c-fused4", "relative_c_fused4"),
            ("ggml-vecdot-loop", "relative_ggml_vecdot"),
            ("ggml-mulmat-q8", "relative_ggml_mulmat_q8"),
        ):
            base = lookup.get((other, r["condition"], r["M"], r["K"]))
            if base and r["mode"] == "fp32" and r["scope"] == "kernel-only":
                r[key] = base / r["median_ns"]
            else:
                r[key] = ""
    return output


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--min-ms", type=float, default=15.0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_checksums = archive_checksums()
    pre_proc = snapshot_processes()

    nat_raw, nat_val, overhead_rows = run_native_and_validate(args.samples, args.min_ms, SHAPES)
    forth_raw, forth_val = run_forth_and_validate(args.samples, SHAPES)

    all_raw = nat_raw + forth_raw
    post_proc = snapshot_processes()
    post_checksums = archive_checksums()
    archives_unchanged = (pre_checksums == post_checksums)
    if not archives_unchanged:
        raise RuntimeError("ERROR: Earlier experiment archives changed during run!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_cmd(["git", "status", "--short"]),
        "hostname": platform.node(),
        "os": platform.platform(),
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "hw_perflevel0_physicalcpu": run_cmd(["sysctl", "-n", "hw.perflevel0.physicalcpu"]),
        "hw_perflevel1_physicalcpu": run_cmd(["sysctl", "-n", "hw.perflevel1.physicalcpu"]),
        "arm_features": {
            "FEAT_DotProd": run_cmd(["sysctl", "-n", "hw.optional.arm.FEAT_DotProd"]),
            "FEAT_FP16": run_cmd(["sysctl", "-n", "hw.optional.arm.FEAT_FP16"]),
            "FEAT_I8MM": run_cmd(["sysctl", "-n", "hw.optional.arm.FEAT_I8MM"]),
            "FEAT_SME": run_cmd(["sysctl", "-n", "hw.optional.arm.FEAT_SME"]),
        },
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "binaries_sha256": {
            "libforth_q4q8.dylib": sha256_file(BUILD / "libforth_q4q8.dylib"),
            "libforth_gemv_q4q8.dylib": sha256_file(BUILD / "libforth_gemv_q4q8.dylib"),
            "libc_gemv_q4q8.dylib": sha256_file(BUILD / "libc_gemv_q4q8.dylib"),
            "libggml_gemv_driver.dylib": sha256_file(BUILD / "libggml_gemv_driver.dylib"),
            "libtimer_gemv_q4q8.dylib": sha256_file(BUILD / "libtimer_gemv_q4q8.dylib"),
            "libggml-cpu.dylib": sha256_file(GGML_CPU),
            "libggml-base.dylib": sha256_file(GGML_BASE),
        },
        "luallm_mcp_note": "No callable luaLLM lifecycle tools present in session tool catalog; no model leased or running.",
        "process_snapshot_before": pre_proc,
        "process_snapshot_after": post_proc,
        "previous_archives_unchanged": archives_unchanged,
        "previous_archive_sha256": post_checksums,
        "separate_overhead_benchmarks": overhead_rows,
    }

    val_report = {
        "native": nat_val,
        "forth_warm": {
            "total_configs": len(forth_val),
            "total_output_row_checks": sum(r["rows_checked"] for r in forth_val),
            "all_passed": all(r["passed"] for r in forth_val),
            "rows": forth_val,
        },
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    (OUT / "benchmark-buffer-validation.json").write_text(json.dumps(val_report, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    print(f"\nDONE! Saved {len(all_raw)} raw samples to {OUT}. Previous archives unchanged={archives_unchanged}", flush=True)


if __name__ == "__main__":
    main()
