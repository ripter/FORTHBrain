"""Experiment 003A benchmark runner & full validator for parallel CPU Q4_0 x Q8_0 GEMV.

Measures (15 samples per final configuration):
  1. Independent synchronization, lifecycle, temporary-worker, and 256 MiB read-only
     memory bandwidth benchmarks -> synchronization-results.csv
  2. Parallel GEMV scaling across worker counts T in {1, 2, 4, 6, 8, 12, 16}:
       - Pure-Forth persistent pool (gforth-fast, src/parallel-gemv-q4_0-q8_0.fs):
         forth-pool/rowloop, forth-pool/fused2, forth-pool/fused4
         (hybrid spin=5000 across all shapes/T, plus pure blocking spin=0 on key shapes)
       - Independent C persistent pool (reference/parallel-gemv-c.c):
         c-pool/rowloop, c-pool/fused2, c-pool/fused4 (hybrid spin=5000)
       - Actual pinned GGML persistent threadpool (reference/ggml-parallel-driver.c):
         ggml-mt-q8 (prequantized Q8_0) and ggml-mt-f32-e2e (end-to-end F32 activation)
     across 10 warm shapes + 6 rotating shapes.
  3. Complete benchmark-buffer validation of EVERY distinct timed (W, x) pair and
     EVERY output row y[0..M-1] against tests/oracle_gemv_q4_0_q8_0.py outside timed regions.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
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
from tests.oracle_gemv_q4_0_q8_0 import gemv_oracle_np, gemv_row_fp32_bounds

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("003a-parallel-gemv")
GGML_CPU = Path(os.environ.get("GGML_CPU_LIB", str(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib")))
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B03A

WORKERS = [1, 2, 4, 6, 8, 12, 16]

WARM_SHAPES: List[Tuple[int, int]] = [
    (64, 512),
    (256, 256),
    (1024, 1024),
    (1024, 4096),
    (4096, 4096),
    (4097, 4096),
    (14336, 4096),
    (4096, 14336),
    (32768, 4096),
    (131072, 4096),
]

# Key shapes also benchmarked with rotating matrices (bounded working sets)
ROTATING_SHAPES: Dict[Tuple[int, int], int] = {
    (1024, 4096): 16,    # 36.0 MiB
    (4096, 4096): 7,     # 63.0 MiB
    (14336, 4096): 2,    # 63.0 MiB
    (4096, 14336): 2,    # 63.0 MiB
    (32768, 4096): 2,    # 144.0 MiB
    (131072, 4096): 2,   # 576.0 MiB
}

# Shapes where pure-blocking (spin=0) Forth pool is ALSO measured alongside hybrid (spin=5000)
BLOCKING_COMPARE_SHAPES = {(64, 512), (1024, 4096), (4096, 4096), (14336, 4096), (131072, 4096)}

# Shapes where GGML end-to-end F32 activation path is ALSO timed across T in {1, 4, 8, 12}
E2E_SHAPES = {(4096, 4096), (14336, 4096), (4096, 14336), (131072, 4096)}
E2E_WORKERS = {1, 4, 8, 12}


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
    for d in (
        "experiments/001-dot-product",
        "experiments/001a-validation",
        "experiments/002-quantized-dot-product",
        "experiments/003-matrix-vector",
    ):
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


def load_libs():
    base = ct.CDLL(str(GGML_BASE))
    base.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]

    c_par = ct.CDLL(str(BUILD / "libparallel_gemv_c.dylib"))
    c_par.c_pool_create.argtypes = [ct.c_size_t, ct.c_int, ct.c_int]
    c_par.c_pool_create.restype = ct.c_void_p
    c_par.c_pool_destroy.argtypes = [ct.c_void_p]
    c_par.c_pool_gemv.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_int]
    c_par.c_pool_gemv.restype = ct.c_int
    c_par.timed_batch_c_pool_gemv.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_size_t, ct.c_size_t,
    ]
    c_par.timed_batch_c_pool_gemv.restype = ct.c_double
    c_par.timed_batch_c_pool_empty.argtypes = [ct.c_void_p, ct.c_size_t]
    c_par.timed_batch_c_pool_empty.restype = ct.c_double
    c_par.timed_c_pool_create_destroy.argtypes = [ct.c_size_t, ct.c_int, ct.c_int, ct.c_size_t]
    c_par.timed_c_pool_create_destroy.restype = ct.c_double
    c_par.c_pool_measure_read_bw_gbs.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t]
    c_par.c_pool_measure_read_bw_gbs.restype = ct.c_double
    c_par.c_pool_observed.restype = ct.c_double

    ggml_mt = ct.CDLL(str(BUILD / "libggml_parallel_driver.dylib"))
    ggml_mt.ggml_mt_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_int]
    ggml_mt.ggml_mt_plan_create.restype = ct.c_void_p
    ggml_mt.ggml_mt_plan_run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_float)]
    ggml_mt.ggml_mt_plan_destroy.argtypes = [ct.c_void_p]
    ggml_mt.timed_batch_ggml_mt.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    ggml_mt.timed_batch_ggml_mt.restype = ct.c_double
    ggml_mt.timed_ggml_threadpool_create_destroy.argtypes = [ct.c_int, ct.c_size_t]
    ggml_mt.timed_ggml_threadpool_create_destroy.restype = ct.c_double
    ggml_mt.ggml_mt_observed.restype = ct.c_double

    ggml_drv = ct.CDLL(str(BUILD / "libggml_gemv_driver.dylib"))
    ggml_drv.ggml_quantize_x_q8_0.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t]

    return [base, c_par, ggml_mt, ggml_drv], base, c_par, ggml_mt, ggml_drv


def generate_dataset(base_lib, M: int, K: int, buffers: int):
    nb = K // QK4_0
    w_stride = M * nb * Q4_0_BLOCK_BYTES
    x_stride = nb * Q8_0_BLOCK_BYTES
    rng = np.random.default_rng(SEED + M * 1013 + K * 41 + buffers)
    qw = np.empty(buffers * w_stride, dtype=np.uint8)
    qx = np.empty(buffers * x_stride, dtype=np.uint8)
    xf_all = np.empty(buffers * K, dtype=np.float32)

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


def stats_row(vals: List[float]):
    s = sorted(vals)
    med = st.median(s)
    q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
    return med, s[0], s[-1], q[2] - q[0]


def run_sync_and_bw_benchmarks(samples: int, base_lib, c_par, ggml_mt):
    """Measure pool lifecycle, empty-task sync overhead, temporary workers, and 256 MiB read BW."""
    sync_rows = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    # 1. C pool & GGML threadpool create/destroy + C empty-task sync
    for nw in WORKERS:
        if nw > 1:
            vals_cd = [c_par.timed_c_pool_create_destroy(nw, 5000, 0, 5) for _ in range(samples)]
            med, mn, mx, iqr = stats_row(vals_cd)
            sync_rows.append(dict(benchmark="c_pool_create_destroy", workers=nw, sync_mode="hybrid_5000", shape="", samples=samples, median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=""))

            vals_gd = [ggml_mt.timed_ggml_threadpool_create_destroy(nw, 5) for _ in range(samples)]
            med, mn, mx, iqr = stats_row(vals_gd)
            sync_rows.append(dict(benchmark="ggml_threadpool_create_destroy", workers=nw, sync_mode="ggml_default_poll50", shape="", samples=samples, median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=""))

        for spin, smode in ((0, "blocking"), (5000, "hybrid_5000")):
            p = c_par.c_pool_create(nw, spin, 0)
            c_par.timed_batch_c_pool_empty(p, 50)
            t0 = c_par.timed_batch_c_pool_empty(p, 20)
            iters = min(50000, max(50, int(10e6 / max(t0, 1.0))))
            vals = [c_par.timed_batch_c_pool_empty(p, iters) for _ in range(samples)]
            c_par.c_pool_destroy(p)
            med, mn, mx, iqr = stats_row(vals)
            sync_rows.append(dict(benchmark="c_empty_dispatch", workers=nw, sync_mode=smode, shape="", samples=samples, median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=f"iters={iters}"))

    # 2. Pure-Forth pool create/destroy & empty-task sync (blocking & hybrid)
    sc_sync = [
        f"include {ROOT / 'src/parallel-gemv-q4_0-q8_0.fs'}",
        ": meas-cd ( nw iters -- us ) utime drop >r 0 do dup pool-init pool-destroy loop drop utime drop r> - ;",
        ": meas-em ( iters -- us ) utime drop swap 0 do pool-dispatch-empty loop utime drop swap - ;",
    ]
    for nw in WORKERS:
        if nw > 1:
            sc_sync.append(f'5000 pool-set-spin {samples} 0 do ." CD {nw} " {nw} 3 meas-cd . cr loop')
        for spin, smode in ((0, "blocking"), (5000, "hybrid_5000")):
            iters = 5000 if (nw == 1 or (spin == 5000 and nw <= 12)) else 200
            sc_sync.append(f"{spin} pool-set-spin {nw} pool-init")
            sc_sync.append("20 meas-em drop")
            sc_sync.append(f'{samples} 0 do ." EM {nw} {smode} {iters} " {iters} meas-em . cr loop')
            sc_sync.append("pool-destroy")
    sc_sync.append("bye")
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "sync.fs"
        sp.write_text("\n".join(sc_sync) + "\n")
        pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180, check=True)
    cd_buckets: Dict[int, List[float]] = {}
    em_buckets: Dict[Tuple[int, str, int], List[float]] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "CD":
            cd_buckets.setdefault(int(parts[1]), []).append(1000.0 * int(parts[2]) / 3.0)
        elif parts[0] == "EM":
            em_buckets.setdefault((int(parts[1]), parts[2], int(parts[3])), []).append(1000.0 * int(parts[4]) / int(parts[3]))
    for nw, vals in sorted(cd_buckets.items()):
        med, mn, mx, iqr = stats_row(vals)
        sync_rows.append(dict(benchmark="forth_pool_create_destroy", workers=nw, sync_mode="hybrid_5000", shape="", samples=len(vals), median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=""))
    for (nw, smode, iters), vals in sorted(em_buckets.items()):
        med, mn, mx, iqr = stats_row(vals)
        sync_rows.append(dict(benchmark="forth_empty_dispatch", workers=nw, sync_mode=smode, shape="", samples=len(vals), median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=f"iters={iters}"))

    # 3. Candidate B: Temporary per-call worker execution (spawn+join per GEMV) at T=4, 8
    for M, K in [(64, 512), (1024, 1024), (4096, 4096), (14336, 4096)]:
        qw, qx, _, _ = generate_dataset(base_lib, M, K, 1)
        w_bytes = len(qw)
        with tempfile.TemporaryDirectory() as td:
            dp = Path(td) / "d.bin"
            dp.write_bytes(qw.tobytes() + qx.tobytes())
            sc_t = [
                f"include {ROOT / 'src/parallel-gemv-q4_0-q8_0.fs'}",
                f"{len(qw)+len(qx)+64} allocate throw dup 63 + 63 invert and constant inb",
                f's" {dp}" r/o open-file throw value fd',
                f"inb {len(qw)+len(qx)} fd read-file throw drop fd close-file throw",
                f"{4*M+64} allocate throw dup 63 + 63 invert and constant outb",
                f": run-temp ( nw iters -- us ) {{ nw iters }} utime drop iters 0 do inb inb {w_bytes} + outb {M} {K} nw ['] gemv-q4-q8-forth-fused4 gemv-q4-q8-temp-workers loop utime drop swap - ;",
            ]
            iters_t = 3 if M >= 4096 else 10
            for nw in (4, 8):
                sc_t.append(f"{nw} 2 run-temp drop")
                sc_t.append(f'{samples} 0 do ." TW {nw} {iters_t} " {nw} {iters_t} run-temp . cr loop')
            sc_t.append("bye")
            sp = Path(td) / "tw.fs"
            sp.write_text("\n".join(sc_t) + "\n")
            pr = subprocess.run(["gforth-fast", str(sp)], capture_output=True, text=True, env=env, timeout=180, check=True)
        tw_b: Dict[int, List[float]] = {}
        for ln in pr.stdout.strip().splitlines():
            parts = ln.split()
            if parts and parts[0] == "TW":
                tw_b.setdefault(int(parts[1]), []).append(1000.0 * int(parts[3]) / int(parts[2]))
        for nw, vals in sorted(tw_b.items()):
            med, mn, mx, iqr = stats_row(vals)
            sync_rows.append(dict(benchmark="forth_temp_workers_fused4", workers=nw, sync_mode="spawn_join_per_call", shape=f"{M}x{K}", samples=len(vals), median_ns=med, min_ns=mn, max_ns=mx, iqr_ns=iqr, extra_metric=""))

    # 4. Independent 256 MiB multi-threaded read-only memory bandwidth reference (QoS=0 and QoS=1)
    bw_buf = np.ones(256 * 1024 * 1024, dtype=np.uint8)
    for qos in (0, 1):
        for nw in WORKERS:
            p = c_par.c_pool_create(nw, 5000, qos)
            c_par.c_pool_measure_read_bw_gbs(p, bw_buf.ctypes.data, len(bw_buf), 2)
            gbs_vals = [c_par.c_pool_measure_read_bw_gbs(p, bw_buf.ctypes.data, len(bw_buf), 4) for _ in range(samples)]
            c_par.c_pool_destroy(p)
            ns_vals = [len(bw_buf) / g for g in gbs_vals]
            med_ns, mn_ns, mx_ns, iqr_ns = stats_row(ns_vals)
            med_gbs = len(bw_buf) / med_ns
            sync_rows.append(dict(
                benchmark=f"read_bw_256MiB_qos{qos}", workers=nw, sync_mode="hybrid_5000",
                shape="256MiB", samples=samples, median_ns=med_ns, min_ns=mn_ns, max_ns=mx_ns, iqr_ns=iqr_ns,
                extra_metric=f"read_gbs={med_gbs:.2f}",
            ))
    print(f"[sync/bw ] collected {len(sync_rows)} infrastructure benchmark rows", flush=True)
    return sync_rows


def run_forth_shape_sweep(
    M: int, K: int, condition: str, buffers: int,
    qw: np.ndarray, qx: np.ndarray, digest: str,
    refs_list: List[np.ndarray], bounds_list: List[np.ndarray],
    samples: int, min_ms: float, include_blocking: bool,
):
    """Run all worker counts & kernels for one (M, K, condition) in ONE persistent Gforth process.
    Also validates EVERY distinct pair's output rows against independent oracle outside timed loop!
    """
    nb = K // QK4_0
    w_stride = M * nb * Q4_0_BLOCK_BYTES
    x_stride = nb * Q8_0_BLOCK_BYTES
    ws_bytes = buffers * (w_stride + x_stride) + 4 * M
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    kernels = [
        ("forth-pool/rowloop", "gemv-q4-q8-forth-rowloop"),
        ("forth-pool/fused2", "gemv-q4-q8-forth-fused2"),
        ("forth-pool/fused4", "gemv-q4-q8-forth-fused4"),
    ]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_path = td_path / "in.bin"
        with in_path.open("wb") as f:
            f.write(qw.data)
            f.write(qx.data)
        val_out_path = td_path / "val_out.bin"

        total_in = len(qw) + len(qx)
        w_total = len(qw)
        lines = [
            f"include {ROOT / 'src/parallel-gemv-q4_0-q8_0.fs'}",
            f"{total_in + 64} allocate throw dup 63 + 63 invert and constant inb",
            f's" {in_path}" r/o open-file throw value fd-in',
            f"inb {total_in} fd-in read-file throw drop fd-in close-file throw",
            f"{4 * M + 64} allocate throw dup 63 + 63 invert and constant outb",
            f": run-j ( j -- ) dup {w_stride} * inb + swap {x_stride} * inb {w_total} + + outb {M} {K} pool-gemv ;",
            f": obs-sum ( -- ) ( F: -- r ) 0e {M} 0 ?do outb i 4 * + sf@ f+ loop ;",
            f": sample-batch ( iters -- ) utime drop swap 0 ?do i {buffers} mod run-j loop utime drop swap - obs-sum f. . cr ;",
        ]

        # 1. Validate EVERY distinct buffer pair (0..buffers-1) across all 3 kernels at T=8 outside timed loop
        lines.append(f's" {val_out_path}" w/o create-file throw value fd-v')
        lines.append("5000 pool-set-spin 8 pool-init")
        val_order = []
        for cname, word in kernels:
            lines.append(f"' {word} pool-set-kernel")
            for j in range(buffers):
                lines.append(f"{j} run-j outb {4 * M} fd-v write-file throw")
                val_order.append((cname, j))
        lines.append("pool-destroy fd-v close-file throw")

        # 2. Calibrate & collect 15 samples for each (sync_mode, nw, kernel)
        # Estimate rough single-call us for clean iteration counts targeting >= min_ms
        # Single-core fused4 ~ M*K / 52000 us; scale conservatively by nw
        est_1t_us = max(1.0, (M * K) / 50000.0)
        run_meta = []

        def emit_cfg(sync_tag: str, spin: int, nw: int, cname: str, word: str):
            est_us = max(1.5, est_1t_us / min(nw, 5))
            iters = min(50000, max(1, int((min_ms * 1000.0) / est_us)))
            if M >= 131072 and nw == 1:
                iters = 2
            elif M >= 131072:
                iters = max(4, min(12, iters))
            cand_label = cname if sync_tag == "hybrid" else f"{cname}-blocking"
            lines.append(f"' {word} pool-set-kernel")
            lines.append(f"2 0 do i {buffers} mod run-j loop")
            lines.append(f'{samples} 0 do ." S {cand_label} {sync_tag} {nw} {iters} " {iters} sample-batch loop')
            run_meta.append((cand_label, sync_tag, nw, iters))

        # Hybrid (spin=5000): all 7 worker counts x all 3 kernels
        for nw in WORKERS:
            lines.append(f"5000 pool-set-spin {nw} pool-init")
            for cname, word in kernels:
                emit_cfg("hybrid", 5000, nw, cname, word)
            lines.append("pool-destroy")

        # Pure blocking (spin=0): on selected shapes for fused4 across T in {2, 4, 8, 12, 16}
        if include_blocking:
            for nw in (2, 4, 8, 12, 16):
                lines.append(f"0 pool-set-spin {nw} pool-init")
                emit_cfg("blocking", 0, nw, "forth-pool/fused4", "gemv-q4-q8-forth-fused4")
                lines.append("pool-destroy")

        lines.append("bye")
        sc_path = td_path / "sweep.fs"
        sc_path.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["gforth-fast", str(sc_path)], capture_output=True, text=True, env=env, timeout=300)
        if pr.returncode != 0:
            raise RuntimeError(f"Gforth sweep failed ({M}x{K} {condition}):\n{pr.stderr}\n{pr.stdout[-500:]}")

        # Verify EVERY validated output row against independent oracle!
        raw_val = val_out_path.read_bytes()
        assert len(raw_val) == len(val_order) * 4 * M
        pos = 0
        forth_max_err = {c: 0.0 for c, _ in kernels}
        forth_max_ratio = {c: 0.0 for c, _ in kernels}
        forth_rows_checked = 0
        for cname, j in val_order:
            got = np.frombuffer(raw_val[pos : pos + 4 * M], dtype="<f4")
            pos += 4 * M
            errs = np.abs(got.astype(np.float64) - refs_list[j])
            b = bounds_list[j]
            if not (bool(np.all(np.isfinite(got))) and bool(np.all(errs <= b))):
                raise RuntimeError(f"Forth pool validation FAILED {cname} {M}x{K} {condition} pair={j}: max_err={np.max(errs):.3e}")
            forth_max_err[cname] = max(forth_max_err[cname], float(np.max(errs)))
            forth_max_ratio[cname] = max(forth_max_ratio[cname], float(np.max(errs / b)))
            forth_rows_checked += M

        # Parse sample lines
        raw_rows = []
        sample_idx: Dict[Tuple[str, int], int] = {}
        for ln in pr.stdout.strip().splitlines():
            parts = ln.split()
            if not parts or parts[0] != "S":
                continue
            cand_label = parts[1]
            sync_tag = parts[2]
            nw = int(parts[3])
            iters = int(parts[4])
            obs = parts[5]
            us = int(parts[6])
            s = sample_idx.get((cand_label, nw), 0)
            sample_idx[(cand_label, nw)] = s + 1
            raw_rows.append(dict(
                candidate=cand_label,
                scope="kernel-only",
                sync_mode=sync_tag,
                mode="fp32",
                condition=condition,
                M=M,
                K=K,
                nb=nb,
                workers=nw,
                buffers=buffers,
                weight_bytes=w_stride,
                working_set_bytes=ws_bytes,
                sha256=digest,
                sample=s,
                iterations=iters,
                ns_per_gemv=1000.0 * us / iters,
                observed=obs,
                timer="Gforth utime/batch",
            ))

    return raw_rows, forth_rows_checked, forth_max_err, forth_max_ratio


def run_all_benchmarks(samples: int, min_ms: float):
    handles, base_lib, c_par, ggml_mt, ggml_drv = load_libs()

    sync_rows = run_sync_and_bw_benchmarks(samples, base_lib, c_par, ggml_mt)

    raw_rows = []
    val_conditions = []
    total_pairs_validated = 0
    total_row_checks = 0

    configs: List[Tuple[int, int, str, int]] = []
    for M, K in WARM_SHAPES:
        configs.append((M, K, "warm", 1))
        if (M, K) in ROTATING_SHAPES:
            configs.append((M, K, "rotating", ROTATING_SHAPES[(M, K)]))

    for M, K, condition, buffers in configs:
        nb = K // QK4_0
        w_stride = M * nb * Q4_0_BLOCK_BYTES
        x_stride = nb * Q8_0_BLOCK_BYTES
        ws_bytes = buffers * (w_stride + x_stride) + 4 * M

        qw, qx, xf_all, digest = generate_dataset(base_lib, M, K, buffers)
        print(f"\n[dataset ] {M:6d}x{K:<5d} {condition:8s} bufs={buffers:2d} ws={ws_bytes/1048576:6.2f} MiB", flush=True)

        # Independent oracle for EVERY distinct (W_j, x_j) pair
        w_mv, x_mv = memoryview(qw), memoryview(qx)
        refs_list = []
        bounds_list = []
        for j in range(buffers):
            refs, sab, sae = gemv_oracle_np(
                w_mv[j * w_stride : (j + 1) * w_stride],
                x_mv[j * x_stride : (j + 1) * x_stride],
                M, K,
            )
            refs_list.append(refs)
            bounds_list.append(gemv_row_fp32_bounds(nb, sab, sae))

        wp = (ct.c_void_p * buffers)(*(qw.ctypes.data + w_stride * j for j in range(buffers)))
        xp = (ct.c_void_p * buffers)(*(qx.ctypes.data + x_stride * j for j in range(buffers)))
        xfp = (ct.c_void_p * buffers)(*(xf_all.ctypes.data + 4 * K * j for j in range(buffers)))
        y_buf = np.empty(M, dtype=np.float32)
        y_ptr = y_buf.ctypes.data_as(ct.POINTER(ct.c_float))

        # Validate C pool (all 3 kernels at T=8) & GGML persistent pool (T=8) on EVERY distinct pair!
        c_max_err = {}
        c_max_ratio = {}
        cond_row_checks = 0

        cp_val = c_par.c_pool_create(8, 5000, 0)
        try:
            for cname, kid in (("c-pool/rowloop", 0), ("c-pool/fused2", 1), ("c-pool/fused4", 2)):
                me, mr = 0.0, 0.0
                for j in range(buffers):
                    rc = c_par.c_pool_gemv(cp_val, qw.ctypes.data + j * w_stride, qx.ctypes.data + j * x_stride, y_ptr, M, K, kid)
                    assert rc == 0
                    errs = np.abs(y_buf.astype(np.float64) - refs_list[j])
                    b = bounds_list[j]
                    if not (bool(np.all(np.isfinite(y_buf))) and bool(np.all(errs <= b))):
                        raise RuntimeError(f"C pool validation FAILED {cname} {M}x{K} {condition} pair={j}")
                    me = max(me, float(np.max(errs)))
                    mr = max(mr, float(np.max(errs / b)))
                    cond_row_checks += M
                c_max_err[cname] = me
                c_max_ratio[cname] = mr
        finally:
            c_par.c_pool_destroy(cp_val)

        gp_val = ggml_mt.ggml_mt_plan_create(M, K, 8, 0)
        try:
            me, mr = 0.0, 0.0
            for j in range(buffers):
                ggml_mt.ggml_mt_plan_run(gp_val, qw.ctypes.data + j * w_stride, qx.ctypes.data + j * x_stride, y_ptr)
                errs = np.abs(y_buf.astype(np.float64) - refs_list[j])
                b = bounds_list[j]
                if not (bool(np.all(np.isfinite(y_buf))) and bool(np.all(errs <= b))):
                    raise RuntimeError(f"GGML MT validation FAILED {M}x{K} {condition} pair={j}")
                me = max(me, float(np.max(errs)))
                mr = max(mr, float(np.max(errs / b)))
                cond_row_checks += M
            c_max_err["ggml-mt-q8"] = me
            c_max_ratio["ggml-mt-q8"] = mr
        finally:
            ggml_mt.ggml_mt_plan_destroy(gp_val)

        # Validate GGML F32 end-to-end when applicable
        if condition == "warm" and (M, K) in E2E_SHAPES:
            qx_neon = np.empty(x_stride, dtype=np.uint8)
            ggml_drv.ggml_quantize_x_q8_0(xf_all.ctypes.data_as(ct.POINTER(ct.c_float)), qx_neon.ctypes.data, K)
            refs_e, sab_e, sae_e = gemv_oracle_np(w_mv[:w_stride], memoryview(qx_neon), M, K)
            be = gemv_row_fp32_bounds(nb, sab_e, sae_e)
            gp_f = ggml_mt.ggml_mt_plan_create(M, K, 8, 1)
            try:
                ggml_mt.ggml_mt_plan_run(gp_f, qw.ctypes.data, xf_all.ctypes.data, y_ptr)
                errs_e = np.abs(y_buf.astype(np.float64) - refs_e)
                assert bool(np.all(np.isfinite(y_buf)) and np.all(errs_e <= be))
                c_max_err["ggml-mt-f32-e2e"] = float(np.max(errs_e))
                c_max_ratio["ggml-mt-f32-e2e"] = float(np.max(errs_e / be))
                cond_row_checks += M
            finally:
                ggml_mt.ggml_mt_plan_destroy(gp_f)

        # Time C persistent pool + GGML persistent threadpool across all 7 worker counts
        for nw in WORKERS:
            cp = c_par.c_pool_create(nw, 5000, 0)
            gp = ggml_mt.ggml_mt_plan_create(M, K, nw, 0)
            gp_f32 = ggml_mt.ggml_mt_plan_create(M, K, nw, 1) if (condition == "warm" and (M, K) in E2E_SHAPES and nw in E2E_WORKERS) else None
            try:
                c_cands = [("c-pool/rowloop", 0), ("c-pool/fused2", 1), ("c-pool/fused4", 2)] if condition == "warm" else [("c-pool/rowloop", 0), ("c-pool/fused2", 1), ("c-pool/fused4", 2)]
                cand_list = [c[0] for c in c_cands] + ["ggml-mt-q8"]
                if gp_f32 is not None:
                    cand_list.append("ggml-mt-f32-e2e")
                kid_map = dict(c_cands)

                # Calibrate
                iters = {}
                for cname in cand_list:
                    if cname == "ggml-mt-q8":
                        t0 = ggml_mt.timed_batch_ggml_mt(gp, wp, xp, y_ptr, M, buffers, 2)
                        iters[cname] = min(200000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        ggml_mt.timed_batch_ggml_mt(gp, wp, xp, y_ptr, M, buffers, min(iters[cname], 10))
                    elif cname == "ggml-mt-f32-e2e":
                        t0 = ggml_mt.timed_batch_ggml_mt(gp_f32, wp, xfp, y_ptr, M, buffers, 2)
                        iters[cname] = min(200000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        ggml_mt.timed_batch_ggml_mt(gp_f32, wp, xfp, y_ptr, M, buffers, min(iters[cname], 10))
                    else:
                        kid = kid_map[cname]
                        t0 = c_par.timed_batch_c_pool_gemv(cp, wp, xp, y_ptr, M, K, kid, buffers, 2)
                        iters[cname] = min(200000, max(1, int(min_ms * 1e6 / max(t0, 1.0))))
                        c_par.timed_batch_c_pool_gemv(cp, wp, xp, y_ptr, M, K, kid, buffers, min(iters[cname], 10))

                # 15 interleaved randomized-order samples
                for s in range(samples):
                    order = list(cand_list)
                    random.Random(SEED + M * 19 + K * 7 + nw * 3 + s).shuffle(order)
                    for cname in order:
                        if cname == "ggml-mt-q8":
                            ns = ggml_mt.timed_batch_ggml_mt(gp, wp, xp, y_ptr, M, buffers, iters[cname])
                            obs = ggml_mt.ggml_mt_observed()
                            scope, smode = "kernel-only", "ggml_poll50"
                        elif cname == "ggml-mt-f32-e2e":
                            ns = ggml_mt.timed_batch_ggml_mt(gp_f32, wp, xfp, y_ptr, M, buffers, iters[cname])
                            obs = ggml_mt.ggml_mt_observed()
                            scope, smode = "end-to-end-f32", "ggml_poll50"
                        else:
                            ns = c_par.timed_batch_c_pool_gemv(cp, wp, xp, y_ptr, M, K, kid_map[cname], buffers, iters[cname])
                            obs = c_par.c_pool_observed()
                            scope, smode = "kernel-only", "hybrid"
                        raw_rows.append(dict(
                            candidate=cname,
                            scope=scope,
                            sync_mode=smode,
                            mode="fp32",
                            condition=condition,
                            M=M,
                            K=K,
                            nb=nb,
                            workers=nw,
                            buffers=buffers,
                            weight_bytes=w_stride,
                            working_set_bytes=ws_bytes,
                            sha256=digest,
                            sample=s,
                            iterations=iters[cname],
                            ns_per_gemv=ns,
                            observed=obs,
                            timer="mach_absolute_time/batch",
                        ))
            finally:
                c_par.c_pool_destroy(cp)
                ggml_mt.ggml_mt_plan_destroy(gp)
                if gp_f32 is not None:
                    ggml_mt.ggml_mt_plan_destroy(gp_f32)

        # Time + validate Pure-Forth persistent worker pool across ALL 7 worker counts & 3 kernels
        f_rows, f_rc, f_me, f_mr = run_forth_shape_sweep(
            M, K, condition, buffers, qw, qx, digest, refs_list, bounds_list,
            samples, min_ms, include_blocking=(condition == "warm" and (M, K) in BLOCKING_COMPARE_SHAPES),
        )
        raw_rows.extend(f_rows)
        cond_row_checks += f_rc
        c_max_err.update(f_me)
        c_max_ratio.update(f_mr)

        total_pairs_validated += buffers
        total_row_checks += cond_row_checks
        val_conditions.append({
            "M": M, "K": K, "condition": condition, "buffers": buffers,
            "working_set_bytes": ws_bytes, "sha256": digest,
            "total_output_row_checks": cond_row_checks,
            "failures": 0,
            "max_abs_error": c_max_err,
            "max_error_over_bound": c_max_ratio,
        })

        # Print concise progress summary for T=1, 4, 8, 12
        def med_of(cand, nw):
            vs = [r["ns_per_gemv"] for r in raw_rows if r["candidate"] == cand and r["M"] == M and r["K"] == K and r["condition"] == condition and r["workers"] == nw]
            return st.median(vs) if vs else float("nan")

        print(
            f"[done    ] {M:6d}x{K:<5d} {condition:8s} "
            f"F4(1/4/8/12)={med_of('forth-pool/fused4',1)/1e3:7.1f}/{med_of('forth-pool/fused4',4)/1e3:6.1f}/{med_of('forth-pool/fused4',8)/1e3:6.1f}/{med_of('forth-pool/fused4',12)/1e3:6.1f} us | "
            f"C4(8/12)={med_of('c-pool/fused4',8)/1e3:6.1f}/{med_of('c-pool/fused4',12)/1e3:6.1f} | "
            f"GGML(8/12)={med_of('ggml-mt-q8',8)/1e3:6.1f}/{med_of('ggml-mt-q8',12)/1e3:6.1f} us",
            flush=True,
        )

    val_report = {
        "total_conditions": len(val_conditions),
        "total_distinct_pairs_validated": total_pairs_validated,
        "total_output_row_checks": total_row_checks,
        "all_passed": True,
        "conditions": val_conditions,
    }
    return raw_rows, sync_rows, val_report


def summarize_and_scaling(raw_rows: List[Dict[str, object]]):
    groups: Dict[Tuple[str, str, int, int, int], List[Dict[str, object]]] = {}
    for r in raw_rows:
        groups.setdefault((str(r["candidate"]), str(r["condition"]), int(r["M"]), int(r["K"]), int(r["workers"])), []).append(r)

    summary = []
    for (cand, cond, M, K, nw), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2]*kv[0][3], kv[0][2], kv[0][0], kv[0][4])):
        nb = K // QK4_0
        w_bytes = M * nb * Q4_0_BLOCK_BYTES
        x_bytes = nb * Q8_0_BLOCK_BYTES
        io_bytes = w_bytes + x_bytes + 4 * M
        vals = [float(r["ns_per_gemv"]) for r in rows]
        med, mn, mx, iqr = stats_row(vals)
        summary.append(dict(
            candidate=cand,
            scope=rows[0]["scope"],
            sync_mode=rows[0]["sync_mode"],
            condition=cond,
            M=M,
            K=K,
            workers=nw,
            buffers=int(rows[0]["buffers"]),
            weight_bytes=w_bytes,
            working_set_bytes=int(rows[0]["working_set_bytes"]),
            samples=len(rows),
            iterations=int(rows[0]["iterations"]),
            median_ns=med,
            min_ns=mn,
            max_ns=mx,
            iqr_ns=iqr,
            rows_per_sec=M / (med * 1e-9),
            weight_elems_per_sec=(M * K) / (med * 1e-9),
            effective_weight_gbs=w_bytes / med,
            effective_io_gbs=io_bytes / med,
        ))

    # Lookup for speedup (vs same candidate at T=1) and relative comparisons vs C and GGML at same T
    lu = {(r["candidate"], r["condition"], r["M"], r["K"], r["workers"]): r["median_ns"] for r in summary}
    scaling_rows = []
    for r in summary:
        base_cand = r["candidate"].replace("-blocking", "")
        t1 = lu.get((base_cand, r["condition"], r["M"], r["K"], 1))
        speedup = (t1 / r["median_ns"]) if t1 else ""
        eff = (speedup / r["workers"]) if isinstance(speedup, float) else ""
        r["speedup_vs_1t"] = speedup
        r["parallel_efficiency"] = eff

        # Compare at matched worker count T against equivalent C kernel and GGML
        c_equiv = None
        if r["candidate"].startswith("forth-pool/"):
            kpart = base_cand.split("/", 1)[1]
            c_equiv = lu.get((f"c-pool/{kpart}", r["condition"], r["M"], r["K"], r["workers"]))
        g_equiv = lu.get(("ggml-mt-q8", r["condition"], r["M"], r["K"], r["workers"]))
        r["relative_c_same_t"] = (c_equiv / r["median_ns"]) if (c_equiv and r["scope"] == "kernel-only") else ""
        r["relative_ggml_same_t"] = (g_equiv / r["median_ns"]) if (g_equiv and r["scope"] == "kernel-only") else ""

        scaling_rows.append(dict(
            candidate=r["candidate"],
            condition=r["condition"],
            M=r["M"],
            K=r["K"],
            workers=r["workers"],
            median_ns=r["median_ns"],
            effective_weight_gbs=r["effective_weight_gbs"],
            speedup_vs_1t=speedup,
            parallel_efficiency=eff,
            relative_c_same_t=r["relative_c_same_t"],
            relative_ggml_same_t=r["relative_ggml_same_t"],
        ))

    return summary, scaling_rows


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--min-ms", type=float, default=12.0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_checksums = archive_checksums()
    pre_proc = snapshot_processes()

    raw_rows, sync_rows, val_report = run_all_benchmarks(args.samples, args.min_ms)
    summary_rows, scaling_rows = summarize_and_scaling(raw_rows)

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
        "hw_perflevel0_physicalcpu": int(run_cmd(["sysctl", "-n", "hw.perflevel0.physicalcpu"]) or 0),
        "hw_perflevel0_cpusperl2": int(run_cmd(["sysctl", "-n", "hw.perflevel0.cpusperl2"]) or 0),
        "hw_perflevel0_l2cachesize": int(run_cmd(["sysctl", "-n", "hw.perflevel0.l2cachesize"]) or 0),
        "hw_perflevel1_physicalcpu": int(run_cmd(["sysctl", "-n", "hw.perflevel1.physicalcpu"]) or 0),
        "hw_perflevel1_l2cachesize": int(run_cmd(["sysctl", "-n", "hw.perflevel1.l2cachesize"]) or 0),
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
            "libforth_gemv_q4q8.dylib": sha256_file(BUILD / "libforth_gemv_q4q8.dylib"),
            "libc_gemv_q4q8.dylib": sha256_file(BUILD / "libc_gemv_q4q8.dylib"),
            "libparallel_gemv_c.dylib": sha256_file(BUILD / "libparallel_gemv_c.dylib"),
            "libggml_parallel_driver.dylib": sha256_file(BUILD / "libggml_parallel_driver.dylib"),
            "libggml-cpu.dylib": sha256_file(GGML_CPU),
            "libggml-base.dylib": sha256_file(GGML_BASE),
        },
        "luallm_mcp_note": "No callable luaLLM lifecycle tools present in session tool catalog; no model leased or running.",
        "process_snapshot_before": pre_proc,
        "process_snapshot_after": post_proc,
        "previous_archives_unchanged": archives_unchanged,
        "previous_archive_sha256": post_checksums,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    (OUT / "benchmark-buffer-validation.json").write_text(json.dumps(val_report, indent=2) + "\n")
    save_csv(OUT / "synchronization-results.csv", sync_rows)
    save_csv(OUT / "raw-results.csv", raw_rows)
    save_csv(OUT / "summary-results.csv", summary_rows)
    save_csv(OUT / "scaling-results.csv", scaling_rows)
    print(f"\nDONE! Saved {len(raw_rows)} raw samples + {len(sync_rows)} sync rows to {OUT}. Archives unchanged={archives_unchanged}", flush=True)


if __name__ == "__main__":
    main()
