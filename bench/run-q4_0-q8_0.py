"""Experiment 002 benchmark runner & full benchmark-buffer validator for Q4_0 x Q8_0.

Measures:
  - Native in-process candidates via libtimer_q4q8.dylib (mach_absolute_time,
    interleaved randomized order, >= 15 samples per configuration):
      scalar-c-f32, scalar-c-f64, c-neon, forth-neon, ggml-cpu, ggml-generic
  - Direct Gforth candidates via persistent Gforth processes (utime batches,
    15 samples per configuration):
      gforth/dot-q4-q8, gforth/dot-q4-q8-opt, gforth/dot-q4-q8-forth-native,
      gforth-fast/dot-q4-q8, gforth-fast/dot-q4-q8-opt, gforth-fast/dot-q4-q8-forth-native

Validates EVERY distinct benchmark input pair (warm and rotating, all sizes)
against the independent Python/NumPy oracle OUTSIDE all timed regions.
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import gzip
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

from tests.oracle_q4_0_q8_0 import (
    COMBINED_BLOCK_BYTES,
    Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES,
    QK4_0,
    dot_block_and_abs_np,
    fp32_error_bound,
    fp64_error_bound,
)

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("002-quantized-dot-product")
GGML_CPU = Path(os.environ.get("GGML_CPU_LIB", str(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib")))
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B002

# Eleven Experiment 001 logical lengths + odd/unroll boundaries (64, 96, 160, 224, 4128)
# + large byte-matched streaming workload (67,108,864 -> 104 MiB warm / 208 MiB rotating).
SIZES = [
    32, 64, 96, 128, 160, 224,
    512, 1024, 2048, 4096, 4128, 8192, 16384, 65536,
    1048576, 16777216, 67108864,
]

# Portable/optimized scalar Forth measured through 1,048,576;
# Gforth libcc native interface measured across ALL sizes including 67,108,864.
FORTH_SCALAR_MAX_N = 1048576

NATIVE_NAMES = ["scalar-c-f32", "scalar-c-f64", "c-neon", "forth-neon", "ggml-cpu", "ggml-generic"]


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
                cpu = float(parts[2])
                if cpu >= 1.0:
                    top_cpu.append(ln)
            except ValueError:
                pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ai_or_forth_processes": ai_lines,
        "processes_ge_1pct_cpu": top_cpu,
    }


def collect_environment(pre_proc: Dict[str, object], post_proc: Dict[str, object]) -> Dict[str, object]:
    return {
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
            "libq4q8_neon.dylib": sha256_file(BUILD / "libq4q8_neon.dylib"),
            "libq4q8_scalar.dylib": sha256_file(BUILD / "libq4q8_scalar.dylib"),
            "libtimer_q4q8.dylib": sha256_file(BUILD / "libtimer_q4q8.dylib"),
            "libggml-cpu.dylib": sha256_file(GGML_CPU),
            "libggml-base.dylib": sha256_file(GGML_BASE),
        },
        "luallm_mcp_note": "No callable luaLLM lifecycle tools present in session tool catalog; no model leased or running.",
        "process_snapshot_before": pre_proc,
        "process_snapshot_after": post_proc,
    }


def buffer_count_for(n: int, condition: str) -> int:
    if condition == "warm":
        return 1
    nb = n // QK4_0
    bytes_per_pair = nb * COMBINED_BLOCK_BYTES
    # Target ~64 MiB rotating working set, capped at 4096 buffers (min 2 buffers).
    return max(2, min(4096, (64 * 1024 * 1024) // bytes_per_pair))


def load_libraries():
    base = ct.CDLL(str(GGML_BASE))
    base.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]

    scalar_lib = ct.CDLL(str(BUILD / "libq4q8_scalar.dylib"))
    scalar_lib.dot_q4_0_q8_0_scalar.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    scalar_lib.dot_q4_0_q8_0_scalar.restype = ct.c_float
    scalar_lib.dot_q4_0_q8_0_scalar_f64.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    scalar_lib.dot_q4_0_q8_0_scalar_f64.restype = ct.c_double

    neon_lib = ct.CDLL(str(BUILD / "libq4q8_neon.dylib"))
    neon_lib.dot_q4_0_q8_0_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    neon_lib.dot_q4_0_q8_0_neon.restype = ct.c_float

    forth_lib = ct.CDLL(str(BUILD / "libforth_q4q8.dylib"))
    forth_lib.dot_q4_0_q8_0_forth_neon.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    forth_lib.dot_q4_0_q8_0_forth_neon.restype = ct.c_float

    ggml_cpu = ct.CDLL(str(GGML_CPU))
    gsig = [ct.c_int, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    ggml_cpu.ggml_vec_dot_q4_0_q8_0.argtypes = gsig
    ggml_cpu.ggml_vec_dot_q4_0_q8_0_generic.argtypes = gsig

    timer = ct.CDLL(str(BUILD / "libtimer_q4q8.dylib"))
    timer.timed_batch_q.argtypes = [
        ct.c_void_p, ct.c_int, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    timer.timed_batch_q.restype = ct.c_double
    timer.observed_result_q.restype = ct.c_double

    handles = [base, scalar_lib, neon_lib, forth_lib, ggml_cpu, timer]
    funcs = {
        "scalar-c-f32": (scalar_lib.dot_q4_0_q8_0_scalar, 0),
        "scalar-c-f64": (scalar_lib.dot_q4_0_q8_0_scalar_f64, 1),
        "c-neon": (neon_lib.dot_q4_0_q8_0_neon, 0),
        "forth-neon": (forth_lib.dot_q4_0_q8_0_forth_neon, 0),
        "ggml-cpu": (ggml_cpu.ggml_vec_dot_q4_0_q8_0, 2),
        "ggml-generic": (ggml_cpu.ggml_vec_dot_q4_0_q8_0_generic, 2),
    }
    return handles, base, timer, funcs


def generate_quantized_dataset(base_lib, n: int, buffers: int) -> Tuple[np.ndarray, np.ndarray, str]:
    """Generate deterministic realistic Q4_0 and Q8_0 contiguous buffer arrays."""
    nb = n // QK4_0
    total_elems = n * buffers
    rng = np.random.default_rng(SEED + n * 17 + buffers)

    qx_arr = np.empty(buffers * nb * Q4_0_BLOCK_BYTES, dtype=np.uint8)
    qy_arr = np.empty(buffers * nb * Q8_0_BLOCK_BYTES, dtype=np.uint8)

    # Quantize in chunks (up to 16,777,216 elements at a time) to bound peak temporary FP32 RAM
    chunk_elems = min(total_elems, 16777216)
    # Ensure chunk_elems is multiple of 32
    chunk_elems = (chunk_elems // QK4_0) * QK4_0
    pos = 0
    while pos < total_elems:
        cur = min(chunk_elems, total_elems - pos)
        xf = rng.normal(0.0, 1.0, cur).astype(np.float32)
        yf = rng.normal(0.0, 1.0, cur).astype(np.float32)
        b_off = pos // QK4_0
        base_lib.quantize_row_q4_0_ref(
            xf.ctypes.data_as(ct.POINTER(ct.c_float)),
            ct.c_void_p(qx_arr.ctypes.data + b_off * Q4_0_BLOCK_BYTES),
            cur,
        )
        base_lib.quantize_row_q8_0_ref(
            yf.ctypes.data_as(ct.POINTER(ct.c_float)),
            ct.c_void_p(qy_arr.ctypes.data + b_off * Q8_0_BLOCK_BYTES),
            cur,
        )
        pos += cur

    h = hashlib.sha256()
    h.update(qx_arr.data)
    h.update(qy_arr.data)
    return qx_arr, qy_arr, h.hexdigest()


def make_pointer_arrays(qx_arr: np.ndarray, qy_arr: np.ndarray, n: int, buffers: int):
    nb = n // QK4_0
    x_stride = nb * Q4_0_BLOCK_BYTES
    y_stride = nb * Q8_0_BLOCK_BYTES
    xp = (ct.c_void_p * buffers)(*(qx_arr.ctypes.data + x_stride * j for j in range(buffers)))
    yp = (ct.c_void_p * buffers)(*(qy_arr.ctypes.data + y_stride * j for j in range(buffers)))
    return xp, yp


def call_native_single(fn, kind: int, x_ptr: int, y_ptr: int, n: int) -> float:
    if kind == 0:
        return float(fn(x_ptr, y_ptr, n))
    if kind == 1:
        return float(fn(x_ptr, y_ptr, n))
    out = ct.c_float(0.0)
    fn(n, ct.byref(out), 0, x_ptr, 0, y_ptr, 0, 1)
    return float(out.value)


def validate_dataset_all_pairs(
    n: int,
    condition: str,
    buffers: int,
    qx_arr: np.ndarray,
    qy_arr: np.ndarray,
    digest: str,
    funcs: Dict[str, Tuple[object, int]],
    csv_writer,
) -> Dict[str, object]:
    """Independently validate EVERY distinct pair (0..buffers-1) against Python/NumPy oracle."""
    nb = n // QK4_0
    x_stride = nb * Q4_0_BLOCK_BYTES
    y_stride = nb * Q8_0_BLOCK_BYTES
    x_mv = memoryview(qx_arr)
    y_mv = memoryview(qy_arr)

    max_abs_err = {name: 0.0 for name in funcs}
    max_err_over_bound = {name: 0.0 for name in funcs}
    failures = 0
    total_checks = 0

    for j in range(buffers):
        xs = x_mv[j * x_stride : (j + 1) * x_stride]
        ys = y_mv[j * y_stride : (j + 1) * y_stride]
        ref, sum_abs_blocks, sum_abs_elems, max_idot = dot_block_and_abs_np(xs, ys, n)
        b_f32 = fp32_error_bound(nb, sum_abs_blocks, sum_abs_elems)
        b_f64 = fp64_error_bound(nb, sum_abs_blocks, sum_abs_elems)
        x_ptr = qx_arr.ctypes.data + j * x_stride
        y_ptr = qy_arr.ctypes.data + j * y_stride

        for name, (fn, kind) in funcs.items():
            got = call_native_single(fn, kind, x_ptr, y_ptr, n)
            err = abs(got - ref)
            bound = b_f64 if kind == 1 else b_f32
            passed = math.isfinite(got) and (err <= bound)
            if not passed:
                failures += 1
            total_checks += 1
            if err > max_abs_err[name]:
                max_abs_err[name] = err
            ratio = err / bound if bound > 0 else 0.0
            if ratio > max_err_over_bound[name]:
                max_err_over_bound[name] = ratio
            if csv_writer is not None:
                csv_writer.writerow([
                    n, condition, j, name, "fp64" if kind == 1 else "fp32",
                    f"{ref:.17g}", f"{got:.17g}", f"{err:.6e}", f"{sum_abs_blocks:.6e}",
                    f"{sum_abs_elems:.6e}", f"{bound:.6e}", int(passed),
                ])

    if failures > 0:
        raise RuntimeError(f"Validation FAILED on n={n} {condition}: {failures} failures!")

    return {
        "n": n,
        "nb": nb,
        "condition": condition,
        "buffers": buffers,
        "working_set_bytes": buffers * nb * COMBINED_BLOCK_BYTES,
        "sha256": digest,
        "total_checks": total_checks,
        "failures": failures,
        "max_abs_error": max_abs_err,
        "max_error_over_bound": max_err_over_bound,
    }


def run_native_and_validate(samples: int, min_ms: float, sizes: List[int], write_val_csv: bool = True):
    handles, base_lib, timer, funcs = load_libraries()
    raw_rows = []
    val_summaries = []
    total_distinct_pairs = 0
    total_candidate_checks = 0

    csv_path = OUT / "benchmark-buffer-validation.csv.gz"
    gz_f = gzip.open(csv_path, "wt", newline="") if write_val_csv else None
    csv_w = csv.writer(gz_f) if gz_f is not None else None
    if csv_w is not None:
        csv_w.writerow([
            "n", "condition", "pair_index", "candidate", "mode",
            "oracle_ref", "candidate_val", "abs_error", "sum_abs_blocks", "sum_abs_elems", "bound", "passed",
        ])

    try:
        for n in sizes:
            nb = n // QK4_0
            for condition in ("warm", "rotating"):
                buffers = buffer_count_for(n, condition)
                qx_arr, qy_arr, digest = generate_quantized_dataset(base_lib, n, buffers)
                ws_bytes = buffers * nb * COMBINED_BLOCK_BYTES
                print(f"[validate] n={n:8d} (nb={nb:7d}) {condition:8s} buffers={buffers:4d} ws={ws_bytes:11d} B", flush=True)

                # Validate ALL distinct pairs BEFORE timing
                vsum = validate_dataset_all_pairs(n, condition, buffers, qx_arr, qy_arr, digest, funcs, csv_w)
                val_summaries.append(vsum)
                total_distinct_pairs += buffers
                total_candidate_checks += vsum["total_checks"]

                # Timed region: identical quantized pointers for all candidates
                xp, yp = make_pointer_arrays(qx_arr, qy_arr, n, buffers)
                iters = {}
                for name, (fn, kind) in funcs.items():
                    t_cal = timer.timed_batch_q(fn, kind, xp, yp, n, buffers, 3)
                    iters[name] = min(2000000, max(1, int(min_ms * 1e6 / max(t_cal, 1.0))))
                    timer.timed_batch_q(fn, kind, xp, yp, n, buffers, min(iters[name], 100))

                for s in range(samples):
                    order = list(funcs)
                    random.Random(SEED + n + s + (0 if condition == "warm" else 777)).shuffle(order)
                    for name in order:
                        fn, kind = funcs[name]
                        ns = timer.timed_batch_q(fn, kind, xp, yp, n, buffers, iters[name])
                        raw_rows.append(dict(
                            candidate=name,
                            mode="fp64" if kind == 1 else "fp32",
                            condition=condition,
                            n=n,
                            nb=nb,
                            buffers=buffers,
                            working_set_bytes=ws_bytes,
                            sha256=digest,
                            sample=s,
                            iterations=iters[name],
                            ns_per_dot=ns,
                            observed=timer.observed_result_q(),
                            timer="mach_absolute_time/batch",
                        ))
                print(
                    f"[timed   ] n={n:8d} {condition:8s} forth={st.median([r['ns_per_dot'] for r in raw_rows if r['candidate']=='forth-neon' and r['n']==n and r['condition']==condition]):10.2f} ns "
                    f"c_neon={st.median([r['ns_per_dot'] for r in raw_rows if r['candidate']=='c-neon' and r['n']==n and r['condition']==condition]):10.2f} ns "
                    f"ggml={st.median([r['ns_per_dot'] for r in raw_rows if r['candidate']=='ggml-cpu' and r['n']==n and r['condition']==condition]):10.2f} ns",
                    flush=True,
                )
    finally:
        if gz_f is not None:
            gz_f.close()

    return raw_rows, {
        "total_conditions": len(val_summaries),
        "total_distinct_pairs_validated": total_distinct_pairs,
        "total_native_candidate_checks": total_candidate_checks,
        "all_passed": True,
        "conditions": val_summaries,
    }


def run_forth_and_validate(samples: int, sizes: List[int]):
    handles, base_lib, _, _ = load_libraries()
    raw_rows = []
    forth_val_rows = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    for n in sizes:
        nb = n // QK4_0
        qx_arr, qy_arr, digest = generate_quantized_dataset(base_lib, n, 1)
        ws_bytes = nb * COMBINED_BLOCK_BYTES
        x_bytes_len = nb * Q4_0_BLOCK_BYTES
        y_bytes_len = nb * Q8_0_BLOCK_BYTES

        # Independent oracle reference for this warm pair
        ref, sum_abs_blocks, sum_abs_elems, _ = dot_block_and_abs_np(memoryview(qx_arr), memoryview(qy_arr), n)
        b_f32 = fp32_error_bound(nb, sum_abs_blocks, sum_abs_elems)
        b_f64 = fp64_error_bound(nb, sum_abs_blocks, sum_abs_elems)

        with tempfile.TemporaryDirectory() as td:
            data_path = Path(td) / "data.bin"
            with data_path.open("wb") as f:
                f.write(qx_arr.data)
                f.write(qy_arr.data)

            for engine in ("gforth", "gforth-fast"):
                words = ["dot-q4-q8-forth-native"]
                if n <= FORTH_SCALAR_MAX_N:
                    words = ["dot-q4-q8", "dot-q4-q8-opt", "dot-q4-q8-forth-native"]
                for word in words:
                    source = "src/arm64/bind-q4_0-q8_0.fs" if word == "dot-q4-q8-forth-native" else "src/q4_0-q8_0.fs"
                    mode = "fp32" if word == "dot-q4-q8-forth-native" else "fp64"
                    bound = b_f32 if mode == "fp32" else b_f64

                    # First validate single-call exact output against independent oracle outside timed loop
                    header = f"""include {ROOT / source}
17 set-precision
{ws_bytes + 64} allocate throw dup 63 + 63 invert and constant buf
s" {data_path}" r/o open-file throw value fd
buf {ws_bytes} fd read-file throw drop fd close-file throw
: one ( -- ) ( F: r -- r' ) buf buf {x_bytes_len} + {n} {word} f+ ;
: sample ( iters -- ) 0e utime drop swap 0 ?do one loop utime drop swap - f. . cr ;
"""
                    # Calibrate + validate single output
                    cal_iters = 1 if (word != "dot-q4-q8-forth-native" and n >= 65536) else max(1, min(100, 65536 // max(n, 32)))
                    cal_script = header + f"0e one f. cr\n{cal_iters} sample bye\n"
                    p = subprocess.run([engine, "-e", cal_script], capture_output=True, text=True, env=env)
                    if p.returncode != 0:
                        raise RuntimeError(f"Gforth calibration failed ({engine}/{word} n={n}): {p.stderr}")
                    cal_lines = [ln.strip() for ln in p.stdout.strip().splitlines() if ln.strip()]
                    val_got = float(cal_lines[0])
                    err = abs(val_got - ref)
                    if not (math.isfinite(val_got) and err <= bound):
                        raise RuntimeError(f"Forth validation FAILED {engine}/{word} n={n}: got={val_got}, ref={ref}, err={err}, bound={bound}")
                    forth_val_rows.append({
                        "n": n, "nb": nb, "candidate": f"{engine}/{word}", "mode": mode,
                        "sha256": digest, "oracle_ref": ref, "value": val_got,
                        "abs_error": err, "bound": bound, "passed": True,
                    })

                    elapsed_us = int(cal_lines[-1].split()[-1])
                    iters = min(1000000, max(1, int(20000 * cal_iters / max(elapsed_us, 1))))

                    run_script = header + (f"{iters} sample\n" * samples) + "bye\n"
                    p2 = subprocess.run([engine, "-e", run_script], capture_output=True, text=True, env=env)
                    if p2.returncode != 0:
                        raise RuntimeError(f"Gforth timing failed ({engine}/{word} n={n}): {p2.stderr}")
                    lines = [ln.strip() for ln in p2.stdout.strip().splitlines() if ln.strip()]
                    assert len(lines) == samples, f"Expected {samples} lines, got {len(lines)}"
                    for s, line in enumerate(lines):
                        parts = line.split()
                        us = int(parts[-1])
                        raw_rows.append(dict(
                            candidate=f"{engine}/{word}",
                            mode=mode,
                            condition="warm",
                            n=n,
                            nb=nb,
                            buffers=1,
                            working_set_bytes=ws_bytes,
                            sha256=digest,
                            sample=s,
                            iterations=iters,
                            ns_per_dot=1000.0 * us / iters,
                            observed=parts[0],
                            timer="Gforth utime/batch",
                        ))
                    med_ns = st.median([r["ns_per_dot"] for r in raw_rows[-samples:]])
                    print(f"[forth   ] n={n:8d} {engine:11s}/{word:22s} iters={iters:7d} med={med_ns:10.2f} ns", flush=True)

    return raw_rows, forth_val_rows


def summarize(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, int], List[Dict[str, object]]] = {}
    for r in raw_rows:
        groups.setdefault((str(r["candidate"]), str(r["condition"]), int(r["n"])), []).append(r)

    output = []
    for (name, cond, n), rows in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        nb = n // QK4_0
        vals = sorted(float(r["ns_per_dot"]) for r in rows)
        med = st.median(vals)
        q = st.quantiles(vals, n=4, method="inclusive") if len(vals) > 1 else [med, med, med]
        bytes_per_dot = nb * COMBINED_BLOCK_BYTES
        output.append(dict(
            candidate=name,
            mode=rows[0]["mode"],
            condition=cond,
            n=n,
            nb=nb,
            buffers=int(rows[0]["buffers"]),
            working_set_bytes=int(rows[0]["working_set_bytes"]),
            bytes_per_dot=bytes_per_dot,
            samples=len(rows),
            iterations=int(rows[0]["iterations"]),
            median_ns=med,
            min_ns=vals[0],
            max_ns=vals[-1],
            iqr_ns=q[2] - q[0],
            ns_per_element=med / n,
            ns_per_block=med / nb,
            elements_per_sec=n / (med * 1e-9),
            blocks_per_sec=nb / (med * 1e-9),
            effective_input_gbs=bytes_per_dot / med,
            effective_int8_gops=(2.0 * n) / med,
        ))

    lookup = {(r["candidate"], r["condition"], r["n"]): r["median_ns"] for r in output}
    for r in output:
        for other, key in (
            ("scalar-c-f32", "relative_scalar_c_f32"),
            ("c-neon", "relative_optimized_c"),
            ("ggml-cpu", "relative_ggml"),
        ):
            base = lookup.get((other, r["condition"], r["n"]))
            # Only compute matched FP32-mode throughput ratios for direct native or libcc native FP32 candidates
            if base and r["mode"] == "fp32":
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
    p.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    p.add_argument("--skip-forth", action="store_true")
    p.add_argument("--skip-native", action="store_true")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_proc = snapshot_processes()

    all_raw = []
    val_report: Dict[str, object] = {}

    if not args.skip_native:
        nat_raw, nat_val = run_native_and_validate(args.samples, args.min_ms, args.sizes)
        all_raw.extend(nat_raw)
        val_report["native"] = nat_val

    if not args.skip_forth:
        forth_raw, forth_val = run_forth_and_validate(args.samples, args.sizes)
        all_raw.extend(forth_raw)
        val_report["forth_warm"] = {
            "total_checks": len(forth_val),
            "all_passed": all(r["passed"] for r in forth_val),
            "rows": forth_val,
        }

    post_proc = snapshot_processes()
    env_data = collect_environment(pre_proc, post_proc)
    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    (OUT / "benchmark-buffer-validation.json").write_text(json.dumps(val_report, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    print(f"\nDONE! Saved {len(all_raw)} raw samples to {OUT}", flush=True)


if __name__ == "__main__":
    main()
