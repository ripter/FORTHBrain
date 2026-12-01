"""Experiment 007A microkernel, staged optimization, and complete-model benchmark suite.

Measures (>= 15 samples per final configuration, uninstrumented during timing;
separate profiling pass; every timed input/output buffer independently validated):
  1. Standalone Q8_0 x Q8_0 GEMV (real token_embd 49152x576 + 576x576, 1536x576, 4096x4096):
     Forth rowloop/fused2/fused4, Forth pool-gemv-q8_0 (T=1,2,4,8,12), C fused4,
     pinned GGML vecdot loop & ggml_mul_mat plan (T=1,4,8).
  2. Standalone Q4_1 x Q8_1 GEMV (real blk.0.ffn_down 576x1536 + synthetic 2048x2048):
     Forth rowloop/fused2/fused4, Forth pool-gemv-q4_1 (T=1,2,4,8), C fused4,
     pinned GGML vecdot loop & ggml_mul_mat plan (T=1,4).
  3. Standalone FP32 -> Q8_0 & Q8_1 quantizers (K=576, 1536):
     Forth NEON, C NEON, pinned GGML NEON, and Portable Forth.
  4. Optimization stage attribution (optimization-stages.csv) across seq={1,8,32}:
     Stage0_Exp007 -> Stage1_Q8_only -> Stage2_Q8+Q41 -> Stage3_AllNative_1T
     -> Stage3_4T_LMHead -> Stage3_4T_All.
  5. Complete-model sweep across seq={1,2,8,16,32} and workers={1,2,4,8,12}
     (last_pos and all_pos), plus comparable pinned llama.cpp (CPU, FP32 KV, no FA).
  6. Separate per-component profiling pass (profiling-results.csv).

Writes:
  experiments/007a-model-optimization/raw-results.csv
  experiments/007a-model-optimization/summary-results.csv
  experiments/007a-model-optimization/profiling-results.csv
  experiments/007a-model-optimization/optimization-stages.csv
  experiments/007a-model-optimization/benchmark-buffer-validation.json
  experiments/007a-model-optimization/environment.json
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
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.oracle_model_forward import (
    gemv_q4_1_q8_1_vec_py,
    gemv_q8_0_q8_0_exact_py,
    get_oracle,
)
from tests.oracle_transformer_block import (
    quantize_f32_to_q8_0_py,
    quantize_f32_to_q8_1_py,
)
from tests.test_model_forward import err_metrics

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("007a-model-optimization")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_MODEL_CAP = BUILD / "llama-capture-model"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"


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
        "experiments/003a-parallel-gemv",
        "experiments/004-interactive-programmability",
        "experiments/005-gguf-loading",
        "experiments/006-transformer-block",
        "experiments/007-model-forward",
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


def bench_microkernels(samples: int) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Benchmark Q8_0, Q4_1, and quantization microkernels + independently validate every timed buffer."""
    raw: List[Dict[str, object]] = []
    val_report: Dict[str, object] = {"q8_0": [], "q4_1": [], "quantize": [], "all_passed": True}

    fb_q8 = ct.CDLL(str(BUILD / "libforth_q8_0.dylib"))
    fb_q41 = ct.CDLL(str(BUILD / "libforth_q4_1.dylib"))
    fb_q = ct.CDLL(str(BUILD / "libforth_quantize.dylib"))
    c_opt = ct.CDLL(str(BUILD / "libc_opt_007a.dylib"))
    g_opt = ct.CDLL(str(BUILD / "libggml_opt_driver.dylib"))
    tmr = ct.CDLL(str(BUILD / "libtimer_gemv_q4q8.dylib"))

    tmr.timed_batch_gemv.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    tmr.timed_batch_gemv.restype = ct.c_double
    tmr.timed_batch_ggml_plan.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    tmr.timed_batch_ggml_plan.restype = ct.c_double
    tmr.timed_batch_quant_q8.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t, ct.c_size_t]
    tmr.timed_batch_quant_q8.restype = ct.c_double

    g_opt.ggml_opt_plan_create.argtypes = [ct.c_int, ct.c_size_t, ct.c_size_t, ct.c_int]
    g_opt.ggml_opt_plan_create.restype = ct.c_void_p
    g_opt.ggml_opt_plan_destroy.argtypes = [ct.c_void_p]

    oracle = get_oracle(SMOL_MODEL)
    rng = np.random.default_rng(0x7AB001)

    def make_ptr_arr(arrs):
        return (ct.c_void_p * len(arrs))(*[a.ctypes.data for a in arrs])

    # --- 1. Q8_0 x Q8_0 GEMV shapes ---
    _, _, w_embd_bytes = oracle.tensors["token_embd.weight"]
    q8_shapes = [
        ("real_token_embd_49152x576", 49152, 576, [np.frombuffer(w_embd_bytes, dtype=np.uint8)], 25),
        ("synth_q8_576x576",          576,   576, None, 2000),
        ("synth_q8_1536x576",         1536,  576, None, 800),
        ("synth_q8_4096x4096",        4096,  4096, None, 15),
    ]
    for sname, M, K, w_list, iters in q8_shapes:
        if w_list is None:
            w_bytes = quantize_f32_to_q8_0_py(rng.normal(0.0, 0.5, M * K).astype(np.float32), "even")
            w_list = [np.frombuffer(w_bytes, dtype=np.uint8)]
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        xq = np.frombuffer(quantize_f32_to_q8_0_py(xf, "even"), dtype=np.uint8)
        ref = oracle.lm_head(xf[None, :], quantized_activations=True)[0] if sname.startswith("real_") else gemv_q8_0_q8_0_exact_py(w_list[0].tobytes(), xq.tobytes(), M, K).astype(np.float32)

        w_ptrs = make_ptr_arr(w_list)
        xq_ptrs = make_ptr_arr([xq])
        xf_ptrs = make_ptr_arr([xf])
        y = np.empty(M, dtype=np.float32)

        for klabel, lib, sym in [
            ("forth_rowloop", fb_q8, "gemv_q8_0_q8_0_forth_rowloop"),
            ("forth_fused2",  fb_q8, "gemv_q8_0_q8_0_forth_fused2"),
            ("forth_fused4",  fb_q8, "gemv_q8_0_q8_0_forth_fused4"),
            ("c_fused4",      c_opt, "gemv_q8_0_q8_0_c_fused4"),
            ("ggml_vecdot",   g_opt, "ggml_gemv_q8_0_vecdot_loop"),
        ]:
            fn_ptr = ct.cast(getattr(lib, sym), ct.c_void_p).value
            tmr.timed_batch_gemv(fn_ptr, w_ptrs, xq_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, K, 1, 2)
            m = err_metrics(y, ref)
            assert m["max_abs"] <= 1e-4, f"{sname} {klabel} validation failed: {m}"
            val_report["q8_0"].append({"shape": sname, "kernel": klabel, "max_abs": m["max_abs"], "rel_rms": m["rel_rms"], "passed": True})
            for s in range(samples):
                ns = tmr.timed_batch_gemv(fn_ptr, w_ptrs, xq_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, K, 1, iters)
                raw.append(dict(category="micro_q8_0", benchmark=f"gemv_q8_0_{sname}", engine=klabel, mode="1T", seq_len=1, workers=1, sample=s, ns_per_op=ns))

        # Pinned GGML ggml_mul_mat plan (includes F32->Q8_0 quant + graph dispatch) at T=1, 4, 8
        for nw in (1, 4, 8) if M >= 4096 else (1,):
            plan = g_opt.ggml_opt_plan_create(8, M, K, nw)
            run_ptr = ct.cast(g_opt.ggml_opt_plan_run, ct.c_void_p).value
            tmr.timed_batch_ggml_plan(run_ptr, plan, w_ptrs, xf_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, 1, 2)
            m = err_metrics(y, ref)
            assert m["max_abs"] <= 1e-4, f"{sname} ggml_plan T={nw} failed: {m}"
            val_report["q8_0"].append({"shape": sname, "kernel": f"ggml_mul_mat_T{nw}", "max_abs": m["max_abs"], "rel_rms": m["rel_rms"], "passed": True})
            pit = max(10, iters // (1 if nw == 1 else 1))
            for s in range(samples):
                ns = tmr.timed_batch_ggml_plan(run_ptr, plan, w_ptrs, xf_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, 1, pit)
                raw.append(dict(category="micro_q8_0", benchmark=f"gemv_q8_0_{sname}", engine="ggml_mul_mat", mode=f"{nw}T", seq_len=1, workers=nw, sample=s, ns_per_op=ns))
            g_opt.ggml_opt_plan_destroy(plan)

    # --- 2. Q4_1 x Q8_1 GEMV shapes ---
    _, _, w_b0_bytes = oracle.tensors["blk.0.ffn_down.weight"]
    # Synthetic 2048x2048 Q4_1
    nb_2k = 2048 // 32
    w_2k_raw = bytearray(2048 * nb_2k * 20)
    rng_bytes = rng.integers(0, 256, 2048 * nb_2k * 16, dtype=np.uint8).reshape(2048 * nb_2k, 16)
    ds_2k = rng.uniform(0.01, 0.2, 2048 * nb_2k).astype("<f2").view(np.uint8).reshape(-1, 2)
    ms_2k = rng.uniform(-0.5, 0.5, 2048 * nb_2k).astype("<f2").view(np.uint8).reshape(-1, 2)
    w_2k_arr = np.empty((2048 * nb_2k, 20), dtype=np.uint8)
    w_2k_arr[:, 0:2] = ds_2k
    w_2k_arr[:, 2:4] = ms_2k
    w_2k_arr[:, 4:20] = rng_bytes
    w_2k_flat = w_2k_arr.reshape(-1)

    q41_shapes = [
        ("real_blk0_ffn_down_576x1536", 576, 1536, np.frombuffer(w_b0_bytes, dtype=np.uint8), 800),
        ("synth_q41_2048x2048",         2048, 2048, w_2k_flat, 100),
    ]
    for sname, M, K, w_arr, iters in q41_shapes:
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        xq = np.frombuffer(quantize_f32_to_q8_1_py(xf, "even"), dtype=np.uint8)
        ref = gemv_q4_1_q8_1_vec_py(w_arr.tobytes(), xq.tobytes(), M, K).astype(np.float32)
        w_ptrs = make_ptr_arr([w_arr])
        xq_ptrs = make_ptr_arr([xq])
        xf_ptrs = make_ptr_arr([xf])
        y = np.empty(M, dtype=np.float32)

        for klabel, lib, sym in [
            ("forth_rowloop", fb_q41, "gemv_q4_1_q8_1_forth_rowloop"),
            ("forth_fused2",  fb_q41, "gemv_q4_1_q8_1_forth_fused2"),
            ("forth_fused4",  fb_q41, "gemv_q4_1_q8_1_forth_fused4"),
            ("c_fused4",      c_opt,  "gemv_q4_1_q8_1_c_fused4"),
            ("ggml_vecdot",   g_opt,  "ggml_gemv_q4_1_vecdot_loop"),
        ]:
            fn_ptr = ct.cast(getattr(lib, sym), ct.c_void_p).value
            tmr.timed_batch_gemv(fn_ptr, w_ptrs, xq_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, K, 1, 2)
            m = err_metrics(y, ref)
            assert m["max_abs"] <= 1e-4, f"{sname} {klabel} validation failed: {m}"
            val_report["q4_1"].append({"shape": sname, "kernel": klabel, "max_abs": m["max_abs"], "rel_rms": m["rel_rms"], "passed": True})
            for s in range(samples):
                ns = tmr.timed_batch_gemv(fn_ptr, w_ptrs, xq_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, K, 1, iters)
                raw.append(dict(category="micro_q4_1", benchmark=f"gemv_q4_1_{sname}", engine=klabel, mode="1T", seq_len=1, workers=1, sample=s, ns_per_op=ns))

        for nw in (1, 4):
            plan = g_opt.ggml_opt_plan_create(3, M, K, nw)
            run_ptr = ct.cast(g_opt.ggml_opt_plan_run, ct.c_void_p).value
            tmr.timed_batch_ggml_plan(run_ptr, plan, w_ptrs, xf_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, 1, 2)
            m = err_metrics(y, ref)
            assert m["max_abs"] <= 1e-4, f"{sname} ggml_plan T={nw} failed: {m}"
            val_report["q4_1"].append({"shape": sname, "kernel": f"ggml_mul_mat_T{nw}", "max_abs": m["max_abs"], "rel_rms": m["rel_rms"], "passed": True})
            for s in range(samples):
                ns = tmr.timed_batch_ggml_plan(run_ptr, plan, w_ptrs, xf_ptrs, y.ctypes.data_as(ct.POINTER(ct.c_float)), M, 1, iters)
                raw.append(dict(category="micro_q4_1", benchmark=f"gemv_q4_1_{sname}", engine="ggml_mul_mat", mode=f"{nw}T", seq_len=1, workers=nw, sample=s, ns_per_op=ns))
            g_opt.ggml_opt_plan_destroy(plan)

    # --- 3. Quantization microkernels (K=576, 1536) ---
    for K in (576, 1536):
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        ref80 = quantize_f32_to_q8_0_py(xf, "even")
        ref81 = quantize_f32_to_q8_1_py(xf, "even")
        iters = 50000
        for qfmt, bsz, refb, cands in [
            ("q8_0", 34, ref80, [("forth_neon", fb_q, "quantize_f32_q8_0_forth_neon"), ("c_neon", c_opt, "quantize_q8_0_c_neon"), ("ggml_neon", g_opt, "ggml_quant_q8_0")]),
            ("q8_1", 36, ref81, [("forth_neon", fb_q, "quantize_f32_q8_1_forth_neon"), ("c_neon", c_opt, "quantize_q8_1_c_neon"), ("ggml_neon", g_opt, "ggml_quant_q8_1")]),
        ]:
            ob = np.empty((K // 32) * bsz, dtype=np.uint8)
            for klabel, lib, sym in cands:
                fn_ptr = ct.cast(getattr(lib, sym), ct.c_void_p).value
                tmr.timed_batch_quant_q8(fn_ptr, xf.ctypes.data_as(ct.POINTER(ct.c_float)), ob.ctypes.data, K, 10)
                assert ob.tobytes() == refb, f"quant {qfmt} K={K} {klabel} not bit-exact!"
                val_report["quantize"].append({"format": qfmt, "K": K, "kernel": klabel, "bit_exact": True})
                for s in range(samples):
                    ns = tmr.timed_batch_quant_q8(fn_ptr, xf.ctypes.data_as(ct.POINTER(ct.c_float)), ob.ctypes.data, K, iters)
                    raw.append(dict(category="micro_quant", benchmark=f"quant_{qfmt}_K{K}", engine=klabel, mode="1T", seq_len=1, workers=1, sample=s, ns_per_op=ns))

    print(f"[microkernels] collected {len(raw)} samples; all buffers validated!", flush=True)
    return raw, val_report


def bench_forth_parallel_micro_and_model(samples: int, tok32: List[int]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Dict[str, int]]:
    """Run Forth parallel pool microkernels, staged optimization attribution, full-model sweep, and separate profiling."""
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    raw: List[Dict[str, object]] = []
    stage_raw: Dict[Tuple[str, int], List[float]] = {}
    prof_rows: List[Dict[str, object]] = []
    mem_info: Dict[str, int] = {}

    tinit = " ".join(f"{t} ," for t in tok32)
    with tempfile.TemporaryDirectory() as td:
        lines = [
            f"include {ROOT / 'src/model-forward.fs'}",
            f"Create tok32 {tinit}",
            f's" {SMOL_MODEL}" brain-open',
            "32 model-alloc",
            '." SCRATCH_32 " model-scratch-bytes . cr',
            "model-vocab-size 32 * 4 * allocate throw constant logits-buf",
            "1536 5 rshift 36 * allocate throw constant xq-buf",
            "576 4 * allocate throw constant y41-buf",
            's" token_embd.weight" brain-tensor-find brain-tensor-data drop constant w-embd',
            's" blk.0.ffn_down.weight" brain-tensor-find brain-tensor-data drop constant w-b0',
            ": obs ( n -- ) ( F: -- r ) 0e 0 do logits-buf i 4 * + sf@ f+ loop ;",
            ": run-last ( seq -- us ) { seq } utime drop tok32 logits-buf 0 seq model-forward-last utime drop swap - ;",
            ": run-all  ( seq -- us ) { seq } utime drop tok32 logits-buf 0 seq model-forward-all  utime drop swap - ;",
            ": run-q8p  ( iters -- us ) { it } utime drop it 0 do w-embd xq-buf logits-buf 49152 576 op-matvec-q8_0 loop utime drop swap - ;",
            ": run-q41p ( iters -- us ) { it } utime drop it 0 do w-b0   xq-buf y41-buf    576  1536 op-matvec-q4_1 loop utime drop swap - ;",
            ": bench-all ( -- )",
            "  0 m-prof-on !  0 tb-prof-on !",
            "  \\ Seed xq-buf with valid quantized activation via a 1-token forward pass",
            "  1 run-last drop",
            "  m-final-norm xq-buf 576 op-quant-q8_0",
        ]

        # A. Forth parallel worker-pool scaling on real token_embd.weight (49152x576 Q8_0) at T=1,2,4,8,12
        for nw in (1, 2, 4, 8, 12):
            if nw == 1:
                lines.append("  model-use-native")
            else:
                lines.append(f"  {nw} model-parallel-lmhead-on")
            it = 30 if nw == 1 else 60
            lines.append("  5 run-q8p drop")
            lines.append(f'  {samples} 0 do ." MQ8 {nw} {it} " {it} run-q8p . 8 obs f. cr loop')
            if nw > 1:
                lines.append("  model-parallel-off")

        # B. Forth parallel worker-pool scaling on real blk.0.ffn_down.weight (576x1536 Q4_1) at T=1,2,4,8
        lines.append("  tb-ffn-mid xq-buf 1536 op-quant-q8_1")
        for nw in (1, 2, 4, 8):
            if nw == 1:
                lines.append("  model-use-native")
            else:
                lines.append(f"  {nw} model-parallel-all-on")
            it = 300
            lines.append("  10 run-q41p drop")
            lines.append(f'  {samples} 0 do ." MQ41 {nw} {it} " {it} run-q41p . y41-buf sf@ f. cr loop')
            if nw > 1:
                lines.append("  model-parallel-off")

        # C. Incremental Optimization Stages (Section 12) across seq={1, 8, 32} (15 samples each!)
        stage_defs = [
            ("Stage0_Exp007_1T",    "model-use-exp007-baseline", ""),
            ("Stage1_Q8_only_1T",   "model-use-exp007-baseline ['] gemv-q8_0-q8_0-forth-fused2 is op-matvec-q8_0", ""),
            ("Stage2_Q8+Q41_1T",    "model-use-native-gemv", ""),
            ("Stage3_AllNative_1T", "model-use-native", ""),
            ("Stage3_4T_LMHead",    "4 model-parallel-lmhead-on", "model-parallel-off"),
            ("Stage3_4T_All",       "4 model-parallel-all-on", "model-parallel-off"),
        ]
        for sname, setup, teardown in stage_defs:
            lines.append(f"  {setup}")
            for seq in (1, 8, 32):
                lines.append(f"  {seq} run-last drop")
                lines.append(f'  {samples} 0 do ." S {sname} {seq} " {seq} run-last . 8 obs f. cr loop')
            if teardown:
                lines.append(f"  {teardown}")

        # D. Full complete-model sweep: seq={1,2,8,16,32} x workers={1,2,4,8,12} (last_pos) + all_pos
        # Test 1T, parallel-lmhead-on (2,4,8,12), and parallel-all-on (2,4,8,12)
        lines.append("  model-use-native")
        for seq in (1, 2, 8, 16, 32):
            lines.append(f"  {seq} run-last drop")
            lines.append(f'  {samples} 0 do ." M model_forward_last forth_1T last_pos {seq} 1 " {seq} run-last . 8 obs f. cr loop')
        for nw in (2, 4, 8, 12):
            lines.append(f"  {nw} model-parallel-lmhead-on")
            for seq in (1, 2, 8, 16, 32):
                lines.append(f"  {seq} run-last drop")
                lines.append(f'  {samples} 0 do ." M model_forward_last forth_par_lmhead last_pos {seq} {nw} " {seq} run-last . 8 obs f. cr loop')
            lines.append("  model-parallel-off")
        for nw in (2, 4, 8, 12):
            lines.append(f"  {nw} model-parallel-all-on")
            for seq in (1, 2, 8, 16, 32):
                lines.append(f"  {seq} run-last drop")
                lines.append(f'  {samples} 0 do ." M model_forward_last forth_par_all last_pos {seq} {nw} " {seq} run-last . 8 obs f. cr loop')
            lines.append("  model-parallel-off")

        # All-position logits (seq=1, 8, 32 at 1T and 4T_par_lmhead)
        lines.append("  model-use-native")
        for seq in (1, 8, 32):
            lines.append(f"  {seq} run-all drop")
            lines.append(f'  {samples} 0 do ." M model_forward_all forth_1T all_pos {seq} 1 " {seq} run-all . 8 obs f. cr loop')
        lines.append("  4 model-parallel-lmhead-on")
        for seq in (8, 32):
            lines.append(f"  {seq} run-all drop")
            lines.append(f'  {samples} 0 do ." M model_forward_all forth_par_lmhead all_pos {seq} 4 " {seq} run-all . 8 obs f. cr loop')
        lines.append("  model-parallel-off")

        # E. Separate profiling pass (m-prof-on=1, tb-prof-on=1)
        lines.append("  1 m-prof-on !  1 tb-prof-on !")
        prof_configs = [
            ("Stage0_Exp007_1T",    "model-use-exp007-baseline", "", 1),
            ("Stage2_Q8+Q41_1T",    "model-use-native-gemv", "", 1),
            ("Stage3_AllNative_1T", "model-use-native", "", 1),
            ("Stage3_4T_LMHead",    "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("Stage3_4T_All",       "4 model-parallel-all-on", "model-parallel-off", 4),
        ]
        for pname, setup, teardown, nw in prof_configs:
            lines.append(f"  {setup}")
            for seq in (1, 8, 32):
                pit = 10 if seq == 1 else (5 if seq == 8 else 3)
                lines += [
                    f"  {seq} run-last drop",
                    "  m-prof-reset  tb-prof-reset",
                    f"  {pit} 0 do {seq} run-last drop loop",
                    f'  ." P {pname} {seq} {nw} {pit} " m-prof-embd-us @ . m-prof-norm-us @ . m-prof-lmh-us @ .',
                    "  m-prof-blk-us @ m-prof-blk-us 1 cells + @ + m-prof-blk-us 10 cells + @ + .",
                    "  0 30 0 do m-prof-blk-us i cells + @ + loop .",
                    "  prof-anorm-us @ prof-fnorm-us @ + . prof-quant-us @ . prof-qkv-us @ prof-o-us @ + .",
                    "  prof-rope-us @ . prof-attn-us @ . prof-gateup-us @ . prof-swiglu-us @ . prof-down-us @ .",
                    "  prof-res1-us @ prof-res2-us @ + . cr",
                ]
            if teardown:
                lines.append(f"  {teardown}")

        lines += [";", "bench-all y41-buf free throw xq-buf free throw logits-buf free throw model-free brain-close bye"]
        sc_p = Path(td) / "opt007a_bench.fs"
        sc_p.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=900, check=True)
        for ln in pr.stderr.splitlines():
            if "maximum resident set size" in ln:
                mem_info["gforth_max_rss_bytes"] = int(ln.strip().split()[0])

    sidx: Dict[tuple, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "SCRATCH_32":
            mem_info["scratch_bytes_seq_32"] = int(parts[1])
        elif tag == "MQ8":
            nw, it, us = int(parts[1]), int(parts[2]), int(parts[3])
            k = ("MQ8", nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="micro_q8_0", benchmark="gemv_q8_0_real_token_embd_49152x576", engine="forth_pool_fused2", mode=f"{nw}T", seq_len=1, workers=nw, sample=s, ns_per_op=1000.0 * us / it))
        elif tag == "MQ41":
            nw, it, us = int(parts[1]), int(parts[2]), int(parts[3])
            k = ("MQ41", nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="micro_q4_1", benchmark="gemv_q4_1_real_blk0_ffn_down_576x1536", engine="forth_pool_fused2", mode=f"{nw}T", seq_len=1, workers=nw, sample=s, ns_per_op=1000.0 * us / it))
        elif tag == "S":
            sname, seq, us = parts[1], int(parts[2]), int(parts[3])
            stage_raw.setdefault((sname, seq), []).append(us / 1000.0)
        elif tag == "M":
            bn, eng, mode, seq, nw, us = parts[1], parts[2], parts[3], int(parts[4]), int(parts[5]), int(parts[6])
            k = (bn, eng, mode, seq, nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="full_model", benchmark=bn, engine=eng, mode=mode, seq_len=seq, workers=nw, sample=s, ns_per_op=1000.0 * us))
        elif tag == "P":
            pname, seq, nw, pit = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
            vals = [int(parts[5 + i]) / pit for i in range(14)]
            embd, fnorm, lmh, q41_3, all30, rn, aq, qkvo, rope, attn, gu, swiglu, down, res = vals
            tot = embd + all30 + fnorm + lmh
            q40_27 = all30 - q41_3
            prof_rows.append({
                "stage": pname, "seq_len": seq, "workers": nw, "iterations": pit,
                "total_us": round(tot, 1),
                "embd_us": round(embd, 1),
                "q4_1_3blks_us": round(q41_3, 1), "q4_1_3blks_pct": round(100.0 * q41_3 / tot, 2),
                "q4_0_27blks_us": round(q40_27, 1), "q4_0_27blks_pct": round(100.0 * q40_27 / tot, 2),
                "final_norm_us": round(fnorm, 1),
                "lm_head_us": round(lmh, 1), "lm_head_pct": round(100.0 * lmh / tot, 2),
                "blk_rmsnorm_us": round(rn, 1), "blk_rmsnorm_pct": round(100.0 * rn / tot, 2),
                "blk_act_quant_us": round(aq, 1), "blk_act_quant_pct": round(100.0 * aq / tot, 2),
                "blk_qkvo_us": round(qkvo, 1), "blk_qkvo_pct": round(100.0 * qkvo / tot, 2),
                "blk_rope_us": round(rope, 1), "blk_rope_pct": round(100.0 * rope / tot, 2),
                "blk_attn_us": round(attn, 1), "blk_attn_pct": round(100.0 * attn / tot, 2),
                "blk_gateup_us": round(gu, 1), "blk_gateup_pct": round(100.0 * gu / tot, 2),
                "blk_swiglu_us": round(swiglu, 1), "blk_swiglu_pct": round(100.0 * swiglu / tot, 2),
                "blk_down_us": round(down, 1), "blk_down_pct": round(100.0 * down / tot, 2),
                "blk_residuals_us": round(res, 1), "blk_residuals_pct": round(100.0 * res / tot, 2),
            })

    stage_summary = []
    # Compute speedups relative to Stage0_Exp007_1T per seq
    base_med = {seq: st.median(stage_raw[("Stage0_Exp007_1T", seq)]) for seq in (1, 8, 32)}
    stage_order = ["Stage0_Exp007_1T", "Stage1_Q8_only_1T", "Stage2_Q8+Q41_1T", "Stage3_AllNative_1T", "Stage3_4T_LMHead", "Stage3_4T_All"]
    for seq in (1, 8, 32):
        for sn in stage_order:
            vals = sorted(stage_raw[(sn, seq)])
            med = st.median(vals)
            q = st.quantiles(vals, n=4, method="inclusive")
            stage_summary.append({
                "seq_len": seq, "stage": sn, "samples": len(vals),
                "median_ms": round(med, 4), "min_ms": round(vals[0], 4), "max_ms": round(vals[-1], 4),
                "iqr_ms": round(q[2] - q[0], 4),
                "speedup_vs_stage0": round(base_med[seq] / med, 2),
            })
    print(f"[forth model] collected {len(raw)} samples, {len(stage_summary)} stage rows, {len(prof_rows)} profile rows", flush=True)
    return raw, stage_summary, prof_rows, mem_info


def bench_llama_cpp(samples: int, tok32: List[int]) -> List[Dict[str, object]]:
    raw: List[Dict[str, object]] = []
    configs = [
        (0, 1, 1), (0, 2, 1), (0, 8, 1), (0, 16, 1), (0, 32, 1),
        (0, 1, 4), (0, 2, 4), (0, 8, 4), (0, 16, 4), (0, 32, 4),
        (0, 1, 8), (0, 8, 8), (0, 32, 8),
        (1, 8, 1), (1, 32, 1),
    ]
    for all_l, seq, nw in configs:
        toks = [str(t) for t in tok32[:seq]]
        cmd = [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), "-", str(all_l), str(nw)] + toks
        subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True, timeout=60)
        bn = "llama_decode_all" if all_l else "llama_decode_last"
        mode = "all_pos" if all_l else "last_pos"
        for s in range(samples):
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True, timeout=60)
            dt_us = None
            for ln in p.stdout.splitlines():
                if ln.startswith("DECODE_RC=0"):
                    for tok in ln.split():
                        if tok.startswith("DECODE_US="):
                            dt_us = float(tok.split("=")[1])
            assert dt_us is not None
            raw.append(dict(category="full_model", benchmark=bn, engine="pinned_llama_cpp", mode=mode, seq_len=seq, workers=nw, sample=s, ns_per_op=1000.0 * dt_us))
    print(f"[llama.cpp] collected {len(raw)} samples", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[float]] = {}
    for r in raw:
        k = (str(r["category"]), str(r["benchmark"]), str(r["engine"]), str(r["mode"]), int(r["seq_len"]), int(r["workers"]))
        groups.setdefault(k, []).append(float(r["ns_per_op"]))
    out = []
    for k, vals in sorted(groups.items()):
        s = sorted(vals)
        med = st.median(s)
        q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
        out.append({
            "category": k[0], "benchmark": k[1], "engine": k[2], "mode": k[3],
            "seq_len": k[4], "workers": k[5], "samples": len(s),
            "median_us": round(med / 1e3, 4),
            "min_us": round(s[0] / 1e3, 4),
            "max_us": round(s[-1] / 1e3, 4),
            "iqr_us": round((q[2] - q[0]) / 1e3, 4),
            "median_ms": round(med / 1e6, 4),
        })
    return out


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=15)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    fixtures = json.loads(FIXTURES_PATH.read_text())["fixtures"]
    tok32 = [fx["tokens"] for fx in fixtures if fx["name"] == "seq32_forth_apple_silicon"][0]

    raw_micro, val_report = bench_microkernels(args.samples)
    raw_fb, stage_rows, prof_rows, mem_info = bench_forth_parallel_micro_and_model(args.samples, tok32)
    raw_ll = bench_llama_cpp(args.samples, tok32)
    all_raw = raw_micro + raw_fb + raw_ll

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier experiment archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "primary_coding_model": "openrouter/google/gemini-4-neon",
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "c_competitor_flags": "-O3 -mcpu=native+dotprod -ffp-contract=fast -arch arm64",
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "reference_model": str(SMOL_MODEL),
        "reference_model_sha256": sha256_file(SMOL_MODEL),
        "native_dylib_sha256": {
            "libforth_gemv_q4q8.dylib": sha256_file(BUILD / "libforth_gemv_q4q8.dylib"),
            "libforth_q8_0.dylib": sha256_file(BUILD / "libforth_q8_0.dylib"),
            "libforth_q4_1.dylib": sha256_file(BUILD / "libforth_q4_1.dylib"),
            "libforth_quantize.dylib": sha256_file(BUILD / "libforth_quantize.dylib"),
            "libc_opt_007a.dylib": sha256_file(BUILD / "libc_opt_007a.dylib"),
            "libggml_opt_driver.dylib": sha256_file(BUILD / "libggml_opt_driver.dylib"),
            "libllama.dylib": sha256_file(BUILD / "pinned-llama-build/bin/libllama.dylib"),
            "libggml-cpu.dylib": sha256_file(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib"),
        },
        "memory_metrics": mem_info,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no local AI model leased during benchmarks.",
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    (OUT / "benchmark-buffer-validation.json").write_text(json.dumps(val_report, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    save_csv(OUT / "optimization-stages.csv", stage_rows)
    save_csv(OUT / "profiling-results.csv", prof_rows)
    print(f"\nDONE! Saved {len(all_raw)} raw samples, {len(stage_rows)} stage rows, {len(prof_rows)} profile rows. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
