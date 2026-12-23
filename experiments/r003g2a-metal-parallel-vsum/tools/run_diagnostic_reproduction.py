#!/usr/bin/env python3
"""R003.G.2A Milestone 1 — reproduce the R003.G.1 diagnostic output-parallel
strict V-accumulation result on the current repository state.

The production shader is the archived R003.F.4D assembled shader (read-only).
The non-production diagnostic kernel is the archived R003.G.1
`diag_attn_vsum_f32_exact_perdim` appended only in this harness, exactly as in
R003.G.1 `run_fidelity_cost.py`. Both kernels are timed through the same
synchronous single-dispatch bridge path with identical inputs, buffers,
parameter struct, warmup and repetitions.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
from metal_ctypes import MetalContext, pack_u32s, f32_bits  # noqa: E402
import host_conditions  # noqa: E402

PROD_SHADER = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"
DIAG_SHADER = ROOT / "experiments/r003g1-metal-performance-characterization/metal/r003g1-diag-kernels.metal"


def rng_normal(n, seed=1, scale=1.0, outlier=128):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float32) * np.float32(scale)
    if outlier:
        mask = rng.random(n) < (1.0 / outlier)
        x[mask] *= np.float32(3.5)
    return x


def f32_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def read_u32(buf, n):
    return np.frombuffer(buf.read(n * 4), dtype=np.uint32).copy()


def read_f32(buf, n):
    return np.frombuffer(buf.read(n * 4), dtype=np.float32).copy()


def diff_bits(ref: np.ndarray, alt: np.ndarray) -> dict:
    ref = np.ascontiguousarray(ref, dtype=np.float32)
    alt = np.ascontiguousarray(alt, dtype=np.float32)
    ru = ref.view(np.uint32)
    au = alt.view(np.uint32)
    diffs = np.flatnonzero(ru != au)
    return {
        "elements": int(ref.size),
        "bitwise_different_elements": int(diffs.size),
        "first_diff_indices": [int(x) for x in diffs[:8]],
        "ref_nonfinite": int(np.sum(~np.isfinite(ref))),
        "alt_nonfinite": int(np.sum(~np.isfinite(alt))),
        "max_abs_error": float(np.max(np.abs(ref.astype(np.float64) - alt.astype(np.float64))))
        if ref.size else 0.0,
    }


def timed_dispatch_rows(ctx, pipe, buffers, params, grid, threads, warmup, reps):
    for _ in range(warmup):
        ctx.dispatch(pipe, buffers, params, grid, threads)
    rows = []
    for _ in range(reps):
        r = ctx.dispatch(pipe, buffers, params, grid, threads)
        rows.append({k: float(v) for k, v in r.items()})
    g = sorted(r["gpu_ms"] for r in rows)
    c = sorted(r["command_ms"] for r in rows)
    w = sorted(r["wait_ms"] for r in rows)
    import statistics
    return {
        "reps": reps,
        "warmup": warmup,
        "geometry": {"grid": list(grid), "threads": list(threads)},
        "gpu_ms_median": statistics.median(g),
        "gpu_ms_min": g[0],
        "gpu_ms_max": g[-1],
        "command_ms_median": statistics.median(c),
        "command_ms_min": c[0],
        "command_ms_max": c[-1],
        "wait_ms_median": statistics.median(w),
        "wait_ms_min": w[0],
        "wait_ms_max": w[-1],
        "gpu_samples_ms": g,
        "command_samples_ms": c,
        "wait_samples_ms": w,
    }


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    ctx = MetalContext()
    lib = ctx.library(PROD_SHADER.read_text() + "\n\n" + DIAG_SHADER.read_text())
    pipes = {}

    def pipe(name):
        if name not in pipes:
            pipes[name] = ctx.pipeline(lib, name)
        return pipes[name]

    # Exact R003.G.1 fixture: 27B geometry, L=547, B=1, normal finite inputs.
    nh, nkv, hd = 24, 4, 256
    qdim, kvdim = nh * hd, nkv * hd
    L = 547
    slot0 = L - 1
    groups = (hd + 63) // 64
    prob_stride = L

    q = rng_normal(qdim, seed=201, scale=1.0)
    kv = rng_normal(L * kvdim, seed=202, scale=1.0)
    kvv = rng_normal(L * kvdim, seed=203, scale=1.0)
    qbuf = ctx.buffer(qdim * 4 + 64, f32_bytes(q))
    kb = ctx.buffer(L * kvdim * 4 + 64, f32_bytes(kv))
    vb = ctx.buffer(L * kvdim * 4 + 64, f32_bytes(kvv))
    probs = ctx.buffer(L * nh * 4 + 64)
    maxb = ctx.buffer(nh * 4 + 64)
    expb = ctx.buffer(nh * L * 8 + 64)

    # Produce probabilities exactly as R003.G.1 did: strict scores -> max ->
    # exact exp -> exact norm.
    p_scores = pack_u32s(1, L, nh, nkv, hd, qdim, kvdim, 0x3D800000, slot0, prob_stride, 0, 0)
    ctx.dispatch(pipe("r4d_attn_scores_f32_exact"),
                 [(qbuf.handle, 0), (kb.handle, 0), (probs.handle, 0)],
                 p_scores, (L, nh, 1), (32, 1, 1))
    p_sm = pack_u32s(1, nh, slot0, prob_stride, 0, 0)
    ctx.dispatch(pipe("r4d_attn_softmax_max_f32"),
                 [(probs.handle, 0), (maxb.handle, 0)],
                 p_sm, (nh, 1, 1), (128, 1, 1))
    ctx.dispatch(pipe("r4d_attn_exp_f64_exact"),
                 [(probs.handle, 0), (maxb.handle, 0), (expb.handle, 0)],
                 p_sm, (L, nh, 1), (32, 1, 1))
    ctx.dispatch(pipe("r4d_attn_softmax_norm_f32_exact"),
                 [(expb.handle, 0), (probs.handle, 0)],
                 p_sm, (nh, 1, 1), (128, 1, 1))
    probs_out = read_f32(probs, nh * L).reshape(nh, L)

    out_orig = ctx.buffer(qdim * 4 + 64)
    out_opt = ctx.buffer(qdim * 4 + 64)
    p_vsum = pack_u32s(1, nh, nkv, hd, qdim, kvdim, prob_stride, slot0, groups, 0, 0, 0)

    warmup = 2
    reps = 9
    t_orig = timed_dispatch_rows(
        ctx, pipe("r4d_attn_vsum_f32_exact"),
        [(probs.handle, 0), (vb.handle, 0), (out_orig.handle, 0)],
        p_vsum, (groups, nh, 1), (32, 1, 1), warmup, reps)
    v_orig = read_u32(out_orig, qdim)
    t_opt = timed_dispatch_rows(
        ctx, pipe("diag_attn_vsum_f32_exact_perdim"),
        [(probs.handle, 0), (vb.handle, 0), (out_opt.handle, 0)],
        p_vsum, (hd, nh, 1), (32, 1, 1), warmup, reps)
    v_opt = read_u32(out_opt, qdim)
    v_orig_f = v_orig.view(np.float32)
    v_opt_f = v_opt.view(np.float32)
    diff = diff_bits(v_orig_f, v_opt_f)

    # Repeatability: dispatch each kernel again and compare output bits.
    ctx.dispatch(pipe("r4d_attn_vsum_f32_exact"),
                 [(probs.handle, 0), (vb.handle, 0), (out_orig.handle, 0)],
                 p_vsum, (groups, nh, 1), (32, 1, 1))
    ctx.dispatch(pipe("diag_attn_vsum_f32_exact_perdim"),
                 [(probs.handle, 0), (vb.handle, 0), (out_opt.handle, 0)],
                 p_vsum, (hd, nh, 1), (32, 1, 1))
    v_orig2 = read_u32(out_orig, qdim)
    v_opt2 = read_u32(out_opt, qdim)
    repeat = {
        "incumbent_identical": bool(np.array_equal(v_orig, v_orig2)),
        "optimized_identical": bool(np.array_equal(v_opt, v_opt2)),
    }

    # Control: same kernels with production probability stride (capacity 4096)
    # and poisoned padding, to expose the compact-stride limitation of the
    # original diagnostic. This is diagnostic-only evidence for KERNEL-DESIGN.
    cap = 4096
    probs_cap = ctx.buffer(nh * cap * 4 + 64)
    # poison all, then write only valid prefix per row
    probs_cap.fill(0xA5)
    raw = probs_cap.read(nh * cap * 4)
    arr = np.frombuffer(raw, dtype=np.uint32).copy().reshape(nh, cap)
    arr[:, :L] = probs_out.view(np.uint32)
    probs_cap.write(arr.tobytes(), 0)
    out_cap_o = ctx.buffer(qdim * 4 + 64)
    out_cap_p = ctx.buffer(qdim * 4 + 64)
    p_vsum_cap = pack_u32s(1, nh, nkv, hd, qdim, kvdim, cap, slot0, groups, 0, 0, 0)
    ctx.dispatch(pipe("r4d_attn_vsum_f32_exact"),
                 [(probs_cap.handle, 0), (vb.handle, 0), (out_cap_o.handle, 0)],
                 p_vsum_cap, (groups, nh, 1), (32, 1, 1))
    ctx.dispatch(pipe("diag_attn_vsum_f32_exact_perdim"),
                 [(probs_cap.handle, 0), (vb.handle, 0), (out_cap_p.handle, 0)],
                 p_vsum_cap, (hd, nh, 1), (32, 1, 1))
    diff_cap = diff_bits(read_f32(out_cap_o, qdim), read_f32(out_cap_p, qdim))

    speedup = t_orig["gpu_ms_median"] / t_opt["gpu_ms_median"]
    res = {
        "description": "Milestone 1 reproduction of R003.G.1 diagnostic output-parallel strict vsum",
        "production_shader": str(PROD_SHADER.relative_to(ROOT)),
        "production_shader_sha256": hashlib.sha256(PROD_SHADER.read_bytes()).hexdigest(),
        "diagnostic_shader": str(DIAG_SHADER.relative_to(ROOT)),
        "diagnostic_shader_sha256": hashlib.sha256(DIAG_SHADER.read_bytes()).hexdigest(),
        "fixture": {
            "model_shape": "27B",
            "B": 1, "L": L, "nh": nh, "nkv": nkv, "hd": hd, "qdim": qdim, "kvdim": kvdim,
            "slot0": slot0, "groups": groups, "prob_stride": prob_stride,
            "domain": "normal finite F32 Q/K/V and strict exact softmax probabilities (seeds 201/202/203)",
        },
        "production_geometry": {"kernel": "r4d_attn_vsum_f32_exact",
                                "grid": [groups, nh, 1], "threads": [32, 1, 1]},
        "diagnostic_geometry": {"kernel": "diag_attn_vsum_f32_exact_perdim",
                                "grid": [hd, nh, 1], "threads": [32, 1, 1]},
        "timing_boundary": "same synchronous single-dispatch path (fbm_dispatch_offsets via metal_ctypes.dispatch); GPU = command GPUEnd-GPUStart; client = command wait/command_ms; identical buffers, params, warmup=2, reps=9",
        "timings": {"incumbent": t_orig, "diagnostic_perdim": t_opt},
        "speedup_gpu_median": speedup,
        "speedup_client_command_median": t_orig["command_ms_median"] / t_opt["command_ms_median"],
        "errors": {"diagnostic_vs_incumbent_compact_stride": diff,
                   "diagnostic_vs_incumbent_production_stride_4096_poisoned": diff_cap},
        "repeatability": repeat,
        "weights_read_per_dispatch_bytes": L * kvdim * 4,
        "logical_vsum_fma_count": nh * hd * L,
        "all_ok": bool(diff["bitwise_different_elements"] == 0 and
                       diff_cap["bitwise_different_elements"] == 0 and
                       all(repeat.values()) and speedup > 1.0),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    (EV / "diagnostic-reproduction.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({
        "incumbent_gpu_ms_median": t_orig["gpu_ms_median"],
        "incumbent_gpu_ms_range": [t_orig["gpu_ms_min"], t_orig["gpu_ms_max"]],
        "optimized_gpu_ms_median": t_opt["gpu_ms_median"],
        "optimized_gpu_ms_range": [t_opt["gpu_ms_min"], t_opt["gpu_ms_max"]],
        "speedup_gpu_median": speedup,
        "speedup_client_command_median": res["speedup_client_command_median"],
        "bit_diffs": diff["bitwise_different_elements"],
        "bit_diffs_prod_stride": diff_cap["bitwise_different_elements"],
        "repeatability": repeat,
        "all_ok": res["all_ok"],
    }, indent=2))
    ctx.close()
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
