#!/usr/bin/env python3
"""R003.G.1 — Diagnostic strict-vs-native numerical fidelity cost harness.

Isolated non-production experiments. Compares production strict kernels against
existing research candidates and diagnostic native-GPU alternatives on real
model tensor shapes (real 27B weights where applicable). Records timing,
relative speed, numerical error, distribution change, nonfinite behavior, and
applicable domain. Does not modify production inference or numerical gates.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from metal_ctypes import MetalContext, pack_u32s, pack_u64s, f32_bits, bits_f32  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402

MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
PROD_SHADER = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"
DIAG_SHADER = EXP / "metal/r003g1-diag-kernels.metal"


def rng_normal(n, seed=1, scale=1.0, outlier=128):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n).astype(np.float32) * np.float32(scale)
    if outlier:
        mask = rng.random(n) < (1.0 / outlier)
        x[mask] *= np.float32(3.5)
    return x


def f32_bytes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def read_f32(buf, n):
    return np.frombuffer(buf.read(n * 4), dtype=np.float32).copy()


def read_u32(buf, n):
    return np.frombuffer(buf.read(n * 4), dtype=np.uint32).copy()


def read_f64(buf, n):
    return np.frombuffer(buf.read(n * 8), dtype=np.float64).copy()


def metrics(ref: np.ndarray, alt: np.ndarray, label: str = "") -> dict:
    ref = np.asarray(ref, dtype=np.float64)
    alt = np.asarray(alt, dtype=np.float64)
    fin_ref = np.isfinite(ref)
    fin_alt = np.isfinite(alt)
    both = fin_ref & fin_alt
    diff = np.zeros_like(ref)
    diff[both] = alt[both] - ref[both]
    absd = np.abs(diff)
    max_abs = float(np.max(absd)) if absd.size else 0.0
    scale = np.maximum(np.maximum(np.abs(ref), np.abs(alt)), 1e-30)
    srel = absd / scale
    max_srel = float(np.max(srel)) if srel.size else 0.0
    r_vals = ref[fin_ref]
    a_vals = alt[fin_alt]
    def stats(v):
        if v.size == 0:
            return {}
        return {"mean": float(np.mean(v)), "std": float(np.std(v)),
                "min": float(np.min(v)), "max": float(np.max(v)),
                "p50": float(np.percentile(v, 50)), "p99": float(np.percentile(v, 99))}
    bit_diffs = int(np.sum(np.asarray(ref, dtype=np.float32).view(np.uint32) !=
                           np.asarray(alt, dtype=np.float32).view(np.uint32)))
    return {
        "label": label,
        "elements": int(ref.size),
        "bitwise_different_elements": bit_diffs,
        "max_abs_error": max_abs,
        "max_scaled_relative_error": max_srel,
        "mean_abs_error": float(np.mean(absd)) if absd.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "nonfinite_ref": int(np.sum(~fin_ref)),
        "nonfinite_alt": int(np.sum(~fin_alt)),
        "nonfinite_class_mismatch": int(np.sum(fin_ref != fin_alt)),
        "ref_distribution": stats(r_vals),
        "alt_distribution": stats(a_vals),
        "distribution_mean_shift": (float(np.mean(a_vals)) - float(np.mean(r_vals))) if r_vals.size and a_vals.size else None,
        "distribution_std_ratio": (float(np.std(a_vals)) / float(np.std(r_vals))) if r_vals.size and a_vals.size and np.std(r_vals) > 0 else None,
    }


def summarize_timing(times: dict[str, dict], base_key: str | None = None) -> dict:
    if base_key is None:
        base_key = next((k for k in times if k.startswith("strict")), next(iter(times)))
    base = times[base_key]["gpu_ms_median"]
    out = {}
    for k, v in times.items():
        out[k] = {
            "gpu_ms_median": v["gpu_ms_median"],
            "gpu_ms_min": v["gpu_ms_min"],
            "gpu_ms_max": v["gpu_ms_max"],
            "relative_to_strict_time": (base / v["gpu_ms_median"]) if v["gpu_ms_median"] > 0 else None,
            "strict_over_alt_speedup": (base / v["gpu_ms_median"]) if v["gpu_ms_median"] > 0 else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "fidelity-cost.json"))
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    ctx = MetalContext()
    lib = ctx.library(PROD_SHADER.read_text() + "\n\n" + DIAG_SHADER.read_text())
    gg = parse_gguf_independent(MODEL_27B)
    tensors = {t.name: t for t in gg.tensors}
    wbuf = ctx.wrap_file(MODEL_27B)
    eps32 = float(np.float32(1.0e-6))
    eps64 = struct.unpack("<Q", struct.pack("<d", eps32))[0]
    eps_lo, eps_hi = eps64 & 0xFFFFFFFF, eps64 >> 32
    out = {
        "description": "Diagnostic strict-vs-native isolated operation contrasts on 27B shapes; non-production",
        "diagnostic_shader": str(DIAG_SHADER.relative_to(ROOT)),
        "diagnostic_shader_sha256": __import__("hashlib").sha256(DIAG_SHADER.read_bytes()).hexdigest(),
        "production_shader_sha256": __import__("hashlib").sha256(PROD_SHADER.read_bytes()).hexdigest(),
        "model": str(MODEL_27B),
        "experiments": {},
    }
    pipe_cache = {}
    def pipe(name):
        if name not in pipe_cache:
            pipe_cache[name] = ctx.pipeline(lib, name)
        return pipe_cache[name]

    # Prime shared-host GPU power/scheduling state with a short grouped Q8
    # workload and check the same control kernel before starting contrasts.
    tctrl = tensors["blk.0.attn_qkv.weight"]
    Mc, Kc = tctrl.dims[1], tctrl.dims[0]
    blocks_c = Kc // 32
    qc = bytearray(blocks_c * 34)
    for bi in range(blocks_c):
        struct.pack_into("<e", qc, bi * 34, 0.02)
        for j in range(32):
            qc[bi * 34 + 2 + j] = (j % 17) & 0xFF
    qin = ctx.buffer(len(qc) + 64, bytes(qc))
    qout = ctx.buffer(Mc * 4 + 64)
    p_q8 = pipe("q8_0_projection_fused2_s32_r1")
    qbufs = [(wbuf.handle, tctrl.file_offset), (qin.handle, 0), (qout.handle, 0)]
    qparams = pack_u32s(1, Mc, Kc, 0)
    qgrid = (Mc * 32, 1, 1)
    qthreads = (128, 1, 1)
    qop = {"pipe": p_q8, "buffers": qbufs, "params": qparams,
           "grid": qgrid, "threads": qthreads}
    for attempt in range(5):
        ctx.group_bench([qop], repeats=200, barrier_between=True, warmup=0)
        rc = ctx.bench(p_q8, qbufs, qparams, qgrid, qthreads, warmup=2, reps=7)
        print(f"[prime] attempt={attempt} q8_control_gpu={rc['gpu_ms_median']*1000:.1f}us", flush=True)
        if rc["gpu_ms_median"] < 0.4:
            break

    def bench(name, kernel, buffers, params, grid, threads, warmup=2, reps=5):
        r = ctx.bench(pipe(kernel), buffers, params, grid, threads, warmup=warmup, reps=reps)
        return r

    # ------------------------------------------------------------------
    # 1. BF16 projection: strict certified vs double-single tree vs FP32
    # ------------------------------------------------------------------
    bf_rows = []
    for tname, M, K, B in [
        ("output.weight", 248320, 5120, 1),
        ("blk.3.attn_q.weight", 12288, 5120, 1),
        ("blk.3.attn_q.weight", 12288, 5120, 32),
    ]:
        t = tensors[tname]
        x = rng_normal(B * K, seed=100 + B + M, scale=1.0)
        xbuf = ctx.buffer(B * K * 4 + 64, f32_bytes(x))
        ybufs = {k: ctx.buffer(B * M * 4 + 64) for k in
                 ("bf16_a6_strict_dd_cert_s8", "bf16_a5_strict_s8_u32",
                  "bf16_b1_dd_tree_s8", "bf16_c1_f32_gemv_s32", "bf16_c2_f32_gemm_t8_r4_b4")}
        # Grid geometry from archived bf16-research-bench.
        def grid_for(k, B, M):
            if k in ("bf16_a6_strict_dd_cert_s8", "bf16_a5_strict_s8_u32", "bf16_b1_dd_tree_s8"):
                return (math.ceil(M / 16) * 128, B, 1), (128, 1, 1)
            if k == "bf16_c1_f32_gemv_s32":
                return (math.ceil(M / 4) * 128, B, 1), (128, 1, 1)
            if k == "bf16_c2_f32_gemm_t8_r4_b4":
                return (math.ceil(math.ceil(M / 4) / 8) * 64, math.ceil(B / 4), 1), (64, 1, 1)
            raise KeyError(k)
        times = {}
        outputs = {}
        for k, yb in ybufs.items():
            g, th = grid_for(k, B, M)
            params = pack_u32s(B, M, K, M)
            times[k] = bench(f"{k}_B{B}", k, [(wbuf.handle, t.file_offset), (xbuf.handle, 0), (yb.handle, 0)],
                             params, g, th, reps=args.reps if B == 1 else 3)
            outputs[k] = read_f32(yb, B * M)
        strict = outputs["bf16_a6_strict_dd_cert_s8"]
        record = {
            "contrast": "BF16 projection strict certified a6 vs existing research candidates",
            "tensor": tname, "shape": {"B": B, "M": M, "K": K},
            "domain": "real 27B BF16 weights; deterministic normal+outlier F32 activations (finite, normal-range)",
            "timings": summarize_timing(times, "bf16_a6_strict_dd_cert_s8"),
            "errors_vs_strict": {k: metrics(strict, v, k) for k, v in outputs.items() if k != "bf16_a6_strict_dd_cert_s8"},
        }
        out["experiments"][f"bf16_{tname.replace('.', '_')}_B{B}"] = record
        print("BF16", tname, "B", B, {k: round(v["gpu_ms_median"], 4) for k, v in times.items()}, flush=True)

    # Common attention dimensions (27B)
    nh, nkv, hd = 24, 4, 256
    qdim, kvdim = nh * hd, nkv * hd
    L = 547
    slot0 = L - 1
    # ------------------------------------------------------------------
    # 2. Attention scores strict vs native; plus strict with fallback inputs
    # ------------------------------------------------------------------
    q = rng_normal(qdim, seed=201, scale=1.0)
    kv = rng_normal(L * kvdim, seed=202, scale=1.0)
    qbuf = ctx.buffer(qdim * 4 + 64, f32_bytes(q))
    kvbuf = ctx.buffer(L * kvdim * 4 + 64, f32_bytes(kv))
    probs_s = ctx.buffer(L * nh * 4 + 64)
    probs_n = ctx.buffer(L * nh * 4 + 64)
    p_scores = pack_u32s(1, L, nh, nkv, hd, qdim, kvdim, 0x3D800000, slot0, L, 0, 0)
    g_scores = (L, nh, 1); th_scores = (32, 1, 1)
    bufs_s = [(qbuf.handle, 0), (kvbuf.handle, 0), (probs_s.handle, 0)]
    bufs_n = [(qbuf.handle, 0), (kvbuf.handle, 0), (probs_n.handle, 0)]
    t_strict = bench("scores_strict", "r4d_attn_scores_f32_exact", bufs_s, p_scores, g_scores, th_scores, reps=args.reps)
    out_s = read_f32(probs_s, L * nh)
    t_native = bench("scores_native", "diag_attn_scores_f32_native", bufs_n, p_scores, g_scores, th_scores, reps=args.reps)
    out_n = read_f32(probs_n, L * nh)
    # fallback-triggering input: zeros/subnormals in some Q/K entries
    q_fb = q.copy(); q_fb[0::97] = 0.0; q_fb[3::211] = np.float32(1e-40)
    kv_fb = kv.copy(); kv_fb[5::503] = 0.0
    qfb = ctx.buffer(qdim * 4 + 64, f32_bytes(q_fb))
    kvfb = ctx.buffer(L * kvdim * 4 + 64, f32_bytes(kv_fb))
    probs_fb = ctx.buffer(L * nh * 4 + 64)
    t_fb = bench("scores_strict_fallback_mix", "r4d_attn_scores_f32_exact",
                 [(qfb.handle, 0), (kvfb.handle, 0), (probs_fb.handle, 0)], p_scores, g_scores, th_scores, reps=3)
    out["experiments"]["attention_scores_L547"] = {
        "contrast": "strict attention scores vs native FP32 accumulation; plus strict exact-fallback mix",
        "shape": {"B": 1, "L": L, "nh": nh, "nkv": nkv, "hd": hd},
        "domain": "normal-range finite F32 Q/K; fallback-mix inserts exact zeros/subnormal operands",
        "timings": {
            "strict_normal": {k: t_strict[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "native_fp32": {k: t_native[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_fallback_mix": {k: t_fb[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_over_native_speedup": t_strict["gpu_ms_median"] / t_native["gpu_ms_median"],
            "fallback_mix_over_normal": t_fb["gpu_ms_median"] / t_strict["gpu_ms_median"],
        },
        "errors_native_vs_strict": metrics(out_s, out_n, "native_vs_strict"),
    }

    # ------------------------------------------------------------------
    # 2b. Attention RoPE strict binary64-cached-table vs native f32 alternative
    # ------------------------------------------------------------------
    nrot = 64
    npairs = nrot // 2
    rope_vec = rng_normal(nh * hd, seed=208)
    rope_tbl = []
    base = 10000000.0
    for pos in range(L):
        for kk in range(npairs):
            theta = pos * (base ** ((-2.0 * kk) / nrot))
            rope_tbl.append(math.sin(theta)); rope_tbl.append(math.cos(theta))
    rope_tbl_b = struct.pack("<%dd" % len(rope_tbl), *rope_tbl)
    rvec_s = ctx.buffer(nh * hd * 4 + 64, f32_bytes(rope_vec))
    rvec_n = ctx.buffer(nh * hd * 4 + 64, f32_bytes(rope_vec))
    rtbl = ctx.buffer(len(rope_tbl_b) + 64, rope_tbl_b)
    p_rope = pack_u32s(1, nh, hd, nrot, hd, npairs, 0, 0)
    total_pairs = 1 * nh * npairs
    g_rope = (total_pairs, 1, 1); th_rope = (128, 1, 1)
    t_rs = bench("rope_strict", "r4d_attn_rope_neox_exact",
                 [(rvec_s.handle, 0), (rtbl.handle, 0)], p_rope, g_rope, th_rope, reps=args.reps)
    rvec_s.write(f32_bytes(rope_vec), 0)
    ctx.dispatch(pipe("r4d_attn_rope_neox_exact"), [(rvec_s.handle, 0), (rtbl.handle, 0)], p_rope, g_rope, th_rope)
    rope_out_s = read_f32(rvec_s, nh * hd)
    t_rn = bench("rope_native", "diag_attn_rope_f32_native",
                 [(rvec_n.handle, 0), (rtbl.handle, 0)], p_rope, g_rope, th_rope, reps=args.reps)
    rvec_n.write(f32_bytes(rope_vec), 0)
    ctx.dispatch(pipe("diag_attn_rope_f32_native"), [(rvec_n.handle, 0), (rtbl.handle, 0)], p_rope, g_rope, th_rope)
    rope_out_n = read_f32(rvec_n, nh * hd)
    out["experiments"]["attention_rope"] = {
        "contrast": "strict binary64-RoPE vs native f32 multiply/add with f32-converted table",
        "shape": {"B": 1, "heads": nh, "hd": hd, "n_rot": nrot},
        "domain": "normal finite Q vectors; cached table generated with server base 1e7",
        "timings": {"strict": t_rs, "native": t_rn,
                    "strict_over_native_speedup": t_rs["gpu_ms_median"] / t_rn["gpu_ms_median"]},
        "errors_native_vs_strict": metrics(rope_out_s, rope_out_n, "native_vs_strict"),
    }
    print("rope times", round(t_rs["gpu_ms_median"], 4), round(t_rn["gpu_ms_median"], 4), flush=True)

    # ------------------------------------------------------------------
    # 3/4. Softmax: strict max+exp+norm vs native exp stage and fused softmax
    # ------------------------------------------------------------------
    # Score probabilities buffer from strict scores; compute strict max/exp/norm
    scores_buf = ctx.buffer(L * nh * 4 + 64, read_f32(probs_s, L * nh).astype(np.float32).tobytes())
    maxb = ctx.buffer(nh * 4 + 64)
    expb = ctx.buffer(nh * L * 8 + 64)
    expn = ctx.buffer(nh * L * 4 + 64)
    probs_strict_sm = ctx.buffer(L * nh * 4 + 64, read_f32(probs_s, L * nh).astype(np.float32).tobytes())
    probs_native_sm = ctx.buffer(L * nh * 4 + 64, read_f32(probs_s, L * nh).astype(np.float32).tobytes())
    p_sm = pack_u32s(1, nh, slot0, L, 0, 0)
    g_rows = (nh, 1, 1); th_rows = (128, 1, 1)
    g_exp = (L, nh, 1); th_exp = (32, 1, 1)
    t_smax = bench("smax_strict", "r4d_attn_softmax_max_f32", [(scores_buf.handle, 0), (maxb.handle, 0)], p_sm, g_rows, th_rows, reps=args.reps)
    t_sexp = bench("sexp_strict", "r4d_attn_exp_f64_exact", [(scores_buf.handle, 0), (maxb.handle, 0), (expb.handle, 0)], p_sm, g_exp, th_exp, reps=args.reps)
    t_snorm = bench("snorm_strict", "r4d_attn_softmax_norm_f32_exact", [(expb.handle, 0), (probs_strict_sm.handle, 0)], p_sm, g_rows, th_rows, reps=args.reps)
    # native exp stage (same score/max)
    t_enat = bench("exp_native", "diag_attn_exp_f32_stage", [(scores_buf.handle, 0), (maxb.handle, 0), (expn.handle, 0)], p_sm, g_exp, th_exp, reps=args.reps)
    exp_strict64 = read_f64(expb, nh * L).reshape(nh, L)
    exp_native32 = read_f32(expn, nh * L).reshape(nh, L)
    # compare exp stage over valid positions only (per row nvalid = slot0+1 = L for B=1)
    exp_ref_f32 = exp_strict64.astype(np.float32)
    # fused native softmax
    t_nsm = bench("softmax_native_fused", "diag_attn_softmax_native_f32", [(probs_native_sm.handle, 0)], p_sm, g_rows, th_rows, reps=args.reps)
    # restore inputs and run each softmax once for numerical comparison
    scores_bytes = read_f32(probs_s, L * nh).astype(np.float32).tobytes()
    probs_native_sm.write(scores_bytes, 0)
    ctx.dispatch(pipe("r4d_attn_softmax_max_f32"), [(scores_buf.handle, 0), (maxb.handle, 0)], p_sm, g_rows, th_rows)
    ctx.dispatch(pipe("r4d_attn_exp_f64_exact"), [(scores_buf.handle, 0), (maxb.handle, 0), (expb.handle, 0)], p_sm, g_exp, th_exp)
    ctx.dispatch(pipe("r4d_attn_softmax_norm_f32_exact"), [(expb.handle, 0), (probs_strict_sm.handle, 0)], p_sm, g_rows, th_rows)
    ctx.dispatch(pipe("diag_attn_softmax_native_f32"), [(probs_native_sm.handle, 0)], p_sm, g_rows, th_rows)
    ps = read_f32(probs_strict_sm, L * nh).reshape(nh, L)
    pn = read_f32(probs_native_sm, L * nh).reshape(nh, L)
    top1_s = np.argmax(ps, axis=1)
    top1_n = np.argmax(pn, axis=1)
    out["experiments"]["attention_softmax_L547"] = {
        "contrast": "strict max+binary64 libm exp+norm vs native f32 exp stage and fused conventional softmax",
        "shape": {"B": 1, "L": L, "nh": nh},
        "domain": "scores produced by strict attention dot over normal finite Q/K",
        "timings": {
            "strict_max": {k: t_smax[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_exp": {k: t_sexp[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_norm": {k: t_snorm[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_total_sum_of_stages_ms": t_smax["gpu_ms_median"] + t_sexp["gpu_ms_median"] + t_snorm["gpu_ms_median"],
            "native_exp_stage": {k: t_enat[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "native_fused_softmax": {k: t_nsm[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_total_over_native_fused_speedup": (t_smax["gpu_ms_median"] + t_sexp["gpu_ms_median"] + t_snorm["gpu_ms_median"]) / t_nsm["gpu_ms_median"],
            "strict_exp_over_native_exp_speedup": t_sexp["gpu_ms_median"] / t_enat["gpu_ms_median"],
        },
        "errors_exp_native_vs_strict": metrics(exp_ref_f32.ravel(), exp_native32.ravel(), "native_exp_vs_strict"),
        "errors_softmax_native_vs_strict": metrics(ps.ravel(), pn.ravel(), "native_fused_vs_strict"),
        "top1_agreement_rows": int(np.sum(top1_s == top1_n)),
        "rows": nh,
        "row_sum_reference": {"strict_max_abs_dev_from_1": float(np.max(np.abs(ps.sum(axis=1) - 1.0))),
                              "native_max_abs_dev_from_1": float(np.max(np.abs(pn.sum(axis=1) - 1.0)))},
    }
    print("softmax times", t_smax["gpu_ms_median"], t_sexp["gpu_ms_median"], t_snorm["gpu_ms_median"], t_nsm["gpu_ms_median"], flush=True)

    # ------------------------------------------------------------------
    # 5. Vsum strict vs native same-mapping vs native per-dim
    # ------------------------------------------------------------------
    kvv = rng_normal(L * kvdim, seed=203, scale=1.0)
    kvvbuf = ctx.buffer(L * kvdim * 4 + 64, f32_bytes(kvv))
    probs_p = ctx.buffer(L * nh * 4 + 64, ps.astype(np.float32).tobytes())
    out_vs = ctx.buffer(qdim * 4 + 64)
    out_vn = ctx.buffer(qdim * 4 + 64)
    out_vd = ctx.buffer(qdim * 4 + 64)
    p_vsum = pack_u32s(1, nh, nkv, hd, qdim, kvdim, L, slot0, (hd + 63) // 64, 0, 0, 0)
    g_vs = ((hd + 63) // 64, nh, 1); th_vs = (32, 1, 1)
    bufs_vs = [(probs_p.handle, 0), (kvvbuf.handle, 0), (out_vs.handle, 0)]
    t_vs = bench("vsum_strict", "r4d_attn_vsum_f32_exact", bufs_vs, p_vsum, g_vs, th_vs, reps=args.reps)
    vs = read_f32(out_vs, qdim)
    t_vn = bench("vsum_native_same", "diag_attn_vsum_f32_native",
                 [(probs_p.handle, 0), (kvvbuf.handle, 0), (out_vn.handle, 0)], p_vsum, g_vs, th_vs, reps=args.reps)
    vn = read_f32(out_vn, qdim)
    t_vd = bench("vsum_native_perdim", "diag_attn_vsum_f32_perdim",
                 [(probs_p.handle, 0), (kvvbuf.handle, 0), (out_vd.handle, 0)], p_vsum,
                 (hd, nh, 1), (32, 1, 1), reps=args.reps)
    vd = read_f32(out_vd, qdim)
    out_ve = ctx.buffer(qdim * 4 + 64)
    t_ve = bench("vsum_exact_perdim", "diag_attn_vsum_f32_exact_perdim",
                 [(probs_p.handle, 0), (kvvbuf.handle, 0), (out_ve.handle, 0)], p_vsum,
                 (hd, nh, 1), (32, 1, 1), reps=args.reps)
    ve = read_f32(out_ve, qdim)
    out_vsimd = ctx.buffer(qdim * 4 + 64)
    t_vsimd = bench("vsum_native_simd_pos", "diag_attn_vsum_f32_simd_pos",
                    [(probs_p.handle, 0), (kvvbuf.handle, 0), (out_vsimd.handle, 0)], p_vsum,
                    (hd * 32, nh, 1), (32, 1, 1), reps=max(2, args.reps // 2))
    vsimd = read_f32(out_vsimd, qdim)
    out["experiments"]["attention_vsum_L547"] = {
        "contrast": "strict f32 exact FMA chain vs native f32 same mapping vs native output-parallel per-dim",
        "shape": {"B": 1, "L": L, "nh": nh, "nkv": nkv, "hd": hd},
        "domain": "strict softmax probabilities and normal finite V cache",
        "timings": {
            "strict": {k: t_vs[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "native_same_mapping": {k: t_vn[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "native_per_dim": {k: t_vd[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_over_native_same_speedup": t_vs["gpu_ms_median"] / t_vn["gpu_ms_median"],
            "strict_over_native_perdim_speedup": t_vs["gpu_ms_median"] / t_vd["gpu_ms_median"],
            "strict_exact_perdim": {k: t_ve[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_over_strict_exact_perdim_speedup": t_vs["gpu_ms_median"] / t_ve["gpu_ms_median"],
            "native_simd_pos": {k: t_vsimd[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")},
            "strict_over_native_simd_pos_speedup": t_vs["gpu_ms_median"] / t_vsimd["gpu_ms_median"],
        },
        "errors_native_same_vs_strict": metrics(vs, vn, "native_same_vs_strict"),
        "errors_native_perdim_vs_strict": metrics(vs, vd, "native_perdim_vs_strict"),
        "errors_strict_exact_perdim_vs_strict": metrics(vs, ve, "strict_exact_perdim_vs_strict"),
        "errors_native_simd_pos_vs_strict": metrics(vs, vsimd, "native_simd_pos_vs_strict"),
    }
    # vsum fallback-mix (zeros/subnormals trigger exact binary32 path)
    probs_fb = ps.copy()
    probs_fb[:, ::3] = 0.0
    probs_p_fbb = ctx.buffer(L * nh * 4 + 64, probs_fb.astype(np.float32).tobytes())
    out_vfb = ctx.buffer(qdim * 4 + 64)
    t_vfb = bench("vsum_strict_fallback_mix", "r4d_attn_vsum_f32_exact",
                  [(probs_p_fbb.handle, 0), (kvvbuf.handle, 0), (out_vfb.handle, 0)], p_vsum, g_vs, th_vs, reps=2)
    out["experiments"]["attention_vsum_L547"]["timings"]["strict_fallback_mix"] = {k: t_vfb[k] for k in ("gpu_ms_median", "gpu_ms_min", "gpu_ms_max")}
    out["experiments"]["attention_vsum_L547"]["timings"]["fallback_mix_over_normal"] = t_vfb["gpu_ms_median"] / t_vs["gpu_ms_median"]
    print("vsum times", t_vs["gpu_ms_median"], t_vn["gpu_ms_median"], t_vd["gpu_ms_median"], "fb", t_vfb["gpu_ms_median"], flush=True)

    # ------------------------------------------------------------------
    # 6. Attention gate strict vs native
    # ------------------------------------------------------------------
    xg = rng_normal(qdim, seed=204)
    qg = rng_normal(2 * qdim, seed=205)
    xgb = ctx.buffer(qdim * 4 + 64, f32_bytes(xg))
    qgb = ctx.buffer(2 * qdim * 4 + 64, f32_bytes(qg))
    gs = ctx.buffer(qdim * 4 + 64)
    gn = ctx.buffer(qdim * 4 + 64)
    p_gate = pack_u32s(1, nh, hd, qdim, 0, 0)
    g_gate = (qdim, 1, 1); th_gate = (128, 1, 1)
    t_gs = bench("gate_strict", "r4d_attn_gate_sigmoid_mul_f32_exact", [(xgb.handle, 0), (qgb.handle, 0), (gs.handle, 0)], p_gate, g_gate, th_gate, reps=args.reps)
    gsv = read_f32(gs, qdim)
    t_gn = bench("gate_native", "diag_attn_gate_f32_native", [(xgb.handle, 0), (qgb.handle, 0), (gn.handle, 0)], p_gate, g_gate, th_gate, reps=args.reps)
    gnv = read_f32(gn, qdim)
    out["experiments"]["attention_gate_qdim6144"] = {
        "contrast": "strict sigmoid*gate vs native f32 sigmoid multiply",
        "shape": {"B": 1, "qdim": qdim, "nh": nh, "hd": hd},
        "domain": "normal finite x and gate inputs",
        "timings": {"strict": t_gs, "native": t_gn,
                    "strict_over_native_speedup": t_gs["gpu_ms_median"] / t_gn["gpu_ms_median"]},
        "errors_native_vs_strict": metrics(gsv, gnv, "native_vs_strict"),
    }

    # ------------------------------------------------------------------
    # 7. Attention head RMSNorm strict vs native
    # ------------------------------------------------------------------
    rows_h = nh
    xh = rng_normal(rows_h * 2 * hd, seed=206)  # interleaved q/gate stride
    wh = rng_normal(hd, seed=207)
    xhb = ctx.buffer(rows_h * 2 * hd * 4 + 64, f32_bytes(xh))
    whb = ctx.buffer(hd * 4 + 64, f32_bytes(wh))
    yhs = ctx.buffer(rows_h * hd * 4 + 64)
    yhn = ctx.buffer(rows_h * hd * 4 + 64)
    p_hn = pack_u32s(rows_h, hd, 2 * hd, hd, eps_lo, eps_hi, 0, 0)
    g_hn = (math.ceil(rows_h / 4) * 128, 1, 1); th_hn = (128, 1, 1)
    t_hns = bench("headnorm_strict", "r4d_attn_rmsnorm_head_f32_exact",
                  [(xhb.handle, 0), (whb.handle, 0), (yhs.handle, 0)], p_hn, g_hn, th_hn, reps=args.reps)
    hsv = read_f32(yhs, rows_h * hd)
    t_hnn = bench("headnorm_native", "diag_attn_rmsnorm_head_f32_native",
                  [(xhb.handle, 0), (whb.handle, 0), (yhn.handle, 0)], p_hn, g_hn, th_hn, reps=args.reps)
    hnv = read_f32(yhn, rows_h * hd)
    out["experiments"]["attention_rmsnorm_head"] = {
        "contrast": "strict head RMSNorm certified cascade vs native f32 RMSNorm (strided Q layout)",
        "shape": {"rows": rows_h, "cols": hd, "x_stride": 2 * hd, "y_stride": hd},
        "domain": "normal finite F32 with realistic outliers; eps=f32(1e-6)",
        "timings": {"strict": t_hns, "native": t_hnn,
                    "strict_over_native_speedup": t_hns["gpu_ms_median"] / t_hnn["gpu_ms_median"]},
        "errors_native_vs_strict": metrics(hsv, hnv, "native_vs_strict"),
    }

    # ------------------------------------------------------------------
    # 8. Full-row RMSNorm strict vs native + exact-fallback forcing input
    # ------------------------------------------------------------------
    rms_rows = []
    for B in (1, 32):
        xr = rng_normal(B * 5120, seed=210 + B)
        wr = rng_normal(5120, seed=211)
        xrb = ctx.buffer(B * 5120 * 4 + 64, f32_bytes(xr))
        wrb = ctx.buffer(5120 * 4 + 64, f32_bytes(wr))
        yrs = ctx.buffer(B * 5120 * 4 + 64)
        yrn = ctx.buffer(B * 5120 * 4 + 64)
        p_rn = pack_u32s(B, 5120, eps_lo, eps_hi)
        g_rn = (B * 256, 1, 1); th_rn = (256, 1, 1)
        t_rs = bench("rms_strict", "rmsnorm_f32_exact",
                     [(xrb.handle, 0), (wrb.handle, 0), (yrs.handle, 0)], p_rn, g_rn, th_rn, reps=max(3, args.reps - 2))
        rsv = read_f32(yrs, B * 5120)
        t_rnat = bench("rms_native", "diag_rmsnorm_f32_native",
                       [(xrb.handle, 0), (wrb.handle, 0), (yrn.handle, 0)], p_rn, g_rn, th_rn, reps=args.reps)
        rnv = read_f32(yrn, B * 5120)
        # fallback-mix: insert zeros and tiny subnormals that force exact paths
        xfb = array.array("f", xr)
        for i in range(0, len(xfb), 101):
            xfb[i] = 0.0
        for i in range(3, len(xfb), 211):
            xfb[i] = 1e-42
        xfbb = ctx.buffer(B * 5120 * 4 + 64, xfb.tobytes())
        yfb = ctx.buffer(B * 5120 * 4 + 64)
        t_rfb = bench("rms_strict_fallback", "rmsnorm_f32_exact",
                      [(xfbb.handle, 0), (wrb.handle, 0), (yfb.handle, 0)], p_rn, g_rn, th_rn, reps=3)
        rms_rows.append({
            "B": B, "rows": B, "cols": 5120,
            "timings": {"strict": t_rs, "native": t_rnat, "strict_fallback_mix": t_rfb,
                        "strict_over_native_speedup": t_rs["gpu_ms_median"] / t_rnat["gpu_ms_median"],
                        "fallback_mix_over_normal": t_rfb["gpu_ms_median"] / t_rs["gpu_ms_median"]},
            "errors_native_vs_strict": metrics(rsv, rnv, "native_vs_strict"),
            "domain": "normal finite activations; fallback-mix injects exact zeros/subnormal values",
        })
    out["experiments"]["full_rmsnorm"] = {
        "contrast": "strict 3-stage certified RMSNorm vs conventional native f32 RMSNorm; fallback mix",
        "rows": rms_rows,
    }
    print("rmsnorm", [(r["B"], round(r["timings"]["strict"]["gpu_ms_median"], 4),
                       round(r["timings"]["native"]["gpu_ms_median"], 4),
                       round(r["timings"]["strict_fallback_mix"]["gpu_ms_median"], 4)) for r in rms_rows], flush=True)

    # ------------------------------------------------------------------
    # 9. DeltaNet strict vs native (normal and fallback-forcing)
    # ------------------------------------------------------------------
    n_v, n_k, s_k = 48, 16, 128
    v_stride = 10240
    v_col_off = 4096
    qk_stride = 2 * n_k * s_k
    key_dim = n_k * s_k
    value_dim = n_v * s_k
    dn_rows = []
    for B in (1, 4):
        rng = np.random.default_rng(300 + B)
        qk = rng.standard_normal(B * qk_stride).astype(np.float32)
        v = rng.standard_normal(B * v_stride).astype(np.float32)
        beta = rng.standard_normal(B * n_v).astype(np.float32)
        decay_g = -np.abs(rng.standard_normal(B * n_v)).astype(np.float64) * 0.5
        decay = np.exp(decay_g)
        state = (rng.standard_normal(n_v * s_k * s_k) * 0.02).astype(np.float32)
        qkb = ctx.buffer(B * qk_stride * 4 + 64, qk.tobytes())
        vb = ctx.buffer(B * v_stride * 4 + 64, v.tobytes())
        betab = ctx.buffer(B * n_v * 4 + 64, beta.tobytes())
        decb = ctx.buffer(B * n_v * 8 + 64, np.ascontiguousarray(decay, dtype="<f8").tobytes())
        states = ctx.buffer(state.nbytes + 64, state.tobytes())
        staten = ctx.buffer(state.nbytes + 64, state.tobytes())
        outs = ctx.buffer(B * value_dim * 4 + 64)
        outn = ctx.buffer(B * value_dim * 4 + 64)
        p_dn = pack_u32s(B, n_v, n_k, s_k, v_stride, v_col_off, qk_stride, 0)
        g_dn = (math.ceil(n_v * s_k / 4) * 128, 1, 1); th_dn = (128, 1, 1)
        def delta_bench(kernel_name, st_buf, out_buf, beta_buf, reps=3, warmup=1):
            bufs = [(st_buf.handle, 0), (qkb.handle, 0), (vb.handle, 0), (decb.handle, 0),
                    (beta_buf.handle, 0), (out_buf.handle, 0)]
            for _ in range(warmup):
                st_buf.write(state.tobytes(), 0)
                ctx.dispatch(pipe(kernel_name), bufs, p_dn, g_dn, th_dn)
            vals = []
            for _ in range(reps):
                st_buf.write(state.tobytes(), 0)
                vals.append(ctx.dispatch(pipe(kernel_name), bufs, p_dn, g_dn, th_dn)["gpu_ms"])
            vals_sorted = sorted(vals)
            return {"reps": reps, "gpu_ms_median": float(np.median(vals)),
                    "gpu_ms_min": vals_sorted[0], "gpu_ms_max": vals_sorted[-1],
                    "samples_gpu_ms": vals_sorted}
        t_ds = delta_bench("ssm_delta_f32_exact", states, outs, betab, reps=3)
        # state was mutated across warmup/reps of bench; reset identical state for
        # output comparison and subsequent native timing.
        states.write(state.tobytes(), 0)
        ctx.dispatch(pipe("ssm_delta_f32_exact"),
                     [(states.handle, 0), (qkb.handle, 0), (vb.handle, 0), (decb.handle, 0),
                      (betab.handle, 0), (outs.handle, 0)], p_dn, g_dn, th_dn)
        out_dn_s = read_f32(outs, B * value_dim)
        st_dn_s = read_f32(states, n_v * s_k * s_k)
        staten.write(state.tobytes(), 0)
        t_dn = delta_bench("diag_ssm_delta_f32_native", staten, outn, betab, reps=3)
        staten.write(state.tobytes(), 0)
        ctx.dispatch(pipe("diag_ssm_delta_f32_native"),
                     [(staten.handle, 0), (qkb.handle, 0), (vb.handle, 0), (decb.handle, 0),
                      (betab.handle, 0), (outn.handle, 0)], p_dn, g_dn, th_dn)
        out_dn_n = read_f32(outn, B * value_dim)
        st_dn_n = read_f32(staten, n_v * s_k * s_k)
        # fallback-forcing strict: beta=0 (exact zero excluded from fast domain)
        betafb = np.zeros_like(beta)
        betafbb = ctx.buffer(B * n_v * 4 + 64, betafb.tobytes())
        statefb = ctx.buffer(state.nbytes + 64, state.tobytes())
        outfb = ctx.buffer(B * value_dim * 4 + 64)
        t_dfb = delta_bench("ssm_delta_f32_exact", statefb, outfb, betafbb, reps=2, warmup=1)
        dn_rows.append({
            "B": B,
            "timings": {"strict": t_ds, "native": t_dn, "strict_fallback_beta_zero": t_dfb,
                        "strict_over_native_speedup": t_ds["gpu_ms_median"] / t_dn["gpu_ms_median"],
                        "fallback_over_normal": t_dfb["gpu_ms_median"] / t_ds["gpu_ms_median"]},
            "errors_output_native_vs_strict": metrics(out_dn_s, out_dn_n, "native_output"),
            "errors_state_native_vs_strict": metrics(st_dn_s, st_dn_n, "native_state"),
            "domain": "real 27B DeltaNet shape, normal realistic operands; fallback-forcing beta=0 excluded from fast domain",
        })
    out["experiments"]["deltanet"] = {
        "contrast": "strict guarded/fallback DeltaNet vs conventional native f32 recurrence",
        "shape": {"n_v": n_v, "n_k": n_k, "s_k": s_k, "v_stride": v_stride,
                  "v_col_offset": v_col_off, "qk_stride": qk_stride},
        "rows": dn_rows,
    }
    print("delta", [(r["B"], round(r["timings"]["strict"]["gpu_ms_median"], 4),
                     round(r["timings"]["native"]["gpu_ms_median"], 4),
                     round(r["timings"]["strict_fallback_beta_zero"]["gpu_ms_median"], 4)) for r in dn_rows], flush=True)

    out["all_ok"] = True
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
