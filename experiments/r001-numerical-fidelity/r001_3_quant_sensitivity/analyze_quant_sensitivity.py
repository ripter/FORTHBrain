#!/usr/bin/env python3
"""Milestone R001.3 — Quantization Sensitivity & Controlled Causal Substitutions.

Investigates how ULP-level floating-point perturbations propagate across Q8_0
activation quantization boundaries, normalization, nonlinearities, and layer
depth, using both actual captured 0.8B / 27B activations and controlled
synthetic blocks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests"))
from gguf_ref import parse_gguf_independent  # noqa: E402

MAIN_BUILD = Path("/Users/<user>/dev/FORTHBrain/build")
CAP27 = MAIN_BUILD / "009i2a/cap"
CAP08_19 = MAIN_BUILD / "scratch-009h/discrepancy/llama_cap19"
MODEL_27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
MODEL_08B = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")


def read_tensor(path: Path, info_by_name: Dict[str, Any], name: str, byte_offset: int = 0, nbytes: int | None = None) -> bytes:
    t = info_by_name[name]
    if nbytes is None:
        nbytes = t.nbytes - byte_offset
    with open(path, "rb") as f:
        f.seek(t.file_offset + byte_offset)
        return f.read(nbytes)


def quant_q8_0_standard(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact ARM64 GGML / FORTHBrain standard Q8_0 quantizer."""
    x32 = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x32), axis=1)
    d_f32 = (amax / np.float32(127.0)).astype(np.float32)
    id_f32 = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0)).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    qs = np.clip(np.rint(x32 * id_f32[:, None]), -127, 127).astype(np.int8)
    return d_f16, qs


def quant_q8_0_exact_scale(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Self-consistent Q8_0 quantizer: encodes qs using the stored fp16(d)."""
    x32 = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x32), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_st = d_f16.astype(np.float32)
    id_st = np.where(d_st != 0.0, np.float32(1.0) / d_st, np.float32(0.0)).astype(np.float32)
    qs = np.clip(np.rint(x32 * id_st[:, None]), -127, 127).astype(np.int8)
    return d_f16, qs


def quant_q8_0_mse_scale(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-block MSE-optimal scale Q8_0 quantizer over a bounded candidate grid
    around amax/127 (evaluating fp16 scales from 0.85x to 1.01x amax/127)."""
    x32 = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = x32.shape[0]
    d_out = np.zeros(nb, dtype=np.float16)
    qs_out = np.zeros((nb, 32), dtype=np.int8)
    grid = np.linspace(0.86, 1.005, 30, dtype=np.float32)
    for b in range(nb):
        row = x32[b]
        am = float(np.max(np.abs(row)))
        if am == 0.0:
            continue
        best_err = float("inf")
        best_dh = np.float16(am / 127.0)
        best_q = np.zeros(32, dtype=np.int8)
        seen = set()
        # Always include exact am/127 and its +-1 fp16 ULP neighbors
        base_u16 = int(np.float16(am / 127.0).view(np.uint16))
        cands_u16 = [base_u16, max(1, base_u16 - 1), min(0x7BFF, base_u16 + 1)]
        for g in grid:
            u = int(np.float16(am * g / 127.0).view(np.uint16))
            if 0 < u <= 0x7BFF:
                cands_u16.append(u)
        for u in cands_u16:
            if u in seen:
                continue
            seen.add(u)
            dh = np.uint16(u).view(np.float16)
            ds = float(dh)
            q = np.clip(np.rint(row / np.float32(ds)), -127, 127).astype(np.int8)
            diff = row.astype(np.float64) - (q.astype(np.float64) * ds)
            err = float(np.dot(diff, diff))
            if err < best_err:
                best_err = err
                best_dh = dh
                best_q = q
        d_out[b] = best_dh
        qs_out[b] = best_q
    return d_out, qs_out


def dequant_q8_0(d_f16: np.ndarray, qs: np.ndarray) -> np.ndarray:
    return (d_f16.astype(np.float64)[:, None] * qs.astype(np.float64)).reshape(-1)


def parse_q8_matrix(raw: bytes, M: int, K: int) -> Tuple[np.ndarray, np.ndarray]:
    nb = K // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(M, nb, 34)
    d = arr[:, :, :2].copy().view(np.float16).reshape(M, nb)
    q = arr[:, :, 2:].copy().view(np.int8)
    return d, q


def gemv_q8_exact_f64(Wd: np.ndarray, Wq: np.ndarray, xd: np.ndarray, xq: np.ndarray) -> np.ndarray:
    # Wq: [M, nb, 32], xq: [nb, 32]
    idot = np.einsum("mbj,bj->mb", Wq.astype(np.int32), xq.astype(np.int32), optimize=True)
    scales = Wd.astype(np.float64) * xd.astype(np.float64)[None, :]
    return np.sum(scales * idot.astype(np.float64), axis=1)


def gemv_dequant_f64(Wd: np.ndarray, Wq: np.ndarray, x_f32: np.ndarray) -> np.ndarray:
    W_f64 = (Wd.astype(np.float64)[:, :, None] * Wq.astype(np.float64)).reshape(Wd.shape[0], -1)
    return W_f64 @ x_f32.astype(np.float64)


def fp16_midpoint_distance(d_f32: np.ndarray) -> np.ndarray:
    """Normalized distance in [0, 0.5] of each positive d_f32 to the nearest binary16 midpoint.
    0.0 means d_f32 sits directly ON a binary16 rounding midpoint (maximum flip risk);
    0.5 means d_f32 equals an exact representable fp16 value (minimum flip risk).
    """
    d64 = d_f32.astype(np.float64)
    dh = d_f32.astype(np.float16)
    u = dh.view(np.uint16)
    res = np.full(len(d64), 0.5, dtype=np.float64)
    for i, val in enumerate(d64):
        if val <= 0.0:
            continue
        ui = int(u[i])
        v0 = float(np.uint16(ui).view(np.float16))
        if val >= v0:
            v_hi = float(np.uint16(min(0x7BFF, ui + 1)).view(np.float16))
            step = v_hi - v0
            mid = 0.5 * (v0 + v_hi)
            res[i] = abs(val - mid) / step if step > 0 else 0.5
        else:
            v_lo = float(np.uint16(max(0, ui - 1)).view(np.float16))
            step = v0 - v_lo
            mid = 0.5 * (v_lo + v0)
            res[i] = abs(val - mid) / step if step > 0 else 0.5
    return res


def lane_threshold_distance(x_f32: np.ndarray) -> np.ndarray:
    """Normalized distance in [0, 0.5] of x[j]/d_f32 to the nearest half-integer k+0.5."""
    x32 = x_f32.reshape(-1, 32)
    am = np.max(np.abs(x32), axis=1, keepdims=True)
    d = np.where(am > 0, am / np.float32(127.0), np.float32(1.0))
    scaled = np.abs(x32 / d).astype(np.float64)
    # Distance to nearest k + 0.5
    frac = scaled - np.floor(scaled)
    return np.abs(frac - 0.5).reshape(-1)


def main() -> None:
    out_path = Path(__file__).resolve().parent / "r001_3_results.json"
    gguf27 = parse_gguf_independent(MODEL_27B)
    by27 = {t.name: t for t in gguf27.tensors}
    gguf08 = parse_gguf_independent(MODEL_08B)
    by08 = {t.name: t for t in gguf08.tensors}

    results: Dict[str, Any] = {
        "experiment": "R001.3",
        "part1_scale_vs_lane_controlled_substitutions": {},
        "part2_threshold_proximity_and_flip_rates": {},
        "part3_normalization_and_nonlinearity_amplification": {},
        "part4_quantizer_alternatives_regime_a_and_stability": {},
        "part5_08b_token9_block21_reverification": {},
    }

    # =========================================================================
    # PART 1: Controlled Substitutions — Scale-only flip vs Lane-only flip
    # =========================================================================
    print("[1/5] Controlled scale-only vs lane-only substitutions on real 27B weights...")
    for label, w_name, act_path, M_sub, K, trig_blk in [
        ("27b_l30_t4_ssm_out_blk17", "blk.30.ssm_out.weight", CAP27 / "t4/final_output-30.bin", 512, 6144, 17),
        ("27b_l62_t7_ssm_out_blk81", "blk.62.ssm_out.weight", CAP27 / "t7/final_output-62.bin", 512, 6144, 81),
        ("27b_l30_t5_attn_qkv_blk94", "blk.30.attn_qkv.weight", CAP27 / "t5/attn_norm-30.bin", 512, 5120, 94),
    ]:
        row_bytes = (K // 32) * 34
        Wraw = read_tensor(MODEL_27B, by27, w_name, 0, M_sub * row_bytes)
        Wd, Wq = parse_q8_matrix(Wraw, M_sub, K)
        x = np.fromfile(act_path, dtype=np.float32)
        xd, xq = quant_q8_0_standard(x)
        y_base = gemv_q8_exact_f64(Wd, Wq, xd, xq)

        # (S) Scale-only flip by +1 fp16 ULP on trig_blk (0 lane changes!)
        xd_s = xd.copy()
        u_orig = int(xd[trig_blk].view(np.uint16))
        xd_s[trig_blk] = np.uint16(u_orig + 1).view(np.float16)
        y_scale_only = gemv_q8_exact_f64(Wd, Wq, xd_s, xq)
        diff_s = np.abs(y_scale_only - y_base)

        # (L) Single integer lane flip (+1) on the largest-magnitude non-amax lane of trig_blk (0 scale change!)
        xq_l = xq.copy()
        # Pick lane with |q| near 64 (typical non-amax lane, like l30_t5 blk 94 elem 13: 63->64)
        cand_lanes = np.argsort(np.abs(np.abs(xq[trig_blk].astype(int)) - 64))
        lane_idx = int(cand_lanes[0])
        xq_l[trig_blk, lane_idx] = np.int8(min(127, int(xq[trig_blk, lane_idx]) + 1))
        y_lane_only = gemv_q8_exact_f64(Wd, Wq, xd, xq_l)
        diff_l = np.abs(y_lane_only - y_base)

        # (L_all) Average over flipping each of the 32 lanes individually by +1
        lane_maxs = []
        lane_rmses = []
        for j in range(32):
            xqt = xq.copy()
            xqt[trig_blk, j] = np.int8(int(xq[trig_blk, j]) + (1 if xq[trig_blk, j] < 127 else -1))
            dt = np.abs(gemv_q8_exact_f64(Wd, Wq, xd, xqt) - y_base)
            lane_maxs.append(float(np.max(dt)))
            lane_rmses.append(float(np.sqrt(np.mean(dt * dt))))

        # Analytical ratio: |Δd/d| * ||q_blk||_2 vs 1 (single lane)
        dd_rel = abs(float(xd_s[trig_blk]) - float(xd[trig_blk])) / float(xd[trig_blk])
        q_l2 = float(np.linalg.norm(xq[trig_blk].astype(np.float64)))
        theoretical_ratio = dd_rel * q_l2  # ratio of RMS(scale flip) to RMS(single lane flip)

        results["part1_scale_vs_lane_controlled_substitutions"][label] = {
            "trigger_block": trig_blk,
            "d_orig_hex": f"0x{u_orig:04x}",
            "d_orig_val": float(xd[trig_blk]),
            "d_plus1_rel_jump": dd_rel,
            "block_q_l2_norm": q_l2,
            "theoretical_rms_ratio_scale_over_single_lane": theoretical_ratio,
            "scale_only_flip_gemv_diff": {
                "max_abs": float(np.max(diff_s)),
                "rmse": float(np.sqrt(np.mean(diff_s * diff_s))),
                "mean_abs": float(np.mean(diff_s)),
            },
            "single_lane_flip_gemv_diff": {
                "chosen_lane": lane_idx,
                "max_abs": float(np.max(diff_l)),
                "rmse": float(np.sqrt(np.mean(diff_l * diff_l))),
                "mean_over_32_lanes_max_abs": float(np.mean(lane_maxs)),
                "mean_over_32_lanes_rmse": float(np.mean(lane_rmses)),
            },
            "empirical_rms_ratio_scale_over_lane": float(np.sqrt(np.mean(diff_s * diff_s))) / float(np.mean(lane_rmses)),
        }

    # =========================================================================
    # PART 2: Threshold Proximity & Perturbation Flip-Rate Audit
    # =========================================================================
    print("[2/5] Auditing binary16 midpoint and half-integer threshold proximity...")
    act_samples = [
        ("27b_l30_t5_attn_norm", np.fromfile(CAP27 / "t5/attn_norm-30.bin", dtype=np.float32)),
        ("27b_l30_t4_gated", np.fromfile(CAP27 / "t4/final_output-30.bin", dtype=np.float32)),
        ("27b_l62_t7_gated", np.fromfile(CAP27 / "t7/final_output-62.bin", dtype=np.float32)),
        ("27b_l30_t4_ffn_swiglu", np.fromfile(CAP27 / "t4/ffn_swiglu-30.bin", dtype=np.float32)),
        ("08b_t9_l0_attn_norm", np.fromfile(CAP08_19 / "attn_norm-0.bin", dtype=np.float32).reshape(19, 1024)[9]),
    ]
    rng = np.random.default_rng(20261203)
    for name, x in act_samples:
        x32 = x.reshape(-1, 32)
        nb = x32.shape[0]
        d_f32 = (np.max(np.abs(x32), axis=1) / np.float32(127.0)).astype(np.float32)
        md = fp16_midpoint_distance(d_f32)
        ld = lane_threshold_distance(x)
        xd0, xq0 = quant_q8_0_standard(x)

        # Controlled relative Gaussian perturbation sweep: sigma in {1e-7, 1e-6, 1e-5, 1e-4}
        sweep = {}
        for sigma in [1e-7, 1e-6, 1e-5, 1e-4]:
            scale_flips = 0
            lane_flips_total = 0
            scale_only_blocks = 0
            lane_only_blocks = 0
            both_blocks = 0
            trials = 20
            for _ in range(trials):
                xp = (x * (1.0 + rng.normal(0.0, sigma, size=x.shape))).astype(np.float32)
                xdp, xqp = quant_q8_0_standard(xp)
                sf = (xdp.view(np.uint16) != xd0.view(np.uint16))
                lf_blk = np.any(xqp != xq0, axis=1)
                scale_flips += int(np.sum(sf))
                lane_flips_total += int(np.sum(xqp != xq0))
                scale_only_blocks += int(np.sum(sf & ~lf_blk))
                lane_only_blocks += int(np.sum(~sf & lf_blk))
                both_blocks += int(np.sum(sf & lf_blk))
            sweep[f"sigma_{sigma:.0e}"] = {
                "mean_scale_flips_per_vec": scale_flips / trials,
                "scale_flip_block_rate": scale_flips / (trials * nb),
                "mean_lane_flips_per_vec": lane_flips_total / trials,
                "lane_flip_elem_rate": lane_flips_total / (trials * x.size),
                "mean_scale_only_blocks": scale_only_blocks / trials,
                "mean_lane_only_blocks": lane_only_blocks / trials,
                "mean_both_blocks": both_blocks / trials,
            }

        results["part2_threshold_proximity_and_flip_rates"][name] = {
            "n_elems": int(x.size),
            "n_blocks": int(nb),
            "min_fp16_midpoint_dist": float(np.min(md)),
            "blocks_within_1e-3_of_fp16_mid": int(np.sum(md < 1e-3)),
            "blocks_within_1e-4_of_fp16_mid": int(np.sum(md < 1e-4)),
            "min_lane_half_int_dist": float(np.min(ld)),
            "elems_within_1e-4_of_half_int": int(np.sum(ld < 1e-4)),
            "perturbation_sweep": sweep,
        }

    # =========================================================================
    # PART 3: Normalization & Nonlinearity Amplification Audit
    # =========================================================================
    print("[3/5] Auditing RMSNorm small-norm amplification and SwiGLU gain...")
    norm_audit = {}
    for layer, tok in [(0, 4), (30, 4), (62, 7)]:
        # attn_norm input RMS
        prev = "model.input_embed" if layer == 0 else f"l_out-{layer-1}"
        x_in = np.fromfile(CAP27 / f"t{tok}/{prev}.bin", dtype=np.float32)
        rms_in = float(np.sqrt(np.mean(x_in.astype(np.float64) ** 2)))
        amp_in = 1.0 / math.sqrt(rms_in * rms_in + 1e-6)
        # ssm_norm input (48 heads of DeltaNet output)
        o_file = MAIN_BUILD / f"009i2a2/col_dump_ggml_norm_and_q8_l{layer}/attn-{tok}.bin"
        head_amps = []
        if o_file.exists():
            o = np.fromfile(o_file, dtype=np.float32).reshape(48, 128)
            for h in range(48):
                r = float(np.sqrt(np.mean(o[h].astype(np.float64) ** 2)))
                head_amps.append(1.0 / math.sqrt(r * r + 1e-6))
        norm_audit[f"l{layer}_t{tok}"] = {
            "attn_norm_input_rms": rms_in,
            "attn_norm_inv_rms_amp": amp_in,
            "ssm_norm_48heads_min_amp": min(head_amps) if head_amps else None,
            "ssm_norm_48heads_median_amp": float(np.median(head_amps)) if head_amps else None,
            "ssm_norm_48heads_max_amp": max(head_amps) if head_amps else None,
            "ssm_norm_heads_over_100x_amp": sum(1 for a in head_amps if a > 100.0),
        }

    # SwiGLU local derivative amplification on real 27B L30 t4 FFN
    g30 = np.fromfile(CAP27 / "t4/ffn_gate-30.bin", dtype=np.float32).astype(np.float64)
    u30 = np.fromfile(CAP27 / "t4/ffn_up-30.bin", dtype=np.float32).astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-g30))
    silu_prime = sig * (1.0 + g30 * (1.0 - sig))
    d_swiglu_d_gate = np.abs(u30 * silu_prime)
    d_swiglu_d_up = np.abs(g30 * sig)
    results["part3_normalization_and_nonlinearity_amplification"] = {
        "rmsnorm_amplification": norm_audit,
        "swiglu_local_gain_27b_l30_t4": {
            "n_elems": int(g30.size),
            "silu_prime_max": float(np.max(np.abs(silu_prime))),
            "d_swiglu_d_gate_median": float(np.median(d_swiglu_d_gate)),
            "d_swiglu_d_gate_p99": float(np.percentile(d_swiglu_d_gate, 99)),
            "d_swiglu_d_gate_max": float(np.max(d_swiglu_d_gate)),
            "d_swiglu_d_up_median": float(np.median(d_swiglu_d_up)),
            "d_swiglu_d_up_max": float(np.max(d_swiglu_d_up)),
        },
    }

    # =========================================================================
    # PART 4: Q8_0 Quantizer Alternatives (Standard vs Exact-Scale vs MSE-Scale)
    # =========================================================================
    print("[4/5] Evaluating Q8_0 quantizer alternatives on Regime A and perturbation stability...")
    quant_eval = {}
    for label, w_name, act_path, M_sub, K in [
        ("27b_l30_t4_ssm_out",   "blk.30.ssm_out.weight",   CAP27 / "t4/final_output-30.bin", 512, 6144),
        ("27b_l62_t7_ssm_out",   "blk.62.ssm_out.weight",   CAP27 / "t7/final_output-62.bin", 512, 6144),
        ("27b_l30_t5_attn_qkv",  "blk.30.attn_qkv.weight",  CAP27 / "t5/attn_norm-30.bin",    512, 5120),
        ("27b_l30_t4_ffn_down",  "blk.30.ffn_down.weight",  CAP27 / "t4/ffn_swiglu-30.bin",   256, 17408),
    ]:
        row_bytes = (K // 32) * 34
        Wraw = read_tensor(MODEL_27B, by27, w_name, 0, M_sub * row_bytes)
        Wd, Wq = parse_q8_matrix(Wraw, M_sub, K)
        x = np.fromfile(act_path, dtype=np.float32)
        y_A = gemv_dequant_f64(Wd, Wq, x)
        x64 = x.astype(np.float64)
        # Also prepare a 1e-6 perturbed version of x to measure stability
        xp = (x * (1.0 + rng.normal(0.0, 1e-6, size=x.shape))).astype(np.float32)

        q_out = {}
        for qname, qfn in [
            ("standard_ggml", quant_q8_0_standard),
            ("exact_stored_scale", quant_q8_0_exact_scale),
            ("mse_optimal_scale", quant_q8_0_mse_scale),
        ]:
            xd, xq = qfn(x)
            dq = dequant_q8_0(xd, xq)
            vec_err = dq - x64
            y_q = gemv_q8_exact_f64(Wd, Wq, xd, xq)
            gemv_err = y_q - y_A

            # Stability under 1e-6 input perturbation
            xdp, xqp = qfn(xp)
            y_qp = gemv_q8_exact_f64(Wd, Wq, xdp, xqp)
            stab_diff = np.abs(y_qp - y_q)

            q_out[qname] = {
                "vec_rmse": float(np.sqrt(np.mean(vec_err * vec_err))),
                "vec_norm_l2": float(np.linalg.norm(vec_err) / np.linalg.norm(x64)),
                "gemv_regime_a_max_abs": float(np.max(np.abs(gemv_err))),
                "gemv_regime_a_rmse": float(np.sqrt(np.mean(gemv_err * gemv_err))),
                "gemv_regime_a_norm_l2": float(np.linalg.norm(gemv_err) / np.linalg.norm(y_A)),
                "pert_1e6_scale_flips": int(np.sum(xdp.view(np.uint16) != xd.view(np.uint16))),
                "pert_1e6_lane_flips": int(np.sum(xqp != xq)),
                "pert_1e6_gemv_max_abs": float(np.max(stab_diff)),
                "pert_1e6_gemv_rmse": float(np.sqrt(np.mean(stab_diff * stab_diff))),
            }
        quant_eval[label] = q_out
    results["part4_quantizer_alternatives_regime_a_and_stability"] = quant_eval

    # =========================================================================
    # PART 5: Independent Re-Verification of 0.8B Token-9 Block-21 Scale Flip
    # =========================================================================
    print("[5/5] Independently quantifying 0.8B token-9 block-21 scale-only flip...")
    # Load captured llama_cap19 attn_norm-0 token 9 (1024 floats) and blk.0.attn_qkv.weight (0.8B)
    x08_ref = np.fromfile(CAP08_19 / "attn_norm-0.bin", dtype=np.float32).reshape(19, 1024)[9]
    xd08, xq08 = quant_q8_0_standard(x08_ref)
    blk21 = x08_ref[21 * 32:22 * 32]
    amax_local = int(np.argmax(np.abs(blk21)))
    u21 = int(xd08[21].view(np.uint16))
    # Flip ONLY block 21 scale by +1 fp16 ULP (0x25f4 -> 0x25f5, 0 lane changes!)
    xd08_flip = xd08.copy()
    xd08_flip[21] = np.uint16(u21 + 1).view(np.float16)
    # Measure exact impact on 0.8B blk.0.attn_qkv.weight (6144 x 1024 Q8_0)
    t_qkv08 = by08["blk.0.attn_qkv.weight"]
    W08_raw = read_tensor(MODEL_08B, by08, "blk.0.attn_qkv.weight")
    Wd08, Wq08 = parse_q8_matrix(W08_raw, t_qkv08.dims[1], t_qkv08.dims[0])
    y08_base = gemv_q8_exact_f64(Wd08, Wq08, xd08, xq08)
    y08_flip = gemv_q8_exact_f64(Wd08, Wq08, xd08_flip, xq08)
    d08 = np.abs(y08_flip - y08_base)
    results["part5_08b_token9_block21_reverification"] = {
        "amax_global_idx": 21 * 32 + amax_local,
        "amax_local_lane": amax_local,
        "d_orig_hex": f"0x{u21:04x}",
        "d_flipped_hex": f"0x{u21 + 1:04x}",
        "lane_changes": 0,
        "dequant_block21_max_abs_shift": float(np.max(np.abs(dequant_q8_0(xd08_flip[21:22], xq08[21:22]) - dequant_q8_0(xd08[21:22], xq08[21:22])))),
        "blk0_attn_qkv_gemv_max_abs_from_scale_only_flip": float(np.max(d08)),
        "blk0_attn_qkv_gemv_rmse_from_scale_only_flip": float(np.sqrt(np.mean(d08 * d08))),
        "blk0_attn_qkv_gemv_norm_l2_from_scale_only_flip": float(np.linalg.norm(d08) / np.linalg.norm(y08_base)),
    }

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
