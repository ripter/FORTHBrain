#!/usr/bin/env python3
"""R003.G.1 — Estimate percentage of execution attributable to strict arithmetic.

Uses measured isolated strict-vs-native/research contrasts combined with the
whole-engine category breakdown. This is an attribution estimate, not a direct
instrumented counter; assumptions and scopes are recorded per component.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def load(name):
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    whole = load("whole-engine-profile.json")
    fid = load("fidelity-cost.json")
    iso = load("isolated-kernels.json")
    if not (whole and fid and iso):
        print("missing evidence")
        return 1
    ex = fid["experiments"]
    irows = {(r["category"], r["name"]): r for r in iso["rows"]}
    # contrast fractional tax (1 - 1/speedup) for categories
    def frac(speedup):
        return max(0.0, 1.0 - 1.0 / speedup) if speedup > 0 else 0.0
    tax_frac = {}
    basis = {}
    # attention scores
    s_sp = ex["attention_scores_L547"]["timings"]["strict_over_native_speedup"]
    tax_frac["attention_scores"] = frac(s_sp); basis["attention_scores"] = "strict vs native FP32 same algorithm"
    # attention softmax: exp stage arithmetic contrast + fused total (upper includes algorithm)
    exp_sp = ex["attention_softmax_L547"]["timings"]["strict_exp_over_native_exp_speedup"]
    sm_sp = ex["attention_softmax_L547"]["timings"]["strict_total_over_native_fused_speedup"]
    tax_frac["attention_softmax"] = frac(sm_sp); basis["attention_softmax"] = "strict max+exp+norm vs native fused softmax (includes arithmetic + fusion/algorithm; exp-only strict/native speedup recorded separately)"
    # vsum arithmetic (same mapping) and fast per-dim (algorithm+arithmetic)
    v_sp = ex["attention_vsum_L547"]["timings"]["strict_over_native_same_speedup"]
    v_pd = ex["attention_vsum_L547"]["timings"]["strict_over_native_perdim_speedup"]
    tax_frac["attention_value_accum"] = frac(v_sp); basis["attention_value_accum"] = "strict exact FMA vs native f32 same mapping"
    # gate
    g_sp = ex["attention_gate_qdim6144"]["timings"]["strict_over_native_speedup"]
    tax_frac["attention_gate"] = frac(g_sp); basis["attention_gate"] = "strict vs native f32 sigmoid*gate"
    # rope
    r_sp = ex["attention_rope"]["timings"]["strict_over_native_speedup"]
    tax_frac["attention_rope"] = frac(r_sp); basis["attention_rope"] = "strict binary64 RoPE vs native f32"
    # head norm
    h_sp = ex["attention_rmsnorm_head"]["timings"]["strict_over_native_speedup"]
    tax_frac["attention_qk_norm"] = frac(h_sp); basis["attention_qk_norm"] = "strict head RMSNorm cascade vs native f32"
    # full rmsnorm B1/B32
    rm = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["full_rmsnorm"]["rows"]}
    tax_frac["shared_rmsnorm_b1"] = frac(rm.get(1, 1.0)); tax_frac["shared_rmsnorm_b32"] = frac(rm.get(32, 1.0))
    basis["shared_rmsnorm"] = "strict 3-stage certified RMSNorm vs native f32 (B-specific)"
    # delta B1/B4
    dn = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["deltanet"]["rows"]}
    tax_frac["recurrent_delta_b1"] = frac(dn.get(1, 1.0)); tax_frac["recurrent_delta_b4"] = frac(dn.get(4, 1.0))
    basis["recurrent_delta"] = "strict guarded/fallback DeltaNet vs native f32 (B-specific; includes guards/fallback and algorithm differences)"
    # BF16 strict vs research b1 (closest fast candidate; unqualified)
    bf1 = ex.get("bf16_output_weight_B1", {})
    bfq = ex.get("bf16_blk_3_attn_q_weight_B1", {})
    bfq32 = ex.get("bf16_blk_3_attn_q_weight_B32", {})
    def bf_speed(rec, key):
        try:
            return rec["timings"][key]["strict_over_alt_speedup"]
        except Exception:
            return 1.0
    bf_out_sp = bf_speed(bf1, "bf16_b1_dd_tree_s8")
    bf_q_sp = bf_speed(bfq, "bf16_b1_dd_tree_s8")
    bf_q32_sp = bf_speed(bfq32, "bf16_b1_dd_tree_s8")
    tax_frac["projection_bf16_output"] = frac(bf_out_sp)
    tax_frac["projection_bf16_qkv_b1"] = frac(bf_q_sp)
    tax_frac["projection_bf16_qkv_b32"] = frac(bf_q32_sp)
    basis["projection_bf16"] = "strict certified a6 vs unqualified double-single research b1_dd_tree (not a production alternative)"
    # Build per-workload/phase estimates
    results = {}
    for tag in ("card185", "long512"):
        if tag not in whole["workload_breakdowns"]:
            continue
        b = whole["workload_breakdowns"][tag]
        for phase in ("prefill", "decode"):
            p = b[phase]
            rows = {r["key"]: r["gpu_ms_estimate"] for r in p["rows"]}
            comps = {}
            def add(cat, key, frac_val, note):
                t = rows.get(cat, 0.0)
                tax = t * frac_val
                comps[key] = {"category": cat, "category_gpu_ms": t,
                              "fraction_tax": frac_val, "strict_tax_ms": tax,
                              "note": note}
                return tax
            add("attention_scores", "scores", tax_frac["attention_scores"], basis["attention_scores"])
            add("attention_softmax", "softmax_full_conventional", tax_frac["attention_softmax"], basis["attention_softmax"])
            add("attention_value_accum", "vsum_arithmetic", tax_frac["attention_value_accum"], basis["attention_value_accum"])
            add("attention_gate", "gate", tax_frac["attention_gate"], basis["attention_gate"])
            add("attention_rope", "rope", tax_frac["attention_rope"], basis["attention_rope"])
            add("attention_qk_norm", "qk_norm", tax_frac["attention_qk_norm"], basis["attention_qk_norm"])
            rmk = "shared_rmsnorm_b1" if phase == "decode" else "shared_rmsnorm_b32"
            add("shared_rmsnorm", "rmsnorm", tax_frac[rmk], basis["shared_rmsnorm"])
            dnk = "recurrent_delta_b1" if phase == "decode" else "recurrent_delta_b4"
            add("recurrent_delta", "delta", tax_frac[dnk], basis["recurrent_delta"])
            bfk = "projection_bf16_qkv_b1" if phase == "decode" else "projection_bf16_qkv_b32"
            add("projection_bf16_qkv", "bf16_qkv", tax_frac[bfk], basis["projection_bf16"])
            add("projection_bf16_output", "bf16_output", tax_frac["projection_bf16_output"], basis["projection_bf16"])
            total_tax = sum(v["strict_tax_ms"] for v in comps.values())
            meas_gpu = p["measured_gpu_active_ms"]
            wall = p["measured_wall_engine_ms"]
            # strict-compatible exact vsum per-dim algorithm gain (not contract relaxation)
            vsum_exact_sp = ex["attention_vsum_L547"]["timings"].get("strict_over_strict_exact_perdim_speedup", 1.0)
            results[f"{tag}_{phase}"] = {
                "measured_gpu_active_ms": meas_gpu,
                "measured_wall_engine_ms": wall,
                "components": comps,
                "strict_tax_gpu_ms_estimate": total_tax,
                "strict_tax_pct_of_measured_gpu_active": 100.0 * total_tax / meas_gpu if meas_gpu else None,
                "strict_tax_pct_of_wall_engine": 100.0 * total_tax / wall if wall else None,
                "strict_compatible_exact_vsum_speedup": vsum_exact_sp,
                "strict_compatible_exact_vsum_tax_recoverable_ms": rows.get("attention_value_accum", 0.0) * (1.0 - 1.0 / vsum_exact_sp) if vsum_exact_sp > 0 else 0.0,
                "note": "Strict tax relative to measured native/research alternatives; not all alternatives preserve contract; includes overlap/fusion effects in softmax contrast.",
            }
    doc = {
        "description": "Strict numerical-arithmetic cost attribution estimate from isolated contrasts x whole-engine category times",
        "contrast_tax_fractions": tax_frac,
        "contrast_basis": basis,
        "diagnostic_speedups": {
            "scores_native": s_sp, "softmax_native_fused": sm_sp, "exp_native": exp_sp,
            "vsum_native_same": v_sp, "vsum_native_perdim": v_pd,
            "gate_native": g_sp, "rope_native": r_sp, "headnorm_native": h_sp,
            "rmsnorm_B1": rm.get(1), "rmsnorm_B32": rm.get(32),
            "delta_B1": dn.get(1), "delta_B4": dn.get(4),
            "bf16_output_b1": bf_out_sp, "bf16_attn_q_b1": bf_q_sp, "bf16_attn_q_b32": bf_q32_sp,
        },
        "workloads": results,
    }
    (EV / "fidelity-tax-share.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("wrote fidelity-tax-share.json")
    for k, v in results.items():
        print(k, "gpu%", round(v["strict_tax_pct_of_measured_gpu_active"] or 0, 1),
              "wall%", round(v["strict_tax_pct_of_wall_engine"] or 0, 1),
              "exact-vsum-recoverable-ms", round(v["strict_compatible_exact_vsum_tax_recoverable_ms"], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
