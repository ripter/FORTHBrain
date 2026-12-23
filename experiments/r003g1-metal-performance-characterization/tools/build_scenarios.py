#!/usr/bin/env python3
"""R003.G.1 — Conditional whole-engine scenarios (strict roadmap and fast contract).

Combines measured category shares with measured/projected per-category speedups.
Avoids multiplying independent optimization factors: time reductions are
computed on category time shares, then summed. Clearly labelled projections.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def load(n):
    p = EV / n
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    whole = load("whole-engine-profile.json")
    perf = load("performance-summary.json")
    fid = load("fidelity-cost.json")
    ex = fid["experiments"]
    def rows(tag, phase):
        p = whole["workload_breakdowns"][tag][phase]
        return p, {r["key"]: r["gpu_ms_estimate"] for r in p["rows"]}
    # speedups
    vsum_exact = ex["attention_vsum_L547"]["timings"]["strict_over_strict_exact_perdim_speedup"]
    vsum_native_perdim = ex["attention_vsum_L547"]["timings"]["strict_over_native_perdim_speedup"]
    scores_native = ex["attention_scores_L547"]["timings"]["strict_over_native_speedup"]
    sm_native = ex["attention_softmax_L547"]["timings"]["strict_total_over_native_fused_speedup"]
    gate_native = ex["attention_gate_qdim6144"]["timings"]["strict_over_native_speedup"]
    rope_native = ex["attention_rope"]["timings"]["strict_over_native_speedup"]
    hnorm_native = ex["attention_rmsnorm_head"]["timings"]["strict_over_native_speedup"]
    rms_b1 = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["full_rmsnorm"]["rows"]}.get(1, 1.0)
    rms_b32 = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["full_rmsnorm"]["rows"]}.get(32, 1.0)
    dn_b1 = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["deltanet"]["rows"]}.get(1, 1.0)
    dn_b4 = {r["B"]: r["timings"]["strict_over_native_speedup"] for r in ex["deltanet"]["rows"]}.get(4, 1.0)
    def bf(expkey, kernel):
        try:
            return ex[expkey]["timings"][kernel]["strict_over_alt_speedup"]
        except Exception:
            return 1.0
    bf_out_b1 = bf("bf16_output_weight_B1", "bf16_b1_dd_tree_s8")
    bf_q_b1 = bf("bf16_blk_3_attn_q_weight_B1", "bf16_b1_dd_tree_s8")
    bf_q_b32 = bf("bf16_blk_3_attn_q_weight_B32", "bf16_b1_dd_tree_s8_b4") if False else bf("bf16_blk_3_attn_q_weight_B32", "bf16_b1_dd_tree_s8")

    def apply_scenario(tag, phase, changes):
        """changes: list of (category_key_or_list, speedup, label)."""
        p, rows_d = rows(tag, phase)
        savings = 0.0
        detail = []
        for keys, sp, label in changes:
            if isinstance(keys, str):
                keys = [keys]
            for k in keys:
                t = rows_d.get(k, 0.0)
                if t > 0 and sp > 1:
                    sv = t * (1.0 - 1.0 / sp)
                    savings += sv
                    detail.append({"category": k, "original_ms": t, "speedup": sp,
                                   "saved_ms": sv, "label": label})
        meas = p["measured_gpu_active_ms"]
        wall = p["measured_wall_engine_ms"]
        new_gpu = max(0.0, meas - savings)
        gpu_gain_pct = 100.0 * savings / meas if meas else 0.0
        # assume wall scales by same absolute GPU-time saving (graph4 wall is GPU-dominated)
        new_wall = max(0.0, wall - savings)
        wall_gain_pct = 100.0 * savings / wall if wall else 0.0
        return {
            "measured_gpu_active_ms": meas, "measured_wall_engine_ms": wall,
            "savings_ms": savings, "projected_gpu_active_ms": new_gpu,
            "projected_gpu_gain_pct": gpu_gain_pct, "projected_wall_gain_pct": wall_gain_pct,
            "projected_speedup_on_wall": (wall / new_wall) if new_wall > 0 else None,
            "detail": detail,
        }

    strict_changes_dec = [
        ("attention_value_accum", vsum_exact, "strict exact output-parallel vsum (measured bit-exact isolated speedup)"),
        ("attention_scores", 1.25, "strict score optimization projection"),
        ("attention_softmax", 1.25, "strict softmax/exp optimization projection"),
        (["projection_q8", "recurrent_output_projection"], 1.15, "strict Q8 decode projection projection"),
        (["projection_bf16_qkv", "projection_bf16_output"], 1.15, "strict BF16 projection projection"),
        ("recurrent_delta", 1.15, "strict DeltaNet optimization projection"),
        ("shared_rmsnorm", 1.15, "strict RMSNorm fallback optimization projection"),
    ]
    strict_changes_pre = [
        (["projection_q8", "recurrent_output_projection"], 1.25, "strict tiled Q8 GEMM projection"),
        (["projection_bf16_qkv", "projection_bf16_output"], 1.15, "strict BF16 projection projection"),
        ("attention_scores", 1.25, "strict score optimization projection"),
        ("attention_softmax", 1.25, "strict softmax/exp optimization projection"),
        ("attention_value_accum", vsum_exact, "strict exact output-parallel vsum (measured bit-exact isolated speedup)"),
        ("recurrent_delta", 1.15, "strict DeltaNet optimization projection"),
        ("shared_rmsnorm", 1.15, "strict RMSNorm fallback optimization projection"),
    ]
    fast_changes_dec = [
        ("attention_scores", scores_native, "native FP32 scores (unqualified research diagnostic)"),
        ("attention_softmax", sm_native, "native fused softmax (unqualified diagnostic)"),
        ("attention_value_accum", vsum_native_perdim, "native output-parallel vsum (unqualified diagnostic)"),
        ("attention_gate", gate_native, "native gate"),
        ("attention_rope", rope_native, "native RoPE"),
        ("attention_qk_norm", hnorm_native, "native head RMSNorm"),
        ("shared_rmsnorm", rms_b1, "native RMSNorm"),
        ("recurrent_delta", dn_b1, "native DeltaNet"),
        ("projection_bf16_qkv", bf_q_b1, "unqualified double-single research b1"),
        ("projection_bf16_output", bf_out_b1, "unqualified double-single research b1"),
    ]
    fast_changes_pre = [
        ("attention_scores", scores_native, "native FP32 scores"),
        ("attention_softmax", sm_native, "native fused softmax"),
        ("attention_value_accum", vsum_native_perdim, "native output-parallel vsum"),
        ("attention_gate", gate_native, "native gate"),
        ("attention_rope", rope_native, "native RoPE"),
        ("attention_qk_norm", hnorm_native, "native head RMSNorm"),
        ("shared_rmsnorm", rms_b32, "native RMSNorm B32"),
        ("recurrent_delta", dn_b4, "native DeltaNet B32"),
        ("projection_bf16_qkv", bf_q_b32, "unqualified double-single research b1 B32"),
        ("projection_bf16_output", bf_out_b1, "unqualified double-single research b1"),
    ]
    out = {"description": "Conditional scenarios; sums category time savings without multiplying factors; projections, not measured end-to-end",
           "scenarios": {}}
    for tag in ("card185", "long512"):
        out["scenarios"][f"{tag}_decode_strict_roadmap"] = apply_scenario(tag, "decode", strict_changes_dec)
        out["scenarios"][f"{tag}_decode_fast_contract_diagnostic"] = apply_scenario(tag, "decode", fast_changes_dec)
        out["scenarios"][f"{tag}_prefill_strict_roadmap"] = apply_scenario(tag, "prefill", strict_changes_pre)
        out["scenarios"][f"{tag}_prefill_fast_contract_diagnostic"] = apply_scenario(tag, "prefill", fast_changes_pre)
    # conditional throughput targets using measured baseline medians
    targets = {}
    if perf:
        for tag, wl, eng in (("27b", "card185", "metal_g4"), ("27b", "long512", "metal_g4")):
            e = perf["models"]["27b"]["workloads"][wl]["engines"][eng]
            for phase, sc_key in (("decode", f"{wl}_decode_strict_roadmap"), ("prefill", f"{wl}_prefill_strict_roadmap")):
                if sc_key not in out["scenarios"]:
                    continue
                sc = out["scenarios"][sc_key]
                base = e[f"{phase}_tps"]["median"]
                # scale throughput by GPU time gain; GPU time reduction fraction
                new_tps = base / (1.0 - sc["projected_gpu_gain_pct"] / 100.0) if sc["projected_gpu_gain_pct"] < 100 else None
                targets[f"{wl}_{phase}_strict_projected_tps"] = {
                    "actual_median_tps": base, "projected_tps": new_tps,
                    "projected_gain_pct": sc["projected_gpu_gain_pct"],
                }
            for phase, sc_key in (("decode", f"{wl}_decode_fast_contract_diagnostic"), ("prefill", f"{wl}_prefill_fast_contract_diagnostic")):
                if sc_key not in out["scenarios"]:
                    continue
                sc = out["scenarios"][sc_key]
                base = e[f"{phase}_tps"]["median"]
                new_tps = base / (1.0 - sc["projected_gpu_gain_pct"] / 100.0) if sc["projected_gpu_gain_pct"] < 100 else None
                targets[f"{wl}_{phase}_fast_projected_tps"] = {
                    "actual_median_tps": base, "projected_tps": new_tps,
                    "projected_gain_pct": sc["projected_gpu_gain_pct"],
                }
    out["conditional_targets"] = targets
    (EV / "conditional-scenarios.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote conditional-scenarios.json")
    for k, v in out["scenarios"].items():
        print(k, "gpu_gain%", round(v["projected_gpu_gain_pct"], 1), "wall_gain%", round(v["projected_wall_gain_pct"], 1))
    print("targets", {k: round(v["projected_tps"], 2) if v["projected_tps"] else None for k, v in targets.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
