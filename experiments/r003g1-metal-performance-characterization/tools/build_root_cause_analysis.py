#!/usr/bin/env python3
"""R003.G.1 — Assemble Milestone 4 graph=4 decode degradation evidence.

Reads the fresh controlled baseline summary, isolated kernel timings, fidelity
cost contrasts and whole-engine profile; dequantifies sequence scaling, stage
costs, memory/layout sensitivity and arithmetic-emulation contributions.
Does not invent hardware counters; unresolved scheduling/inter-dispatch costs
are reported from measured residual.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def load(name):
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(a, b):
    return 100.0 * a / b if b else None


def main() -> int:
    perf = load("performance-summary.json")
    iso = load("isolated-kernels.json")
    fid = load("fidelity-cost.json")
    whole = load("whole-engine-profile.json")
    out = {"sections": {}}
    # 1. Fresh g4 vs g3 decode degradation reproduction
    if perf:
        repro = {}
        for tag in ("27b", "08b"):
            m = perf["models"][tag]
            for wl, blk in m["workloads"].items():
                g3 = blk["engines"].get("metal_g3")
                g4 = blk["engines"].get("metal_g4")
                if not g3 or not g4:
                    continue
                prompt_n = blk["prompt_n"]
                dec_steps = g3["decode_steps"]
                def decode_ms_per_step(med_tps):
                    return (dec_steps / med_tps) / dec_steps * 1000.0 if med_tps else None
                # decode step ms = 1000 / tok/s (tokens=steps)
                g3_ms_step = 1000.0 / g3["decode_tps"]["median"]
                g4_ms_step = 1000.0 / g4["decode_tps"]["median"]
                row = {
                    "prompt_n": prompt_n, "decode_steps": dec_steps,
                    "g3_decode_tps_median": g3["decode_tps"]["median"],
                    "g4_decode_tps_median": g4["decode_tps"]["median"],
                    "g3_decode_tps_range": [g3["decode_tps"]["min"], g3["decode_tps"]["max"]],
                    "g4_decode_tps_range": [g4["decode_tps"]["min"], g4["decode_tps"]["max"]],
                    "g4_ms_per_step": round(g4_ms_step, 3),
                    "g3_ms_per_step": round(g3_ms_step, 3),
                    "g4_extra_ms_per_step": round(g4_ms_step - g3_ms_step, 3),
                    "g4_slower_than_g3": g4["decode_tps"]["median"] < g3["decode_tps"]["median"],
                    "g4_decode_penalty_pct": round(100.0 * (g4_ms_step / g3_ms_step - 1.0), 2),
                }
                repro[f"{tag}_{wl}"] = row
        out["sections"]["fresh_g4_vs_g3_decode_reproduction"] = repro

    # 2. Attention stage scaling from isolated timings
    if iso:
        rows = {(r["category"], r["name"]): r for r in iso["rows"]}
        scaling = {}
        for L in (55, 166, 547, 1352):
            def g(cat, name):
                return rows[(cat, name)]["gpu_ms_median"]
            stages = {
                "scores": g("attention_scores", f"scores_L{L}_B1"),
                "softmax_max": g("attention_softmax", f"smax_L{L}_B1"),
                "softmax_exp": g("attention_softmax", f"sexp_L{L}_B1"),
                "softmax_norm": g("attention_softmax", f"snorm_L{L}_B1"),
                "vsum": g("attention_vsum", f"vsum_L{L}_B1"),
                "qk_norm": g("attention_qk_norm", f"attn_qnorm_B1") + g("attention_qk_norm", f"attn_knorm_B1"),
                "rope": g("attention_rope", "attn_rope_q_B1") + g("attention_rope", "attn_rope_k_B1"),
                "kv_write": g("attention_kv_write", "attn_kvwrite_B1"),
                "gate": g("attention_gate", "attn_gate_B1"),
            }
            per_layer_ms = sum(stages.values())
            context_stages = stages["scores"] + stages["softmax_max"] + stages["softmax_exp"] + stages["softmax_norm"] + stages["vsum"]
            scaling[str(L)] = {
                "stage_ms_per_layer": stages,
                "per_layer_total_ms": per_layer_ms,
                "per_token_16_layers_total_ms": per_layer_ms * 16,
                "context_scaling_stages_ms_per_layer": context_stages,
                "context_scaling_ms_per_token_16_layers": context_stages * 16,
                "context_stages_share_of_attention_pct": pct(context_stages, per_layer_ms),
            }
        out["sections"]["attention_stage_scaling_isolated_B1"] = scaling
        mem = {}
        for L in (55, 166, 547, 1352):
            nh, nkv, hd = 24, 4, 256
            qdim, kvdim = nh * hd, nkv * hd
            layers = 16
            logical_scores = layers * L * nh * hd * 4
            logical_vsum = layers * L * nh * hd * 4
            unique_kv = layers * L * kvdim * 4 * 2
            ts = scaling[str(L)]
            time_scores = ts["stage_ms_per_layer"]["scores"] * layers / 1000.0
            time_vsum = ts["stage_ms_per_layer"]["vsum"] * layers / 1000.0
            mem[str(L)] = {
                "logical_scores_k_bytes": logical_scores,
                "logical_vsum_v_bytes": logical_vsum,
                "unique_kv_bytes": unique_kv,
                "gqa_logical_read_amplification_each": (logical_scores / (layers * L * kvdim * 4)),
                "scores_effective_logical_gb_s": (logical_scores / 1e9) / time_scores if time_scores else None,
                "vsum_effective_logical_gb_s": (logical_vsum / 1e9) / time_vsum if time_vsum else None,
                "scores_target_capacity_4096_note": "production KV capacity 4096; populated L positions; logical bytes include repeated GQA head reads",
            }
        out["sections"]["attention_memory_traffic_and_effective_bandwidth"] = mem
        # capacity / layer offset sensitivity
        cap_test = {}
        for cat, base in (("attention_scores", "scores"), ("attention_vsum", "vsum")):
            for tag in ("layer0", "layer15"):
                r = rows.get((cat, f"{base}_L547_{tag}_cap4096"))
                if r:
                    cap_test[f"{base}_{tag}"] = {"gpu_ms_median": r["gpu_ms_median"],
                                                 "gpu_ms_min": r["gpu_ms_min"],
                                                 "gpu_ms_max": r["gpu_ms_max"]}
        out["sections"]["capacity_and_layer_offset_sensitivity_L547"] = cap_test

    # 3. Fidelity contrast summary (arithmetic emulation cost)
    if fid:
        contrasts = {}
        for name, exp in fid.get("experiments", {}).items():
            if name.startswith("attention") or name in ("deltanet", "full_rmsnorm"):
                contrasts[name] = exp
        out["sections"]["fidelity_contrasts"] = contrasts

    # 4. GPU accounting / scheduling residual from whole-engine profile
    if whole:
        ga = {}
        for tag, b in whole.get("workload_breakdowns", {}).items():
            def phase(p):
                rows_sorted = sorted(p["rows"], key=lambda r: -r["gpu_ms_estimate"])
                return {
                    "measured_gpu_ms": p["measured_gpu_active_ms"],
                    "modeled_sum_ms": p["modeled_gpu_ms_sum"],
                    "unaccounted_ms": p["unaccounted_ms"],
                    "unaccounted_pct_of_measured_gpu": pct(p["unaccounted_ms"], p["measured_gpu_active_ms"]),
                    "top_categories": [(r["key"], r["gpu_ms_estimate"], r["pct_of_measured_gpu"]) for r in rows_sorted[:8]],
                }
            ga[tag] = {"prefill": phase(b["prefill"]), "decode": phase(b["decode"])}
        out["sections"]["whole_engine_gpu_accounting"] = ga
        out["sections"]["graph3_vs_graph4_profile"] = whole.get("graph3_vs_graph4_card185")

    # 5. Deterministic cause summary placeholders filled from measured numbers
    summary = {}
    if tid := out["sections"].get("fidelity_contrasts", {}):
        def speed(name, path):
            try:
                d = tid[name]
                if path in d:
                    return d[path]
                if "timings" in d:
                    return d["timings"].get(path)
            except Exception:
                return None
        summary = {
            "scores_strict_over_native_speedup": speed("attention_scores_L547", "timings") and tid["attention_scores_L547"]["timings"]["strict_over_native_speedup"],
            "scores_fallback_mix_cost_ratio": tid["attention_scores_L547"]["timings"].get("fallback_mix_over_normal"),
            "vsum_strict_over_native_same_speedup": tid["attention_vsum_L547"]["timings"]["strict_over_native_same_speedup"],
            "vsum_strict_over_native_perdim_speedup": tid["attention_vsum_L547"]["timings"]["strict_over_native_perdim_speedup"],
            "vsum_fallback_mix_cost_ratio": tid["attention_vsum_L547"]["timings"].get("fallback_mix_over_normal"),
            "softmax_strict_over_native_fused_speedup": tid["attention_softmax_L547"]["timings"]["strict_total_over_native_fused_speedup"],
            "exp_strict_over_native_speedup": tid["attention_softmax_L547"]["timings"]["strict_exp_over_native_exp_speedup"],
            "gate_strict_over_native_speedup": tid["attention_gate_qdim6144"]["timings"]["strict_over_native_speedup"],
            "rope_strict_over_native_speedup": tid["attention_rope"]["timings"]["strict_over_native_speedup"],
            "headnorm_strict_over_native_speedup": tid["attention_rmsnorm_head"]["timings"]["strict_over_native_speedup"],
        }
    out["sections"]["cause_quantities"] = summary
    out["note"] = ("This file is structured supporting evidence; interpretation and cause ranking are in GRAPH4-DECODE-ROOT-CAUSE.md. "
                   "No hardware clock/power counters were available; causal attribution uses paired isolated contrasts and measured whole-request accounting.")
    (EV / "graph4-root-cause.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote graph4-root-cause.json")
    print("repro:", {k: (v["g4_slower_than_g3"], v["g4_decode_penalty_pct"]) for k, v in
                     out["sections"].get("fresh_g4_vs_g3_decode_reproduction", {}).items()})
    if scaling:
        print("scaling per token ms 16 layers:", {k: round(v["context_scaling_ms_per_token_16_layers"], 2)
                                                  for k, v in out["sections"]["attention_stage_scaling_isolated_B1"].items()})
    print("cause_quantities:", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
