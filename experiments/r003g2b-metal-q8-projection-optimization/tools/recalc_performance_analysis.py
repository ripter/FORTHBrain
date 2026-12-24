#!/usr/bin/env python3
"""R003.G.2B — Recalculate whole-engine before/after tables, Amdahl projections,
and remaining-bottleneck shares from raw evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
ARCH_G2A = ROOT / "experiments/r003g2a-metal-parallel-vsum"


def get_med(bench, model, wl, engine, field):
    blk = bench.get("summary", {}).get(f"{model}/{wl}/{engine}", {})
    f = blk.get(field)
    if not f:
        return None
    return f["median"]


def pct(new, old):
    if old in (None, 0) or new is None:
        return None
    return round((new / old - 1.0) * 100.0, 2)


def main() -> int:
    bench = json.loads((EV / "whole-engine-bench.json").read_text())
    fin = json.loads((EV / "final-isolated-bench.json").read_text())
    cat = json.loads((EV / "profile-categories.json").read_text())
    old_cat = json.loads((ARCH_G2A / "evidence/profile-categories.json").read_text())
    wls = [("w3_short", 55), ("card185", 166), ("long512", 547), ("long1200", 1352)]
    # Engine-pair tables for 27B
    rows = {}
    for tag, model in (("27b", "27b"), ("08b", "08b")):
        model_keys = [k for k in bench.get("summary", {}) if k.startswith(f"{model}/")]
        if not model_keys:
            continue
        for wl, prompt_n in wls:
            if not any(k.startswith(f"{model}/{wl}/") for k in model_keys):
                continue
            pair = {}
            for pair_name, inc_e, opt_e in (("g2", "metal_g2_inc", "metal_g2_q8opt"),
                                             ("g4", "metal_g4_inc", "metal_g4_q8opt")):
                rec = {}
                for field in ("prefill_tps", "decode_tps", "ttft_ms", "e2e_ms",
                              "gpu_exec_ms", "sync_waits"):
                    iv = get_med(bench, model, wl, inc_e, field)
                    ov = get_med(bench, model, wl, opt_e, field)
                    rec[field] = {"incumbent": iv, "optimized": ov,
                                  "gain_pct": pct(ov, iv)}
                pair[pair_name] = rec
            # raw samples and spreads
            raw = {}
            for eng in ("metal_g2_inc", "metal_g2_q8opt", "metal_g4_inc", "metal_g4_q8opt"):
                blk = bench.get("summary", {}).get(f"{model}/{wl}/{eng}", {})
                raw[eng] = {
                    "runs": blk.get("runs"),
                    "prefill_tps_samples": blk.get("prefill_tps", {}).get("samples"),
                    "decode_tps_samples": blk.get("decode_tps", {}).get("samples"),
                    "e2e_ms_samples": blk.get("e2e_ms", {}).get("samples"),
                }
            rows[f"{model}/{wl}"] = {
                "prompt_tokens": prompt_n,
                "pairs": pair,
                "raw_samples": raw,
            }
    # Amdahl calculations
    prof_old = old_cat["cases"]["27b/card185/optimized"]["decode"]
    old_meas = prof_old["measured_gpu_active_ms"]
    old_rows = {r["key"]: r for r in prof_old["rows"]}
    old_q8_combined_ms = old_rows["projection_q8"]["gpu_ms_estimate"] + old_rows["recurrent_output_projection"]["gpu_ms_estimate"]
    old_q8_projection_ms = old_rows["projection_q8"]["gpu_ms_estimate"]
    old_share_projection_measured = old_rows["projection_q8"]["pct_of_measured_gpu"] / 100.0
    old_share_combined_measured = old_q8_combined_ms / old_meas
    old_share_combined_modeled = (old_q8_combined_ms /
                                  prof_old["modeled_gpu_ms_sum"])
    new_prof = cat["decode"]
    new_rows = {r["key"]: r for r in new_prof["rows"]}
    new_q8_combined_ms = new_rows["projection_q8"]["gpu_ms_estimate"] + new_rows["recurrent_output_projection"]["gpu_ms_estimate"]
    new_total_ms = new_prof["modeled_gpu_ms_sum"]
    q8_b1 = fin["weighted_summary"]["27b_decode_b1"]
    q8_b32 = []
    for r in fin["rows"]:
        if r["model"] == "27b" and r["suite"] == "gemm" and r["B"] == 32:
            q8_b32.append({"shape": r["label"], "speedup": r["speedup_paired_median"],
                           "incumbent_ms": r["incumbent"]["group_ms"],
                           "optimized_ms": r["optimized"]["group_ms"]})
    q8_measured_speedup = q8_b1["speedup"]
    amdahl = {}
    for label, share, speedup in (
        ("projection_q8_old_measured_share_actual_isolated_4.05pct", old_share_projection_measured, q8_measured_speedup),
        ("combined_q8_old_measured_share_actual_isolated_4.05pct", old_share_combined_measured, q8_measured_speedup),
        ("combined_q8_old_modeled_share_actual_isolated_4.05pct", old_share_combined_modeled, q8_measured_speedup),
        ("illustrative_share_0.356_speedup_1.5", 0.356, 1.5),
        ("illustrative_share_0.356_speedup_2.0", 0.356, 2.0),
        ("new_modeled_combined_q8_share_speedup_1.5", new_q8_combined_ms / new_total_ms, 1.5),
        ("new_modeled_combined_q8_share_speedup_2.0", new_q8_combined_ms / new_total_ms, 2.0),
    ):
        bound = 1.0 / ((1.0 - share) + share / speedup) if 0 <= share < 1 else None
        amdahl[label] = {
            "share": round(share, 5),
            "speedup": speedup,
            "conditional_gpu_active_speedup": round(bound, 4) if bound else None,
            "conditional_gpu_active_improvement_pct": round((bound - 1) * 100, 2) if bound else None,
        }
    paired_path = EV / "paired-whole-engine" / "paired-whole-engine.json"
    paired = json.loads(paired_path.read_text()) if paired_path.exists() else None
    paired_summary = None
    if paired:
        paired_summary = {"all_ok": paired.get("all_ok"), "results": {}}
        for wl, rec in paired.get("results", {}).items():
            entry = {}
            for g, p in rec.get("pairs", {}).items():
                entry[g] = {
                    "decode_time_ratio_median": p["ratios"]["decode_us"]["median"],
                    "decode_improvement_pct": round((1.0 / p["ratios"]["decode_us"]["median"] - 1) * 100, 2),
                    "prefill_time_ratio_median": p["ratios"]["prefill_us"]["median"],
                    "prefill_improvement_pct": round((1.0 / p["ratios"]["prefill_us"]["median"] - 1) * 100, 2),
                    "e2e_time_ratio_median": p["ratios"]["total_us"]["median"],
                    "gpu_exec_time_ratio_median": p["ratios"]["gpu_exec_us"]["median"],
                    "reps": p["reps"], "checks": p["checks"],
                }
            paired_summary["results"][wl] = entry
    doc = {
        "description": "R003.G.2B performance analysis recalculation from raw evidence",
        "paired_whole_engine_supplement": paired_summary,
        "host_conditions": {
            "note": "Shared host (owner llama-server active); whole-engine absolute times vary with host contention. Rotated same-session pairs and raw samples are preserved; contaminated runs are not hidden.",
            "host_before": bench.get("host_before"),
            "host_after": bench.get("host_after"),
            "all_runs_ok": all(r.get("ok") for r in bench.get("runs", [])),
            "token_agreement": bench.get("token_agreement"),
        },
        "whole_engine": rows,
        "isolated_q8_decode_b1": q8_b1,
        "isolated_q8_b32": q8_b32,
        "amdahl": amdahl,
        "profile": {
            "old_profile_measured_gpu_decode_ms": old_meas,
            "old_profile_modeled_gpu_decode_ms": prof_old["modeled_gpu_ms_sum"],
            "old_projection_q8_measured_pct": round(100 * old_share_projection_measured, 2),
            "old_combined_q8_measured_pct": round(100 * old_share_combined_measured, 2),
            "old_combined_q8_modeled_pct": round(100 * old_share_combined_modeled, 2),
            "new_profile_measured_gpu_decode_ms": new_prof["measured_gpu_active_ms"],
            "new_profile_modeled_gpu_decode_ms": new_total_ms,
            "new_combined_q8_modeled_ms": round(new_q8_combined_ms, 2),
            "new_combined_q8_modeled_pct": round(100 * new_q8_combined_ms / new_total_ms, 2),
            "q8_modeled_time_reduction_pct": round((1 - new_q8_combined_ms / old_q8_combined_ms) * 100, 2),
            "new_decode_rows": new_prof["rows"],
            "new_prefill_rows": cat["prefill"]["rows"],
        },
        "all_ok": bool(bench.get("all_ok", False)),
    }
    (EV / "performance-analysis.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({
        "all_runs_ok": doc["host_conditions"]["all_runs_ok"],
        "q8_b1_speedup": q8_measured_speedup,
        "q8_b1_gb_s": [q8_b1["inc_gb_s"], q8_b1["opt_gb_s"]],
        "old_q8_combined_measured_pct": doc["profile"]["old_combined_q8_measured_pct"],
        "new_q8_combined_modeled_pct": doc["profile"]["new_combined_q8_modeled_pct"],
        "q8_modeled_time_reduction_pct": doc["profile"]["q8_modeled_time_reduction_pct"],
        "amdahl": amdahl,
    }, indent=1))
    return 0 if doc["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
