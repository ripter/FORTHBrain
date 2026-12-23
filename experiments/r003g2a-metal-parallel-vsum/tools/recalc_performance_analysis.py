#!/usr/bin/env python3
"""R003.G.2A — Recalculate performance summaries, Amdahl predictions, and
observed-vs-predicted comparisons from raw structured evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
ARCH_EV = ROOT / "experiments/r003g1-metal-performance-characterization/evidence"


def med(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return None
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2


def main() -> int:
    bench = json.loads((EV / "whole-engine-bench.json").read_text())
    iso = json.loads((EV / "isolated-vsum-bench.json").read_text())
    vs = json.loads((EV / "vsum-time-model.json").read_text())
    prof = json.loads((EV / "profile-categories.json").read_text()) if (EV / "profile-categories.json").exists() else {}

    # Isolated summary
    iso_summary = {}
    for c in iso["cases"]:
        t = c["timings"]
        iso_summary[c["name"]] = {
            "model": c["model"],
            "B": c["shape"]["B"], "L": c["shape"]["L_max"],
            "incumbent_gpu_ms": t["incumbent"]["gpu_ms_median"],
            "optimized_gpu_ms": t["optimized"]["gpu_ms_median"],
            "incumbent_group_gpu_ms": t["group_incumbent"]["gpu_ms_per_dispatch_median"],
            "optimized_group_gpu_ms": t["group_optimized"]["gpu_ms_per_dispatch_median"],
            "incumbent_client_ms": t["incumbent"]["command_ms_median"],
            "optimized_client_ms": t["optimized"]["command_ms_median"],
            "speedup_gpu": c["speedup_gpu_median"],
            "speedup_group": c["speedup_group_gpu_median"],
            "speedup_client": c["speedup_client_command_median"],
            "bit_differences": c["numerical"]["bit_differences"],
            "logical_bandwidth_gb_s": c["effective_logical_bandwidth_gb_s"],
        }
    iso_decode_27b = {k: v for k, v in iso_summary.items() if v["model"] == "27b" and "_decode_" in k}
    iso_decode_08b = {k: v for k, v in iso_summary.items() if v["model"] == "08b" and "_decode_" in k}

    # Whole-engine summary tables
    summary = bench.get("summary", {})
    engines = ["cpu_r002", "metal_g2", "metal_g3", "metal_g4_inc", "metal_g4_opt"]
    tables = {}
    for key, blk in summary.items():
        model, wl, eng = key.split("/")
        t = tables.setdefault(f"{model}/{wl}", {})
        t[eng] = {
            "runs": blk["runs"],
            "prefill_tps": blk["prefill_tps"],
            "decode_tps": blk["decode_tps"],
            "ttft_ms": blk["ttft_ms"],
            "e2e_ms": blk["e2e_ms"],
            "gpu_exec_ms": blk["gpu_exec_ms"],
        }
    primary = {}
    for key, t in tables.items():
        model, wl = key.split("/")
        inc = t.get("metal_g4_inc")
        opt = t.get("metal_g4_opt")
        if not inc or not opt:
            continue
        # raw runs for counters/fallbacks/kv/etc
        inc_runs = [r for r in bench["runs"] if r["model"] == model and r["workload"] == wl
                    and r["engine"] == "metal_g4_inc" and r["ok"]]
        opt_runs = [r for r in bench["runs"] if r["model"] == model and r["workload"] == wl
                    and r["engine"] == "metal_g4_opt" and r["ok"]]
        primary[key] = {
            "incumbent": inc, "optimized": opt,
            "prefill_speedup_ratio": opt["prefill_tps"]["median"] / inc["prefill_tps"]["median"],
            "decode_speedup_ratio": opt["decode_tps"]["median"] / inc["decode_tps"]["median"],
            "decode_speedup_pct": 100.0 * (opt["decode_tps"]["median"] / inc["decode_tps"]["median"] - 1.0),
            "ttft_ratio": inc["ttft_ms"]["median"] / opt["ttft_ms"]["median"],
            "e2e_speedup_ratio": inc["e2e_ms"]["median"] / opt["e2e_ms"]["median"],
            "e2e_reduction_pct": 100.0 * (1.0 - opt["e2e_ms"]["median"] / inc["e2e_ms"]["median"]),
            "gpu_active_speedup_ratio": inc["gpu_exec_ms"]["median"] / opt["gpu_exec_ms"]["median"],
            "gpu_active_reduction_ms": inc["gpu_exec_ms"]["median"] - opt["gpu_exec_ms"]["median"],
            "gpu_active_reduction_pct": 100.0 * (1.0 - opt["gpu_exec_ms"]["median"] / inc["gpu_exec_ms"]["median"]),
            "incumbent_detail": {
                "sync_waits": inc_runs[0]["sync_waits"] if inc_runs else None,
                "forward_calls": inc_runs[0]["forward_calls"] if inc_runs else None,
                "waits_per_forward": inc_runs[0]["waits_per_forward"] if inc_runs else None,
                "kv_upload_b": inc_runs[0]["measured"].get("kv_upload_b") if inc_runs else None,
                "kv_download_b": inc_runs[0]["measured"].get("kv_download_b") if inc_runs else None,
                "attn_fallbacks": inc_runs[0]["measured"].get("attn_fallbacks") if inc_runs else None,
                "rec_cpu_fallbacks": inc_runs[0]["measured"].get("rec_cpu_fallbacks") if inc_runs else None,
                "attn_blocks": inc_runs[0]["measured"].get("attn_blocks") if inc_runs else None,
                "vsum_calls": (inc_runs[0]["measured"].get("vsum_inc_calls") if inc_runs else None),
                "vsum_kernel": inc_runs[0]["measured"].get("vsum_kernel") if inc_runs else None,
                "vsum_selector": inc_runs[0]["measured"].get("vsum_selector") if inc_runs else None,
                "vsum_fallbacks": inc_runs[0]["measured"].get("vsum_fallbacks") if inc_runs else None,
            },
            "optimized_detail": {
                "sync_waits": opt_runs[0]["sync_waits"] if opt_runs else None,
                "forward_calls": opt_runs[0]["forward_calls"] if opt_runs else None,
                "waits_per_forward": opt_runs[0]["waits_per_forward"] if opt_runs else None,
                "kv_upload_b": opt_runs[0]["measured"].get("kv_upload_b") if opt_runs else None,
                "kv_download_b": opt_runs[0]["measured"].get("kv_download_b") if opt_runs else None,
                "attn_fallbacks": opt_runs[0]["measured"].get("attn_fallbacks") if opt_runs else None,
                "rec_cpu_fallbacks": opt_runs[0]["measured"].get("rec_cpu_fallbacks") if opt_runs else None,
                "attn_blocks": opt_runs[0]["measured"].get("attn_blocks") if opt_runs else None,
                "vsum_calls": (opt_runs[0]["measured"].get("vsum_opt_calls") if opt_runs else None),
                "vsum_kernel": opt_runs[0]["measured"].get("vsum_kernel") if opt_runs else None,
                "vsum_selector": opt_runs[0]["measured"].get("vsum_selector") if opt_runs else None,
                "vsum_fallbacks": opt_runs[0]["measured"].get("vsum_fallbacks") if opt_runs else None,
            },
        }

    # Predictions from vsum schedule model vs observed
    predictions = {}
    for key, base in primary.items():
        model, wl = key.split("/")
        vm = vs["workloads"].get(key)
        if not vm:
            continue
        vsum_inc = vm["modeled_vsum_gpu_ms"]["incumbent"]
        vsum_opt = vm["modeled_vsum_gpu_ms"]["optimized"]
        d_total = vsum_inc - vsum_opt
        d_dec = vm["modeled_vsum_gpu_ms"]["incumbent_decode"] - vm["modeled_vsum_gpu_ms"]["optimized_decode"]
        d_pre = vm["modeled_vsum_gpu_ms"]["incumbent_prefill"] - vm["modeled_vsum_gpu_ms"]["optimized_prefill"]
        inc_dec_ms = base["incumbent"]["decode_tps"]["median"]
        # use decode duration from raw runs
        inc_runs = [r for r in bench["runs"] if r["model"] == model and r["workload"] == wl and r["engine"] == "metal_g4_inc" and r["ok"]]
        opt_runs = [r for r in bench["runs"] if r["model"] == model and r["workload"] == wl and r["engine"] == "metal_g4_opt" and r["ok"]]
        inc_dec_ms = med([r["decode_ms"] for r in inc_runs])
        opt_dec_ms = med([r["decode_ms"] for r in opt_runs])
        inc_pre_ms = med([r["prefill_ms"] for r in inc_runs])
        opt_pre_ms = med([r["prefill_ms"] for r in opt_runs])
        inc_e2e_ms = base["incumbent"]["e2e_ms"]["median"]
        opt_e2e_ms = base["optimized"]["e2e_ms"]["median"]
        pred_dec_ms = max(1e-6, inc_dec_ms - d_dec)
        pred_e2e_ms = max(1e-6, inc_e2e_ms - d_total)
        pred_pre_ms = max(1e-6, inc_pre_ms - d_pre)
        pred_decode_speedup = inc_dec_ms / pred_dec_ms
        obs_decode_speedup = inc_dec_ms / opt_dec_ms if opt_dec_ms > 0 else None
        obs_gpu_speedup = base["gpu_active_speedup_ratio"]
        share = vsum_inc / base["incumbent"]["gpu_exec_ms"]["median"] if base["incumbent"]["gpu_exec_ms"]["median"] else None
        vsum_speed = vsum_inc / vsum_opt if vsum_opt else None
        if share is not None and vsum_speed:
            bound_gpu_speedup = 1.0 / (1.0 - share + share / vsum_speed)
        else:
            bound_gpu_speedup = None
        predictions[key] = {
            "modeled_vsum_ms": vm["modeled_vsum_gpu_ms"],
            "vsum_share_of_incumbent_measured_gpu_exec": share,
            "vsum_share_of_incumbent_decode_ms": (vm["modeled_vsum_gpu_ms"]["incumbent_decode"] / inc_dec_ms) if inc_dec_ms else None,
            "vsum_share_of_optimized_measured_gpu_exec": vm["modeled_vsum_share_of_measured_gpu_exec"]["optimized"],
            "predicted_decode_ms": pred_dec_ms,
            "predicted_decode_speedup_ratio": pred_decode_speedup,
            "observed_decode_speedup_ratio": obs_decode_speedup,
            "predicted_decode_reduction_pct": 100.0 * (1.0 - pred_dec_ms / inc_dec_ms),
            "observed_decode_reduction_pct": 100.0 * (1.0 - opt_dec_ms / inc_dec_ms),
            "predicted_e2e_ms": pred_e2e_ms,
            "predicted_e2e_speedup_ratio": inc_e2e_ms / pred_e2e_ms,
            "observed_e2e_speedup_ratio": inc_e2e_ms / opt_e2e_ms,
            "predicted_prefill_ms": pred_pre_ms,
            "observed_prefill_ms": opt_pre_ms,
            "predicted_prefill_speedup_ratio": inc_pre_ms / pred_pre_ms,
            "observed_prefill_speedup_ratio": inc_pre_ms / opt_pre_ms,
            "amdahl_gpu_active_speedup_bound": bound_gpu_speedup,
            "observed_gpu_active_speedup_ratio": obs_gpu_speedup,
            "observed_gpu_active_reduction_pct": base["gpu_active_reduction_pct"],
        }

    # R003.G.1 conditional projection check
    share547 = 0.279
    speed_diag = 23.68
    amdahl_547_diag = 1.0 / ((1.0 - share547) + share547 / speed_diag)

    doc = {
        "description": "R003.G.2A recalculated performance analysis from raw isolated and whole-engine evidence",
        "isolated": {
            "summary": iso_summary,
            "archived_diagnostic_speedup_23b": 23.68,
            "m1_reproduced_speedup": json.loads((EV / "diagnostic-reproduction.json").read_text())["speedup_gpu_median"],
            "decode_27b_speedups_group": {k: v["speedup_group"] for k, v in iso_decode_27b.items()},
            "decode_08b_speedups_group": {k: v["speedup_group"] for k, v in iso_decode_08b.items()},
            "geometry_sweep": iso["geometry_sweep"],
        },
        "whole_engine": {
            "tables": tables,
            "primary": primary,
            "token_agreement": bench.get("token_agreement"),
            "all_runs_ok": all(r["ok"] for r in bench["runs"]),
            "n_runs": len(bench["runs"]),
        },
        "predictions": predictions,
        "r003g1_amdahl_547_diagnostic_bound": {
            "share": share547, "hypothetical_speedup": speed_diag,
            "bound": amdahl_547_diag,
            "note": "Conditional GPU-active throughput bound from archived 27.9% share and hypothetical 23.68x vsum speedup; not a measured whole-engine guarantee.",
        },
        "profile_categories": prof.get("cases", {}),
    }
    (EV / "performance-analysis.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("PRIMARY:")
    for k, v in sorted(primary.items()):
        print(f"  {k}: decode {v['incumbent']['decode_tps']['median']:.2f}->{v['optimized']['decode_tps']['median']:.2f} "
              f"({v['decode_speedup_pct']:+.1f}%) e2e={v['e2e_reduction_pct']:+.1f}% "
              f"gpu={v['gpu_active_reduction_pct']:+.1f}%")
    print("PREDICTIONS:")
    for k, v in sorted(predictions.items()):
        print(f"  {k}: pred dec x{v['predicted_decode_speedup_ratio']:.3f} obs x{v['observed_decode_speedup_ratio']:.3f} "
              f"pred e2e x{v['predicted_e2e_speedup_ratio']:.3f} obs x{v['observed_e2e_speedup_ratio']:.3f} "
              f"share={v['vsum_share_of_incumbent_measured_gpu_exec']} bound={v['amdahl_gpu_active_speedup_bound']} "
              f"obs_gpu=x{v['observed_gpu_active_speedup_ratio']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
