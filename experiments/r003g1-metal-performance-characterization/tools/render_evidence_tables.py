#!/usr/bin/env python3
"""R003.G.1 — Print markdown table fragments from structured evidence for docs."""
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
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "baseline"):
        p = load("performance-summary.json")
        if p:
            for tag in ("27b", "08b"):
                print(f"\n### {tag} baseline")
                print("| Workload | Engine | Prefill tok/s | Decode tok/s | TTFT ms | Total ms | GPU exec ms | GPU wait ms | Waits |")
                print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
                for wl, blk in p["models"][tag]["workloads"].items():
                    for eng in ("cpu_r002", "metal_g2", "metal_g3", "metal_g4"):
                        e = blk["engines"].get(eng)
                        if not e:
                            continue
                        print(f"| {wl} | {eng} | {e['prefill_tps']['median']:.2f} | {e['decode_tps']['median']:.2f} | "
                              f"{e['ttft_ms']['median']:.1f} | {e['total_ms']['median']:.1f} | "
                              f"{e['gpu_exec_ms']['median']:.1f} | {e['gpu_wait_ms']['median']:.1f} | {e['sync_waits']['median']:.0f} |")
                if p.get("llamacpp") and p["llamacpp"].get(tag):
                    for wl, e in p["llamacpp"][tag]["workloads"].items():
                        print(f"| {wl} | llama.cpp current | {e['internal_prefill_tps']['median']:.2f} | "
                              f"{e['sse_committed_decode_tps']['median']:.2f} | {e['client_ttft_ms']['median']:.1f} | "
                              f"{e['client_total_ms']['median']:.1f} | n/a | n/a | n/a |")
    if what in ("all", "whole"):
        p = load("whole-engine-profile.json")
        if p:
            print("\n### whole-engine breakdown")
            for tag, b in p["workload_breakdowns"].items():
                for phase in ("prefill", "decode"):
                    x = b[phase]
                    print(f"\n{tag} {phase}: measured GPU {x['measured_gpu_active_ms']:.1f} ms; modeled {x['modeled_gpu_ms_sum']:.1f} ms; unaccounted {x['unaccounted_ms']:.1f} ms")
                    print("| Category | GPU ms est | % modeled | % measured |")
                    print("|---|---:|---:|---:|")
                    for r in sorted(x["rows"], key=lambda r: -r["gpu_ms_estimate"]):
                        if r["gpu_ms_estimate"] > 0 or r["key"] == "shared_embedding_logits":
                            print(f"| {r['label']} | {r['gpu_ms_estimate']:.2f} | {r['pct_of_modeled_gpu']:.1f} | {r['pct_of_measured_gpu']:.1f} |")
    if what in ("all", "fidelity"):
        p = load("fidelity-cost.json")
        if p:
            for k, ex in p["experiments"].items():
                print(f"\n### {k}")
                print(json.dumps(ex.get("timings"), indent=2)[:2500])
                for ek, ev in ex.items():
                    if ek.startswith("errors"):
                        print(ek, {kk: ev.get(kk) for kk in ("max_abs_error", "max_scaled_relative_error", "bitwise_different_elements", "nonfinite_ref", "nonfinite_alt")})
    if what in ("all", "tax"):
        p = load("fidelity-tax-share.json")
        if p:
            print(json.dumps(p["diagnostic_speedups"], indent=2))
            for k, v in p["workloads"].items():
                print(k, "gpu_tax_pct", round(v["strict_tax_pct_of_measured_gpu_active"] or 0, 1),
                      "wall_tax_pct", round(v["strict_tax_pct_of_wall_engine"] or 0, 1),
                      "exact_vsum_recoverable_ms", round(v["strict_compatible_exact_vsum_tax_recoverable_ms"], 2))
    if what in ("all", "bw"):
        p = load("bandwidth-analysis.json")
        if p:
            print(json.dumps(p["device_stream_measurements"], indent=2))
            print("inventory 27b:", {k: p["model_inventory"]["27b"][k] for k in ("trunk_q8_weight_bytes", "trunk_bf16_weight_bytes", "trunk_weight_bytes_total")})
            print("iso q8:", {k: p["isolated_projection_effective_bandwidth"].get(k) for k in ("q8_decode_logical_weight_bytes", "q8_decode_isolated_gpu_ms", "q8_decode_logical_gb_s", "bf16_decode_logical_weight_bytes", "bf16_decode_isolated_gpu_ms", "bf16_decode_logical_gb_s")})
            print("ceilings:", json.dumps(p["bandwidth_ceiling_estimates"], indent=2))
            print("kv traffic:", json.dumps(p["decode_27b_logical_traffic"]["kv_traffic_at_contexts"], indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
