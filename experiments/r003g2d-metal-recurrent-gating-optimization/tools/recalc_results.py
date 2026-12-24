#!/usr/bin/env python3
"""R003.G.2D — recalculate every performance/numerical claim from raw evidence."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
ARCH_G2C = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization/evidence"


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def med(v):
    return statistics.median(v) if v else None


def main() -> int:
    iso = load(EV / "isolated.json") or {"rows": []}
    base = load(EV / "baseline-isolated.json") or {"rows": []}
    we = load(EV / "whole-engine-bench.json") or {"summary": {}, "runs": []}
    paired = load(EV / "paired-whole-engine.json") or {"results": {}}
    paired08 = load(EV / "paired-whole-engine-08b.json") or {"results": {}}
    we08 = load(EV / "whole-engine-bench-08b.json") or {"summary": {}, "runs": []}
    kq = load(EV / "kernel-qualification.json") or {}
    arch_we = load(ARCH_G2C / "whole-engine-bench.json") or {"summary": {}}
    arch_prof = load(ARCH_G2C / "performance-analysis.json") or {}

    base_rows = {r["key"]: r for r in base["rows"]}
    iso_rows = iso["rows"]
    gate_rows = [r for r in iso_rows if r["kind"] == "gate_decay"]
    sig_rows = [r for r in iso_rows if r["kind"] == "sigmoid"]
    dec_rows = [r for r in iso_rows if r["kind"] == "decay_from_g"]

    # Isolated comparison table
    isolated = []
    for r in gate_rows + sig_rows:
        isolated.append(r)

    # archived R003.G.2C baseline medians from its raw summary
    archived_g4 = {}
    for wl, entry in (arch_we.get("summary") or {}).items():
        if "g4_a7" in entry:
            archived_g4[wl] = {
                "prefill_tps_median": entry["g4_a7"].get("prefill_tps_median"),
                "decode_tps_median": entry["g4_a7"].get("decode_tps_median"),
                "ttft_ms_median": entry["g4_a7"].get("ttft_ms_median"),
                "e2e_s_median": entry["g4_a7"].get("e2e_s_median"),
                "gpu_active_s_median": entry["g4_a7"].get("gpu_active_s_median"),
            }

    # conditional projection from modeled category rows.
    # Baseline for the incremental R003.G.2D projection is the immediate
    # R003.G.2C production model (ms_after_policy / post-a7), with the
    # recurrent_gating row replaced by measured isolated opt gate/sigmoid times
    # (archived R003.G.1 isolated SiLU unchanged). Cumulative pre-G2C totals are
    # also reported separately.
    r3g1 = load(ROOT / "experiments/r003g1-metal-performance-characterization/evidence/isolated-kernels.json") or {"rows": []}
    r3g1_rows = {r["name"]: r for r in r3g1["rows"]}
    proj = {}
    updated_profile = {}
    if arch_prof.get("profile_model"):
        for phase in ("decode", "prefill"):
            rows = arch_prof["profile_model"][phase]["rows"]
            total_pre_g2c = arch_prof["profile_model"][phase].get("modeled_total_ms_before")
            if not total_pre_g2c:
                total_pre_g2c = sum(r["gpu_ms_estimate"] for r in rows)
            base_rows_ms = [(r, r.get("ms_after_policy", r["gpu_ms_estimate"])) for r in rows]
            total_before = sum(ms for _, ms in base_rows_ms)
            rec = next((r for r in rows if r["key"] == "recurrent_gating"), None)
            if not rec:
                continue
            old = rec["gpu_ms_estimate"]
            B = 1 if phase == "decode" else 32
            old_gate_u = base_rows[f"27b_gate_decay_B{B}"]["gpu_us_median"]
            old_sig_u = r3g1_rows[f"ssm_sigmoid_B{B}"]["gpu_ms_median"] * 1000.0
            old_silu_u = r3g1_rows[f"silu_qdim_B{B}"]["gpu_ms_median"] * 1000.0
            new_gate_u = next(r for r in gate_rows if r["model"] == "27b" and r["B"] == B)["optimized_gpu_us_median"]
            new_sig_u = next(r for r in sig_rows if r["model"] == "27b" and r["B"] == B)["optimized_gpu_us_median"]
            old_unit_ms = 48.0 * (old_gate_u + old_sig_u + old_silu_u) / 1000.0
            new_unit_ms = 48.0 * (new_gate_u + new_sig_u + old_silu_u) / 1000.0
            units = old / old_unit_ms
            new_rec = units * new_unit_ms
            components = {
                "units": units,
                "old_gate_us": old_gate_u, "old_sigmoid_us": old_sig_u, "old_silu_us": old_silu_u,
                "new_gate_us": new_gate_u, "new_sigmoid_us": new_sig_u, "new_silu_us": old_silu_u,
                "old_total_ms": old, "new_total_ms": new_rec,
                "old_unit_ms": old_unit_ms, "new_unit_ms": new_unit_ms,
            }
            total_after = total_before - old + new_rec
            proj[phase] = {**components,
                           "affected_share_before": old / total_before,
                           "row_ratio": new_rec / old,
                           "speedup_vs_g2c_model": total_before / total_after,
                           "modeled_g2c_total_ms": total_before,
                           "modeled_total_after_ms": total_after,
                           "modeled_pre_g2c_total_ms": total_pre_g2c,
                           "speedup_vs_pre_g2c_model": total_pre_g2c / total_after}
            prof_rows = []
            for r, base_ms in base_rows_ms:
                after_ms = new_rec if r["key"] == "recurrent_gating" else base_ms
                prof_rows.append({
                    "key": r["key"], "label": r["label"],
                    "base_g2c_ms": base_ms, "after_g2d_ms": after_ms,
                    "share_before_pct": 100.0 * base_ms / total_before,
                    "share_after_pct": 100.0 * after_ms / total_after,
                })
            prof_rows.sort(key=lambda x: -x["share_after_pct"])
            updated_profile[phase] = {
                "rows": prof_rows,
                "total_g2c_ms": total_before,
                "total_after_ms": total_after,
                "speedup_vs_g2c_model": total_before / total_after,
            }

    doc = {
        "description": "R003.G.2D recalculated performance/numerical summary",
        "isolated": isolated,
        "baseline_archived_rows": base["rows"],
        "baseline_breakdown_27b": base.get("gate_decay_breakdown_27b"),
        "archived_g4_a7_before": archived_g4,
        "whole_engine_primary": we.get("summary", {}),
        "whole_engine_08b": we08.get("summary", {}),
        "paired_whole_engine": paired.get("results", {}),
        "paired_whole_engine_08b": paired08.get("results", {}),
        "conditional_projections": proj,
        "updated_profile_model": updated_profile,
        "kernel_qualification_totals": kq.get("totals"),
        "device_counters": kq.get("device_counters"),
    }
    (EV / "performance-analysis.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", EV / "performance-analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
