#!/usr/bin/env python3
"""Print compact evidence summaries used to populate REPORT.md."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"


def load(name):
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    bench = load("whole-engine-bench.json")
    if bench:
        print("=== WHOLE ENGINE ===")
        for key in sorted(bench.get("summary", {})):
            blk = bench["summary"][key]
            pf = blk.get("prefill_tps", {})
            dc = blk.get("decode_tps", {})
            e2e = blk.get("e2e_ms", {})
            gpu = blk.get("gpu_exec_ms", {})
            print(f"{key:45s} n={blk.get('runs')} pf={pf.get('median')} {pf.get('samples')} "
                  f"dc={dc.get('median')} {dc.get('samples')} e2e={e2e.get('median')} "
                  f"gpu={gpu.get('median')}")
    perf = load("performance-analysis.json")
    if perf:
        print("=== PERF ===")
        print("all_runs_ok", perf["host_conditions"]["all_runs_ok"])
        print("token_agreement", {k: v.get("match") for k, v in perf["host_conditions"]["token_agreement"].items()})
        for wl in ("27b/w3_short", "27b/card185", "27b/long512", "27b/long1200",
                   "08b/w3_short", "08b/card185", "08b/long512"):
            if wl in perf["whole_engine"]:
                row = perf["whole_engine"][wl]
                print(wl)
                for pn in ("g2", "g4"):
                    if pn in row["pairs"]:
                        p = row["pairs"][pn]
                        print(" ", pn, {f: (v["incumbent"], v["optimized"], v["gain_pct"])
                                        for f, v in p.items() if f in ("prefill_tps", "decode_tps", "e2e_ms", "gpu_exec_ms", "ttft_ms")})
        print("amdahl", json.dumps(perf["amdahl"], indent=1))
    cats = load("profile-categories.json")
    if cats:
        print("=== NEW PROFILE DECODE (modeled) ===")
        tot = cats["decode"]["modeled_gpu_ms_sum"]
        for r in sorted(cats["decode"]["rows"], key=lambda r: -r["gpu_ms_estimate"])[:8]:
            print(f"{r['key']:30s} {r['gpu_ms_estimate']:8.1f} ms {r['pct_of_modeled_gpu']:5.1f}% modeled")
        print("measured_gpu_active_ms", cats["decode"]["measured_gpu_active_ms"],
              "modeled", tot, "q8_combined", cats["q8_combined_ms"])
        print("prefill modeled", cats["prefill"]["modeled_gpu_ms_sum"],
              "measured", cats["prefill"]["measured_gpu_active_ms"])
    qual = load("q8-kernel-qualification.json")
    if qual:
        print("=== QUAL ===", json.dumps(qual["summary"], sort_keys=True))
    wm = load("whole-model/whole-model-qualification.json")
    if wm:
        print("=== WHOLE MODEL ===", wm.get("all_ok"),
              {k: v.get("ok") for k, v in wm.get("results", {}).items()})
    ai = load("archive-integrity.json")
    if ai:
        print("=== ARCHIVE ===", ai.get("ok"), ai.get("historical_tracked_files_checked"), ai.get("unexpected_top_level_changes"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
