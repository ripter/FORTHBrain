#!/usr/bin/env python3
"""Independent recalculation of R003.E cross-engine 27B benchmark summary
directly from raw archived logs & JSON (`evidence/bench-raw.json`).
"""
from __future__ import annotations
import json
from pathlib import Path
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def stats_of(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None, "iqr": None}
    s = sorted(vals)
    q1 = statistics.quantiles(s, n=4)[0] if len(s) >= 4 else s[0]
    q3 = statistics.quantiles(s, n=4)[2] if len(s) >= 4 else s[-1]
    return {
        "n": len(s),
        "median": round(statistics.median(s), 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "iqr": round(q3 - q1, 3),
    }


def main() -> int:
    raw_path = EVIDENCE / "bench-raw.json"
    raw = json.loads(raw_path.read_text())
    workloads_doc = json.loads((EVIDENCE / "workloads.json").read_text())
    runs = raw["runs"]

    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        if not r.get("ok"):
            continue
        key = (r["engine"], r["workload"])
        groups.setdefault(key, []).append(r)

    summary_rows = []
    for (engine, workload), items in sorted(groups.items()):
        if engine == "llamacpp-metal":
            load_ms = [x["load_us"] / 1000.0 for x in items]
            prompt_toks = items[0]["prompt_tokens"]
            prompt_ms = [x["obs"]["timings"]["prompt_ms"] for x in items]
            prompt_tps = [prompt_toks / (ms / 1000.0) for ms in prompt_ms if ms > 0]
            pred_n = [x["obs"]["timings"].get("predicted_n", 0) for x in items]
            pred_ms = [x["obs"]["timings"].get("predicted_ms", 0.0) for x in items]
            pred_tps = [x["obs"]["timings"].get("predicted_per_second", 0.0) for x in items]
            client_ttft_ms = [x["obs"]["client_ttft_ms"] for x in items if x["obs"]["client_ttft_ms"] is not None]
            client_total_ms = [x["obs"]["client_total_ms"] for x in items]
            rss_mib = [x["peak_rss_bytes"] / (1024 ** 2) for x in items]
            row = {
                "engine": engine,
                "workload": workload,
                "prompt_tokens": prompt_toks,
                "reps": len(items),
                "load_ms": stats_of(load_ms),
                "prefill_ms": stats_of(prompt_ms),
                "prefill_tps": stats_of(prompt_tps),
                "ttft_engine_ms": stats_of(prompt_ms),  # prompt_ms is engine-side TTFT proxy
                "ttft_client_ms": stats_of(client_ttft_ms),
                "decode_steps": stats_of(pred_n),
                "decode_ms": stats_of(pred_ms),
                "decode_tps": stats_of(pred_tps),
                "total_ms": stats_of(client_total_ms),
                "peak_rss_mib": stats_of(rss_mib),
                "eff_batch": None,
                "gpu_proj": None,
                "gpu_cmds": None,
                "gpu_waits": None,
                "gpu_exec_ms": None,
                "token_ids_rep0": items[0]["obs"]["tokens"][:16],
                "all_reps_identical_tokens": len({tuple(x["obs"]["tokens"]) for x in items}) == 1,
                "timing_note": "llama.cpp predicted_n/predicted_ms counts emitted tokens after prompt evaluation; client_ttft_ms is first SSE chunk.",
            }
        else:
            load_ms = [x["meta"]["load_us"] / 1000.0 for x in items]
            prompt_toks = items[0]["measured"]["prompt_tokens"]
            prefill_ms = [x["measured"]["prefill_us"] / 1000.0 for x in items]
            prefill_tps = [prompt_toks / (ms / 1000.0) for ms in prefill_ms if ms > 0]
            ttft_ms = [x["measured"]["ttft_us"] / 1000.0 for x in items]
            dec_steps = [x["measured"]["decode_steps"] for x in items]
            dec_ms = [x["measured"]["decode_us"] / 1000.0 for x in items]
            dec_tps = [s / (ms / 1000.0) for s, ms in zip(dec_steps, dec_ms) if ms > 0 and s > 0]
            total_ms = [x["measured"]["total_us"] / 1000.0 for x in items]
            rss_mib = [x["peak_rss_bytes"] / (1024 ** 2) for x in items]
            row = {
                "engine": engine,
                "workload": workload,
                "prompt_tokens": prompt_toks,
                "reps": len(items),
                "load_ms": stats_of(load_ms),
                "prefill_ms": stats_of(prefill_ms),
                "prefill_tps": stats_of(prefill_tps),
                "ttft_engine_ms": stats_of(ttft_ms),
                "ttft_client_ms": stats_of(ttft_ms),
                "decode_steps": stats_of(dec_steps),
                "decode_ms": stats_of(dec_ms),
                "decode_tps": stats_of(dec_tps),
                "total_ms": stats_of(total_ms),
                "peak_rss_mib": stats_of(rss_mib),
                "eff_batch": items[0]["measured"].get("eff_batch"),
                "gpu_proj": items[0]["measured"].get("gpu_proj"),
                "gpu_cmds": items[0]["measured"].get("gpu_cmds"),
                "gpu_waits": items[0]["measured"].get("gpu_waits"),
                "gpu_exec_ms": stats_of([x["measured"].get("gpu_exec_us", 0) / 1000.0 for x in items]),
                "token_ids_rep0": items[0]["measured"].get("ids", [])[:16],
                "all_reps_identical_tokens": len({tuple(x["measured"].get("ids", [])) for x in items}) == 1,
                "timing_note": "FORTHBrain decode_steps = n_gen - 1 committed forward steps after prefill logits; internal driver timing.",
            }
        summary_rows.append(row)

    # Check token agreement across FORTHBrain engines per workload
    fb_token_agreement = {}
    for w in workloads_doc["workloads"]:
        sets = {
            (r["engine"]): tuple(r["measured"].get("ids", []))
            for r in runs if r.get("ok") and r["engine"] != "llamacpp-metal" and r["workload"] == w
        }
        fb_token_agreement[w] = len(set(sets.values())) <= 1

    # Compute key ratios (Metal R002 vs CPU R002, llama.cpp Metal vs Metal R002)
    by_key = {(r["engine"], r["workload"]): r for r in summary_rows}
    ratios = []
    for w in workloads_doc["workloads"]:
        cpu = by_key.get(("fb-cpu-r002", w))
        met = by_key.get(("fb-metal-r002-b16", w))
        mst = by_key.get(("fb-metal-stock-b16", w))
        llc = by_key.get(("llamacpp-metal", w))
        entry = {"workload": w}
        if cpu and met:
            entry["metal_r002_vs_cpu_prefill_speedup"] = round(met["prefill_tps"]["median"] / cpu["prefill_tps"]["median"], 3)
            entry["metal_r002_vs_cpu_decode_speedup"] = round(met["decode_tps"]["median"] / cpu["decode_tps"]["median"], 3)
        if mst and met:
            entry["metal_r002_vs_stock_prefill_speedup"] = round(met["prefill_tps"]["median"] / mst["prefill_tps"]["median"], 3)
            entry["metal_r002_vs_stock_decode_speedup"] = round(met["decode_tps"]["median"] / mst["decode_tps"]["median"], 3)
        if llc and met:
            entry["llamacpp_vs_metal_r002_prefill_ratio"] = round(llc["prefill_tps"]["median"] / met["prefill_tps"]["median"], 3)
            entry["llamacpp_vs_metal_r002_decode_ratio"] = round(llc["decode_tps"]["median"] / met["decode_tps"]["median"], 3)
        ratios.append(entry)

    out = {
        "model": workloads_doc["model"],
        "context": workloads_doc["context"],
        "max_new": workloads_doc["max_new"],
        "reps": workloads_doc["reps"],
        "llamacpp_tokenizer_cross_check": workloads_doc.get("llamacpp_tokenizer_cross_check"),
        "forthbrain_token_agreement": fb_token_agreement,
        "summary": summary_rows,
        "ratios": ratios,
    }
    (EVIDENCE / "performance-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote evidence/performance-summary.json")
    for r in summary_rows:
        print(f"  {r['engine']:20s} {r['workload']:9s} "
              f"prefill={r['prefill_tps']['median']:7.2f} tok/s  "
              f"ttft={r['ttft_engine_ms']['median']:8.1f} ms  "
              f"decode={r['decode_tps']['median']:6.2f} tok/s  "
              f"steps={r['decode_steps']['median']}  "
              f"rss={r['peak_rss_mib']['median']:8.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
