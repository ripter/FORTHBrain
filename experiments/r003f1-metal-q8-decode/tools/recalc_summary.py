#!/usr/bin/env python3
"""Independently recalculate all R003.F.1 metrics directly from raw JSON evidence."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import statistics

EXP = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = EXP / "evidence"
R003E_SUMMARY = ROOT / "experiments/r003e-metal-qwen27b/evidence/performance-summary.json"
Q8_BYTES_27B = 24_624_660_480
Q8_BYTES_08B = 374_341_632


def med_minmax(vals: list[float]) -> dict:
    return {
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def summarize_bench(path: Path, q8_bytes: int) -> dict:
    raw = json.loads(path.read_text())
    groups = defaultdict(list)
    for r in raw["runs"]:
        assert r["ok"], f"failed run: {r}"
        groups[(r["workload"], r["engine"])].append(r)

    workloads = list(raw["workloads"].keys())
    engines = ["fb-cpu-r002", "fb-metal-r002-b16-b1", "fb-metal-r002-b16-opt"]
    table = {}
    token_agreement = {}
    for w in workloads:
        ref_ids = None
        w_agree = True
        for e in engines:
            rows = groups[(w, e)]
            prefill_tps, decode_tps, ttft_ms, total_ms, load_ms, rss_mib, fp_mib = [], [], [], [], [], [], []
            gpu_exec_ms, gpu_wait_ms, gpu_sub_ms, cmds, waits, dispatches, dsteps = [], [], [], [], [], [], []
            for r in rows:
                m = r["measured"]
                np_tok = m["prompt_tokens"]
                ds = m["decode_steps"]
                dsteps.append(ds)
                if ref_ids is None:
                    ref_ids = m.get("ids")
                elif m.get("ids") != ref_ids:
                    w_agree = False
                prefill_tps.append(np_tok / (m["prefill_us"] / 1e6))
                decode_tps.append(ds / (m["decode_us"] / 1e6))
                ttft_ms.append(m["ttft_us"] / 1e3)
                total_ms.append(m["total_us"] / 1e3)
                load_ms.append(r["meta"]["load_us"] / 1e3)
                rss_mib.append(r["peak_rss_bytes"] / (1024 ** 2))
                fp_mib.append(r["peak_footprint_bytes"] / (1024 ** 2))
                gpu_exec_ms.append(m.get("gpu_exec_us", 0) / 1e3)
                gpu_wait_ms.append(m.get("gpu_wait_us", 0) / 1e3)
                gpu_sub_ms.append(m.get("gpu_sub_us", 0) / 1e3)
                cmds.append(m.get("gpu_cmds", 0))
                waits.append(m.get("gpu_waits", 0))
                dispatches.append(m.get("gpu_proj", 0))
            table[f"{w}:{e}"] = {
                "workload": w,
                "engine": e,
                "prompt_tokens": raw["workloads"][w]["token_count"],
                "n_reps": len(rows),
                "decode_steps": dsteps,
                "load_ms": med_minmax(load_ms),
                "prefill_tps": med_minmax(prefill_tps),
                "decode_tps": med_minmax(decode_tps),
                "ttft_ms": med_minmax(ttft_ms),
                "total_ms": med_minmax(total_ms),
                "gpu_exec_ms": med_minmax(gpu_exec_ms),
                "gpu_wait_ms": med_minmax(gpu_wait_ms),
                "gpu_sub_ms": med_minmax(gpu_sub_ms),
                "gpu_cmds_median": int(statistics.median(cmds)),
                "gpu_waits_median": int(statistics.median(waits)),
                "gpu_tok_proj_median": int(statistics.median(dispatches)),
                "cpu_peak_rss_mib": med_minmax(rss_mib),
                "peak_footprint_mib": med_minmax(fp_mib),
            }
        token_agreement[w] = {
            "all_engines_identical": w_agree,
            "n_tokens": len(ref_ids) if ref_ids else 0,
            "token_ids": ref_ids,
        }

    ratios = {}
    for w in workloads:
        cpu = table[f"{w}:fb-cpu-r002"]
        b1 = table[f"{w}:fb-metal-r002-b16-b1"]
        opt = table[f"{w}:fb-metal-r002-b16-opt"]
        ratios[w] = {
            "opt_vs_b1_decode": round(opt["decode_tps"]["median"] / b1["decode_tps"]["median"], 4),
            "opt_vs_b1_prefill": round(opt["prefill_tps"]["median"] / b1["prefill_tps"]["median"], 4),
            "opt_vs_cpu_decode": round(opt["decode_tps"]["median"] / cpu["decode_tps"]["median"], 4),
            "opt_vs_cpu_prefill": round(opt["prefill_tps"]["median"] / cpu["prefill_tps"]["median"], 4),
            "opt_beats_cpu_decode": opt["decode_tps"]["median"] > cpu["decode_tps"]["median"],
            "opt_beats_cpu_prefill": opt["prefill_tps"]["median"] > cpu["prefill_tps"]["median"],
        }
    return {
        "model": raw["model"],
        "workers": raw["workers"],
        "context": raw["context"],
        "max_new": raw["max_new"],
        "reps": raw["reps"],
        "q8_trunk_bytes": q8_bytes,
        "table": table,
        "ratios": ratios,
        "token_agreement": token_agreement,
    }


def main() -> int:
    out = {
        "08b": summarize_bench(EVIDENCE / "bench-08b-raw.json", Q8_BYTES_08B),
        "27b": summarize_bench(EVIDENCE / "bench-27b-raw.json", Q8_BYTES_27B),
    }
    prof_path = EVIDENCE / "profile-27b-comparison.json"
    if prof_path.exists():
        out["profile_27b"] = json.loads(prof_path.read_text())

    # Archived llama.cpp Metal numbers from R003.E (historical context ONLY)
    if R003E_SUMMARY.exists():
        r3e = json.loads(R003E_SUMMARY.read_text())
        llama_ctx = {}
        for row in r3e.get("summary", []):
            if row.get("engine") == "llamacpp-metal":
                w = row["workload"]
                llama_ctx[w] = {
                    "source": "archived R003.E (not fresh re-run)",
                    "prefill_tps_median": row["prefill_tps"]["median"],
                    "decode_tps_median": row["decode_tps"]["median"],
                    "total_ms_median": row["total_ms"]["median"],
                }
        out["archived_llamacpp_27b_context"] = llama_ctx

    (EVIDENCE / "performance-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote evidence/performance-summary.json")
    for mtag in ("08b", "27b"):
        print(f"\n=== {mtag} summary (median tok/s) ===")
        for w in ("w3_short", "card185", "long512"):
            c = out[mtag]["table"][f"{w}:fb-cpu-r002"]
            b = out[mtag]["table"][f"{w}:fb-metal-r002-b16-b1"]
            o = out[mtag]["table"][f"{w}:fb-metal-r002-b16-opt"]
            rt = out[mtag]["ratios"][w]
            print(f"  {w:9s} | prefill: CPU={c['prefill_tps']['median']:6.2f}  b1={b['prefill_tps']['median']:6.2f}  opt={o['prefill_tps']['median']:6.2f} ({rt['opt_vs_b1_prefill']:.2f}x b1, {rt['opt_vs_cpu_prefill']:.2f}x CPU)"
                  f" | decode: CPU={c['decode_tps']['median']:5.2f}  b1={b['decode_tps']['median']:5.2f}  opt={o['decode_tps']['median']:5.2f} ({rt['opt_vs_b1_decode']:.2f}x b1, {rt['opt_vs_cpu_decode']:.2f}x CPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
