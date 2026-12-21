#!/usr/bin/env python3
"""Independent recalculation of all R003.F.2 performance metrics from raw JSONs."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import statistics

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def summarize_raw(doc: dict) -> dict:
    groups = defaultdict(list)
    for r in doc["runs"]:
        groups[(r["workload"], r["engine"])].append(r)

    table = {}
    token_agreement = {}
    wls = sorted({r["workload"] for r in doc["runs"]})
    for wl in wls:
        ids_by_eng = {}
        for (w, eng), rows in sorted(groups.items()):
            if w != wl:
                continue
            ptps, dtps, ttft, total, load_ms, gpu_exec, gpu_wait, gpu_sub, cmds, rss, fp = (
                [], [], [], [], [], [], [], [], [], [], []
            )
            eff_bs = set()
            for r in rows:
                m = r["measured"]
                np_tok = m["prompt_tokens"]
                pt = m["prefill_us"]
                dt = m["decode_us"]
                ds = m["decode_steps"]
                ptps.append(np_tok / (pt / 1e6) if pt > 0 else 0.0)
                dtps.append(ds / (dt / 1e6) if dt > 0 else 0.0)
                ttft.append(m["ttft_us"] / 1e3)
                total.append(m["total_us"] / 1e3)
                load_ms.append(r["meta"].get("load_us", 0) / 1e3)
                gpu_exec.append(m.get("gpu_exec_us", 0) / 1e3)
                gpu_wait.append(m.get("gpu_wait_us", 0) / 1e3)
                gpu_sub.append(m.get("gpu_sub_us", 0) / 1e3)
                cmds.append(m.get("gpu_cmds", 0))
                rss.append(r.get("peak_rss_bytes", 0) / 1024**2)
                fp.append(r.get("peak_footprint_bytes", 0) / 1024**2)
                eff_bs.add(m.get("eff_batch"))
                ids_by_eng.setdefault(eng, []).append(m.get("ids", []))
            table[f"{wl}:{eng}"] = {
                "workload": wl,
                "engine": eng,
                "prompt_tokens": rows[0]["measured"]["prompt_tokens"],
                "n_gen": rows[0]["measured"]["n_gen"],
                "decode_steps": rows[0]["measured"]["decode_steps"],
                "eff_batch": sorted(eff_bs),
                "prefill_tps": stats(ptps),
                "decode_tps": stats(dtps),
                "ttft_ms": stats(ttft),
                "total_ms": stats(total),
                "load_ms": stats(load_ms),
                "gpu_exec_ms": stats(gpu_exec),
                "gpu_wait_ms": stats(gpu_wait),
                "gpu_sub_ms": stats(gpu_sub),
                "gpu_cmds": stats(cmds),
                "cpu_peak_rss_mib": stats(rss),
                "peak_footprint_mib": stats(fp),
                "orbstack_cpu_pct": [r.get("orbstack_cpu_pct_pre") for r in rows],
            }
        # Verify 100% identical generated tokens across all engines & reps
        all_seqs = [seq for seqs in ids_by_eng.values() for seq in seqs]
        token_agreement[wl] = {
            "all_identical": len({tuple(s) for s in all_seqs}) == 1,
            "n_runs": len(all_seqs),
            "tokens_generated": len(all_seqs[0]) if all_seqs else 0,
        }

    # Ratios vs CPU and vs opt_f1
    ratios = {}
    for wl in wls:
        cpu = table.get(f"{wl}:fb-cpu-r002")
        f1 = table.get(f"{wl}:fb-metal-r002-b16-f1")
        for eng in ["fb-metal-r002-b16-opt", "fb-metal-r002-b32-opt"]:
            cur = table.get(f"{wl}:{eng}")
            if not cur:
                continue
            r = {}
            if cpu and cpu["prefill_tps"]["median"] > 0:
                r["prefill_vs_cpu"] = round(cur["prefill_tps"]["median"] / cpu["prefill_tps"]["median"], 2)
                r["decode_vs_cpu"] = round(cur["decode_tps"]["median"] / cpu["decode_tps"]["median"], 2)
            if f1 and f1["prefill_tps"]["median"] > 0:
                r["prefill_vs_opt_f1"] = round(cur["prefill_tps"]["median"] / f1["prefill_tps"]["median"], 2)
                r["decode_vs_opt_f1"] = round(cur["decode_tps"]["median"] / f1["decode_tps"]["median"], 2)
            ratios[f"{wl}:{eng}"] = r

    return {
        "context": doc.get("context"),
        "max_new": doc.get("max_new"),
        "reps": doc.get("reps"),
        "table": table,
        "ratios": ratios,
        "token_agreement": token_agreement,
        "host_before_load": doc.get("host_before", {}).get("loadavg"),
        "host_after_load": doc.get("host_after", {}).get("loadavg"),
        "orbstack_before_pct": doc.get("host_before", {}).get("orbstack_cpu_pct"),
        "orbstack_after_pct": doc.get("host_after", {}).get("orbstack_cpu_pct"),
    }


def main() -> int:
    out = {}
    for key, fname in [
        ("08b", "bench-08b-raw.json"),
        ("27b", "bench-27b-raw.json"),
        ("27b_long", "bench-27b-long-raw.json"),
    ]:
        p = EVIDENCE / fname
        if p.exists():
            out[key] = summarize_raw(json.loads(p.read_text()))

    inc_p = EVIDENCE / "bench-27b-incremental.json"
    if inc_p.exists():
        inc = json.loads(inc_p.read_text())
        rows = []
        for r in inc["runs"]:
            t2 = r["turn2"]
            np2 = t2["new_prompt_tokens"]
            rows.append({
                "engine": r["engine"],
                "reused_tokens": t2["reused_tokens"],
                "new_prompt_tokens": np2,
                "reason": t2["reason"],
                "t2_ttft_ms": round(t2["ttft_us"] / 1e3, 1),
                "t2_new_prefill_tps": round(np2 / (t2["prefill_us"] / 1e6), 2) if t2["prefill_us"] > 0 else 0.0,
                "t2_decode_tps": round(t2["decode_steps"] / (t2["decode_us"] / 1e6), 2) if t2["decode_us"] > 0 else 0.0,
                "t2_ids": t2["ids"],
            })
        out["27b_incremental"] = {
            "all_t2_identical": len({tuple(x["t2_ids"]) for x in rows}) == 1,
            "runs": rows,
        }

    prof_p = EVIDENCE / "profile-27b-comparison.json"
    if prof_p.exists():
        out["profile_27b"] = json.loads(prof_p.read_text())

    mem_p = EVIDENCE / "memory-ownership.json"
    if mem_p.exists():
        out["memory_ownership"] = json.loads(mem_p.read_text())

    (EVIDENCE / "performance-summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Wrote evidence/performance-summary.json")
    for k in ("08b", "27b", "27b_long"):
        if k in out:
            print(f"\n=== {k} (token_agreement={ {w: v['all_identical'] for w, v in out[k]['token_agreement'].items()} }) ===")
            for row_k, row in sorted(out[k]["table"].items()):
                print(f"  {row_k:34s}: prefill={row['prefill_tps']['median']:6.2f} [{row['prefill_tps']['min']:.2f}-{row['prefill_tps']['max']:.2f}]  "
                      f"decode={row['decode_tps']['median']:5.2f} [{row['decode_tps']['min']:.2f}-{row['decode_tps']['max']:.2f}]  "
                      f"gpu_exec={row['gpu_exec_ms']['median']:6.1f}ms  cmds={int(row['gpu_cmds']['median'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
