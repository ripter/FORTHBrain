#!/usr/bin/env python3
"""R003.F.3B Milestone 7 — Independent recalculation of all benchmark summaries from raw logs."""
from __future__ import annotations
import json
import re
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"


def parse_kv(text: str, prefix: str) -> dict:
    for ln in text.splitlines():
        idx = ln.find(prefix)
        if idx >= 0:
            out = {}
            for tok in ln[idx + len(prefix):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k == "ids":
                    out[k] = [int(x) for x in v.split(",") if x]
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        out[k] = v
            return out
    return {}


def parse_rss_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+maximum resident set size", text)
    return int(m.group(1)) if m else 0


def parse_footprint_bytes(text: str) -> int:
    m = re.search(r"(\d+)\s+peak memory footprint", text)
    return int(m.group(1)) if m else 0


def stats_obj(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "median": round(float(statistics.median(vals)), 3),
        "min": round(float(min(vals)), 3),
        "max": round(float(max(vals)), 3),
    }


def summarize_raw_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    runs = doc.get("runs", [])
    by_key: dict[tuple[str, str], list[dict]] = {}
    ref_ids: dict[tuple[str, str], list[int]] = {}
    re_parsed_runs = []
    for r in runs:
        log_p = EVIDENCE / r["log_file"]
        raw_txt = log_p.read_text(errors="replace") if log_p.exists() else ""
        meta = parse_kv(raw_txt, "META ") if raw_txt else r.get("meta", {})
        meas = parse_kv(raw_txt, "MEASURED ") if raw_txt else r.get("measured", {})
        rss = parse_rss_bytes(raw_txt) if raw_txt else r.get("peak_rss_bytes", 0)
        fp = parse_footprint_bytes(raw_txt)
        pf_tps = (meas["prompt_n"] / (meas["prefill_us"] / 1e6)) if meas.get("prefill_us", 0) > 0 else 0.0
        dc_tps = (meas["decode_steps"] / (meas["decode_us"] / 1e6)) if meas.get("decode_us", 0) > 0 else 0.0
        rec = {
            "model": r["model"],
            "engine": r["engine"],
            "workload": r["workload"],
            "rep": r["rep"],
            "exit_code": r["exit_code"],
            "process_wall_s": r.get("process_wall_s"),
            "peak_rss_bytes": rss,
            "peak_footprint_bytes": fp,
            "orbstack_cpu_pct_pre": r.get("orbstack_cpu_pct_pre"),
            "loadavg_pre": r.get("loadavg_pre"),
            "log_file": r["log_file"],
            "meta": meta,
            "measured": meas,
            "prefill_tps": round(pf_tps, 3),
            "decode_tps": round(dc_tps, 3),
            "ok": (r["exit_code"] == 0 and bool(meas)),
        }
        re_parsed_runs.append(rec)
        by_key.setdefault((rec["workload"], rec["engine"]), []).append(rec)
        if rec["engine"] == "fb-cpu-r002" and rec["workload"] not in {k[1] for k in ref_ids} and meas.get("ids"):
            ref_ids[(rec["model"], rec["workload"])] = meas["ids"]

    table = {}
    for (wl, en), rs in sorted(by_key.items()):
        ok_rs = [x for x in rs if x["ok"]]
        if not ok_rs:
            table[f"{wl}:{en}"] = {"workload": wl, "engine": en, "ok_n": 0, "total_n": len(rs)}
            continue
        m0 = ok_rs[0]["measured"]
        ref = ref_ids.get((ok_rs[0]["model"], wl), [])
        token_exact = all(x["measured"].get("ids") == ref for x in ok_rs) if ref else None
        table[f"{wl}:{en}"] = {
            "workload": wl,
            "engine": en,
            "prompt_tokens": m0.get("prompt_n"),
            "n_gen": m0.get("gen_n"),
            "decode_steps": m0.get("decode_steps"),
            "eff_batch": sorted({x["measured"].get("eff_b") for x in ok_rs}),
            "prefill_tps": stats_obj([x["prefill_tps"] for x in ok_rs]),
            "decode_tps": stats_obj([x["decode_tps"] for x in ok_rs]),
            "ttft_ms": stats_obj([x["measured"].get("ttft_us", 0) / 1000.0 for x in ok_rs]),
            "total_ms": stats_obj([x["measured"].get("total_us", 0) / 1000.0 for x in ok_rs]),
            "load_ms": stats_obj([x["meta"].get("load_us", 0) / 1000.0 for x in ok_rs]),
            "gpu_exec_ms": stats_obj([x["measured"].get("gpu_exec_us", 0) / 1000.0 for x in ok_rs]),
            "gpu_wait_ms": stats_obj([x["measured"].get("gpu_wait_us", 0) / 1000.0 for x in ok_rs]),
            "gpu_submit_ms": stats_obj([x["measured"].get("gpu_submit_us", 0) / 1000.0 for x in ok_rs]),
            "bf16_gpu_calls": m0.get("bf16_gpu_calls", 0),
            "bf16_gemv": m0.get("bf16_gemv", 0),
            "bf16_gemm": m0.get("bf16_gemm", 0),
            "bf16_cpu_calls": m0.get("bf16_cpu_calls", 0),
            "bf16_exec_ms": stats_obj([x["measured"].get("bf16_exec_us", 0) / 1000.0 for x in ok_rs]),
            "cmd_bufs": m0.get("cmd_bufs", 0),
            "sync_waits": m0.get("sync_waits", 0),
            "dispatches": m0.get("dispatches", 0),
            "grouped_cmds": m0.get("grouped_cmds", 0),
            "peak_rss_mib": stats_obj([x["peak_rss_bytes"] / (1024 * 1024) for x in ok_rs]),
            "peak_footprint_mib": stats_obj([x["peak_footprint_bytes"] / (1024 * 1024) for x in ok_rs]),
            "mapped_bytes": m0.get("mapped_bytes", ok_rs[0]["meta"].get("mapped_b", 0)),
            "copied_bytes": ok_rs[0]["meta"].get("copied_b", 0),
            "token_exact_vs_cpu": token_exact,
        }
    return {
        "host_before": doc.get("host_before"),
        "host_after": doc.get("host_after"),
        "table": table,
        "runs": re_parsed_runs,
    }


def main() -> int:
    out: dict = {}
    for key, fname in [
        ("27b", "bench-27b-raw.json"),
        ("27b_long", "bench-27b-long-raw.json"),
        ("08b", "bench-08b-raw.json"),
    ]:
        s = summarize_raw_json(EVIDENCE / fname)
        if s is not None:
            # Drop verbose runs list from summary; keep clean table + host snapshots
            out[key] = {
                "host_before": s["host_before"],
                "host_after": s["host_after"],
                "table": s["table"],
            }

    # Include incremental and llama.cpp summaries if present
    inc_p = EVIDENCE / "bench-27b-incremental.json"
    if inc_p.exists():
        out["27b_incremental"] = json.loads(inc_p.read_text())

    ll_p = EVIDENCE / "llamacpp-comparison-summary.json"
    if ll_p.exists():
        out["llamacpp"] = json.loads(ll_p.read_text())

    # Include historical R003.E / F.1 / F.2 snapshots (explicitly labeled historical)
    out["historical_reference"] = {
        "note": "Previously reported measurements from separate campaigns (incl. contended OrbStack runs & single-rep snapshots). Not directly comparable to fresh R003.F.3B runs without noting host state.",
        "r003e_initial_metal": {"prefill_tps": 10.25, "decode_tps": 3.86},
        "r003f1_opt_metal": {"prefill_tps": 10.98, "decode_tps": 5.05},
        "r003f2_tiled_metal": {"prefill_tps": 21.30, "decode_tps": 4.97},
        "r003f2_native_cpu": {"prefill_tps": 19.79, "decode_tps": 3.93},
        "historical_llamacpp_metal": {"prefill_tps": 110.38, "decode_tps": 11.00},
    }

    # Recalculate speedup vs fb-cpu-r002 and vs fb-metal-f2-b32 for 27B
    if "27b" in out:
        t = out["27b"]["table"]
        speedups = {}
        for wl in ("w3_short", "card185", "long512"):
            cpu = t.get(f"{wl}:fb-cpu-r002", {})
            f2 = t.get(f"{wl}:fb-metal-f2-b32", {})
            auto = t.get(f"{wl}:fb-metal-bf16-auto-b32", {})
            if not (cpu.get("prefill_tps") and f2.get("prefill_tps") and auto.get("prefill_tps")):
                continue
            speedups[wl] = {
                "auto_vs_f2_prefill_ratio": round(auto["prefill_tps"]["median"] / f2["prefill_tps"]["median"], 4),
                "auto_vs_f2_decode_ratio": round(auto["decode_tps"]["median"] / f2["decode_tps"]["median"], 4),
                "auto_vs_cpu_prefill_ratio": round(auto["prefill_tps"]["median"] / cpu["prefill_tps"]["median"], 4),
                "auto_vs_cpu_decode_ratio": round(auto["decode_tps"]["median"] / cpu["decode_tps"]["median"], 4),
            }
        out["27b_speedups"] = speedups

    dest = EVIDENCE / "performance-summary.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
