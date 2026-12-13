#!/usr/bin/env python3
"""009I.6.R — summarize a MODEL_BENCH / Q27B_BENCH / SERVER_BENCH log into JSON.

Usage: python3 009i6r_analyze_bench.py <log> <out.json> [--kind model|q27b|server]
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def stats(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    med = statistics.median(s)
    return {
        "n": n,
        "values": [round(v, 3) for v in vals],
        "min": round(s[0], 3),
        "median": round(med, 3),
        "max": round(s[-1], 3),
        "mean": round(statistics.fmean(s), 3),
        "stdev": round(statistics.pstdev(s), 3) if n > 1 else 0.0,
        "cv_pct": round(100.0 * statistics.pstdev(s) / statistics.fmean(s), 3) if n > 1 and statistics.fmean(s) else 0.0,
    }


def parse_kv(line: str) -> dict:
    rec: dict = {}
    for tok in line.split()[1:]:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            rec[k] = int(v)
        except ValueError:
            try:
                rec[k] = float(v)
            except ValueError:
                rec[k] = v
    return rec


def main() -> int:
    log = Path(sys.argv[1])
    out = Path(sys.argv[2])
    kind = sys.argv[4] if len(sys.argv) > 4 and sys.argv[3] == "--kind" else "model"
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for ln in log.read_text(errors="replace").splitlines():
        if kind == "model" and ln.startswith("MODEL_BENCH "):
            r = parse_kv(ln)
            groups[(r["prompt"], r["cfg"])].append(r)
        elif kind == "q27b" and ln.startswith("Q27B_BENCH "):
            r = parse_kv(ln)
            groups[(r["prompt"], r["cfg"])].append(r)
        elif kind == "server" and ln.startswith("SERVER_BENCH "):
            r = parse_kv(ln)
            groups[(r["cfg"], r["phase"])].append(r)
    result = {"source_log": str(log), "kind": kind, "groups": []}
    base: dict[str, dict] = {}
    for (a, b), rows in groups.items():
        pf = [r["prefill_us"] / 1000.0 for r in rows]
        dc = [r["decode_us"] / 1000.0 for r in rows]
        tt = [r["ttft_us"] / 1000.0 for r in rows]
        ptoks = rows[0]["ptoks"] if "ptoks" in rows[0] else rows[0].get("new")
        dtoks = rows[0]["dtoks"] if "dtoks" in rows[0] else None
        entry = {
            "key": [a, b],
            "prompt_tokens": ptoks,
            "generated_tokens": dtoks,
            "effective_batch": rows[0].get("eff_b"),
            "prefill_ms": stats(pf),
            "decode_ms": stats(dc),
            "ttft_ms": stats(tt),
            "prefill_tok_per_s_median": round(ptoks / (statistics.median(pf) / 1000.0), 2) if ptoks else None,
            "decode_tok_per_s_median": round(dtoks / (statistics.median(dc) / 1000.0), 2) if dtoks else None,
            "bytes_differ_max": max(r.get("bytes_differ", 0) for r in rows),
        }
        if "reused" in rows[0]:
            entry["reused_tokens"] = rows[0]["reused"]
            entry["new_prompt_tokens"] = rows[0]["new"]
            entry["replayed"] = rows[0]["replayed"]
        result["groups"].append(entry)
        base.setdefault(a if kind != "server" else b, entry)
    # speedups relative to the incumbent group of the same prompt / phase
    for entry in result["groups"]:
        a, b = entry["key"]
        ref_key = a if kind != "server" else b
        ref = base.get(ref_key)
        if ref and ref is not entry:
            entry["prefill_speedup_vs_incumbent"] = round(ref["prefill_ms"]["median"] / entry["prefill_ms"]["median"], 3)
            entry["decode_speedup_vs_incumbent"] = round(ref["decode_ms"]["median"] / entry["decode_ms"]["median"], 3)
            entry["ttft_speedup_vs_incumbent"] = round(ref["ttft_ms"]["median"] / entry["ttft_ms"]["median"], 3)
    out.write_text(json.dumps(result, indent=1))
    for entry in result["groups"]:
        print(f"{entry['key']} prefill_ms median={entry['prefill_ms']['median']} "
              f"(min {entry['prefill_ms']['min']}, max {entry['prefill_ms']['max']}, cv {entry['prefill_ms']['cv_pct']}%) "
              f"tok/s={entry['prefill_tok_per_s_median']} decode_ms median={entry['decode_ms']['median']} "
              f"decode_tok/s={entry['decode_tok_per_s_median']} "
              f"speedup={entry.get('prefill_speedup_vs_incumbent')} bytes_differ={entry['bytes_differ_max']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
