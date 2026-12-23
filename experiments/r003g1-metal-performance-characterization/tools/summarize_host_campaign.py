#!/usr/bin/env python3
"""R003.G.1 — Summarize host conditions recorded across benchmark runs."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def summarize(tag):
    p = EV / f"bench-{tag}-raw.json"
    if not p.exists():
        return None
    raw = json.loads(p.read_text())
    snaps = []
    for r in raw.get("runs", []):
        for key in ("host_pre", "host_post"):
            s = r.get(key)
            if s:
                snaps.append((r["engine"], r["workload"], r["rep"], key, s))
    if not snaps:
        return None
    def vals(fn):
        return [fn(s) for _, _, _, _, s in snaps if fn(s) is not None]
    mem = vals(lambda s: s.get("memory_available_bytes_est"))
    press = vals(lambda s: s.get("memory_pressure_free_pct"))
    swap_used = vals(lambda s: (s.get("swap") or {}).get("used_mib"))
    swap_total = vals(lambda s: (s.get("swap") or {}).get("total_mib"))
    load1 = vals(lambda s: (s.get("loadavg") or {}).get("load1"))
    procs = {}
    for _, _, _, _, s in snaps:
        for b in s.get("busy_processes", []):
            k = b.get("comm", "")
            procs[k] = max(procs.get(k, 0), b.get("rss_kb", 0))
    def stat(v):
        if not v:
            return None
        return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}
    return {
        "model": tag,
        "snapshot_count": len(snaps),
        "available_memory_bytes": stat(mem),
        "memory_pressure_free_pct": stat(press),
        "swap_used_mib": stat(swap_used),
        "swap_total_mib": stat(swap_total),
        "load1": stat(load1),
        "busy_process_max_rss_kb": procs,
        "host_before": raw.get("host_before"),
        "host_after": raw.get("host_after"),
    }


def main() -> int:
    doc = {tag: summarize(tag) for tag in ("27b", "08b")}
    (EV / "host-campaign-summary.json").write_text(json.dumps(doc, indent=2) + "\n")
    print("wrote host-campaign-summary.json")
    for tag, d in doc.items():
        if d:
            print(tag, "availGB", d["available_memory_bytes"], "pressure", d["memory_pressure_free_pct"],
                  "swapUsed", d["swap_used_mib"], "load1", d["load1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
