#!/usr/bin/env python3
"""R003.G.1 — Record reproducible host conditions for performance measurements.

Captures available physical memory, memory pressure and swap, CPU load, observed
GPU driver activity/utilization fields (non-privileged ioreg), AC/battery power
source and mode, thermal warning state, and relevant background workload.
Never modifies system settings and never terminates any process.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def run(cmd: list[str], timeout: float = 15.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # pragma: no cover - defensive
        return f"ERROR: {e}"


def vm_stat() -> dict:
    out = run(["vm_stat"])
    vals = {}
    for ln in out.splitlines():
        m = re.match(r'"?([^:"]+)"?:\s+(\d+)', ln.strip())
        if m:
            vals[m.group(1).strip()] = int(m.group(2))
    page_size = 16384
    m = re.search(r"page size of (\d+)", out)
    if m:
        page_size = int(m.group(1))
    return {"page_size": page_size, "raw": out, "pages": vals}


def swap_info() -> dict:
    out = run(["sysctl", "vm.swapusage"])
    m = re.search(r"total = ([0-9.]+)M\s+used = ([0-9.]+)M\s+free = ([0-9.]+)M", out)
    d = {"raw": out}
    if m:
        d.update(total_mib=float(m.group(1)), used_mib=float(m.group(2)), free_mib=float(m.group(3)))
    return d


def memory_pressure() -> dict:
    out = run(["memory_pressure", "-Q"])
    m = re.search(r"System-wide memory free percentage:\s*(\d+)%", out)
    return {"raw": out, "free_percentage": int(m.group(1)) if m else None}


def loadavg() -> dict:
    out = run(["sysctl", "-n", "vm.loadavg"])
    nums = [float(x) for x in re.findall(r"[0-9]+\.[0-9]+", out)]
    return {"raw": out, "load1": nums[0] if len(nums) > 0 else None,
            "load5": nums[1] if len(nums) > 1 else None,
            "load15": nums[2] if len(nums) > 2 else None}


def power_and_thermal() -> dict:
    return {
        "battery": run(["pmset", "-g", "batt"]),
        "pmset_g": run(["pmset", "-g"]),
        "thermal": run(["pmset", "-g", "therm"]),
    }


def gpu_activity() -> dict:
    out = run(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"], timeout=20)
    perf = {}
    for key in ("Device Utilization %", "Renderer Utilization %", "Tiler Utilization %",
                "In use system memory", "Alloc system memory", "Alloc system memory"):
        m = re.search(r'"%s"\s*=\s*(\d+)' % re.escape(key), out)
        if m:
            perf[key] = int(m.group(1))
    core = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
    power_state = re.search(r'"CurrentPowerState"\s*=\s*(\d+)', out)
    return {"performance_statistics": perf,
            "gpu_core_count": int(core.group(1)) if core else None,
            "current_power_state": int(power_state.group(1)) if power_state else None,
            "note": "Non-privileged AGXAccelerator snapshot; utilization fields are coarse driver counters, not a per-kernel profiler."}


def busy_processes(cpu_threshold: float = 5.0) -> list[dict]:
    out = run(["ps", "-axo", "pid,pcpu,rss,state,comm"])
    rows = []
    for ln in out.splitlines()[1:]:
        parts = ln.split(None, 4)
        if len(parts) < 5:
            continue
        pid, cpu, rss, state, comm = parts
        try:
            cpuf = float(cpu)
            rssi = int(rss)
        except ValueError:
            continue
        keep = cpuf >= cpu_threshold or any(t in comm for t in
                ("llama-server", "llama-cli", "ollama", "mlx", "gforth", "forthbrain"))
        if keep:
            rows.append({"pid": int(pid), "cpu_pct": cpuf, "rss_kb": rssi,
                         "state": state, "comm": comm})
    rows.sort(key=lambda r: (r["cpu_pct"], r["rss_kb"]), reverse=True)
    return rows[:25]


def hardware_info() -> dict:
    return {
        "uname": run(["uname", "-a"]),
        "sw_vers": run(["sw_vers"]),
        "cpu_ncpu": run(["sysctl", "-n", "hw.ncpu"]),
        "hw_memsize_bytes": int(run(["sysctl", "-n", "hw.memsize"]) or 0),
        "machine": run(["sysctl", "-n", "hw.machine"]),
        "model": run(["sysctl", "-n", "hw.model"]),
    }


def snapshot() -> dict:
    vm = vm_stat()
    total_bytes = int(run(["sysctl", "-n", "hw.memsize"]) or 0)
    ps = vm["page_size"]
    free_pages = vm["pages"].get("Pages free", 0)
    inactive = vm["pages"].get("Pages inactive", 0)
    speculative = vm["pages"].get("Pages speculative", 0)
    return {
        "date_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "memory": {
            "total_bytes": total_bytes,
            "page_size": ps,
            "pages_free": free_pages,
            "pages_inactive": inactive,
            "pages_speculative": speculative,
            "available_bytes_est": (free_pages + inactive + speculative) * ps,
            "vm_stat_raw": vm["raw"],
        },
        "memory_pressure": memory_pressure(),
        "swap": swap_info(),
        "loadavg": loadavg(),
        "power_thermal": power_and_thermal(),
        "gpu_activity": gpu_activity(),
        "busy_processes": busy_processes(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="write JSON to this path")
    ap.add_argument("--hardware", action="store_true")
    ap.add_argument("--print", dest="do_print", action="store_true")
    a = ap.parse_args()
    doc = snapshot()
    if a.hardware:
        doc["hardware"] = hardware_info()
    text = json.dumps(doc, indent=2) + "\n"
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    if a.do_print or not a.out:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
