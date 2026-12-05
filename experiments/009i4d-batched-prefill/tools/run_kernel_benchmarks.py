#!/usr/bin/env python3
"""Run Milestone B batched GEMM vs sequential GEMV kernel benchmarks (B=1,2,4,8,16)."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).resolve().parent / "bench-kernels-009i4d.fs"
OUT_JSON = Path(__file__).resolve().parents[1] / "kernel-benchmarks.json"
GFORTH = shutil.which("gforth-fast") or "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast"


def weight_bytes(fmt: int, m: int, k: int) -> int:
    if fmt == 8:
        return m * (k // 32) * 34
    if fmt in (1, 30):
        return m * k * 2
    return m * k * 4


def main() -> int:
    env = dict(os.environ)
    env["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{env.get('PATH', '')}"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"

    proc = subprocess.run(
        [GFORTH, str(SCRIPT)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if proc.returncode != 0 or "KBENCH_DONE" not in proc.stdout:
        raise RuntimeError(f"Kernel benchmark failed:\n{proc.stdout}\n{proc.stderr}")

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for ln in proc.stdout.splitlines():
        if not ln.startswith("KBENCH "):
            continue
        rec: dict = {}
        for kv in ln.split()[1:]:
            k, v = kv.split("=", 1)
            rec[k] = v if k == "group" else int(v)
        grouped[(rec["group"], rec["B"])].append(rec)

    summary_by_group: dict[str, list[dict]] = defaultdict(list)
    for (grp, bsz), rows in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        r0 = rows[0]
        nt = r0["ntensors"]
        m = r0["M"]
        k = r0["K"]
        fmt = r0["fmt"]
        nw = r0["workers"]
        wbytes_sweep = nt * weight_bytes(fmt, m, k)
        med_seq = int(statistics.median(r["seq_us"] for r in rows))
        med_bat = int(statistics.median(r["bat_us"] for r in rows))
        seq_us_per_tok = round(med_seq / (nt * bsz), 2)
        bat_us_per_tok = round(med_bat / (nt * bsz), 2)
        speedup = round(med_seq / med_bat, 3)
        eff_gbs = round((wbytes_sweep * bsz) / (med_bat * 1e3), 2)
        phys_gbs = round(wbytes_sweep / (med_bat * 1e3), 2)
        entry = {
            "batch_size": bsz,
            "workers": nw,
            "format_code": fmt,
            "ntensors_swept": nt,
            "M": m,
            "K": k,
            "sweep_weight_bytes": wbytes_sweep,
            "reps": len(rows),
            "median_sequential_gemv_us": med_seq,
            "median_batched_gemm_us": med_bat,
            "sequential_us_per_tensor_token": seq_us_per_tok,
            "batched_us_per_tensor_token": bat_us_per_tok,
            "speedup_vs_sequential": speedup,
            "effective_logical_weight_gbs": eff_gbs,
            "physical_dram_weight_read_gbs": phys_gbs,
            "raw_samples": rows,
        }
        summary_by_group[grp].append(entry)
        print(
            f"{grp:22s} B={bsz:2d}: seq={seq_us_per_tok:7.1f} us/tok -> "
            f"bat={bat_us_per_tok:7.1f} us/tok ({speedup:5.2f}x, eff_BW={eff_gbs:6.1f} GB/s)"
        )

    out = {
        "experiment": "009I.4D",
        "milestone": "B",
        "candidate_batch_sizes": [1, 2, 4, 8, 16],
        "groups": dict(summary_by_group),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
