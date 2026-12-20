#!/usr/bin/env python3
"""R003.F.1 Milestone 1 — Build Metal bridge and run real-tensor Q8_0 kernel benchmark."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f1"
PID_DIR = TMP / "pids"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def host_snapshot() -> dict:
    snap = {}
    for k, cmd in [
        ("date_utc", ["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]),
        ("swap", ["sysctl", "vm.swapusage"]),
        ("pressure", ["memory_pressure", "-Q"]),
        ("loadavg", ["sysctl", "vm.loadavg"]),
    ]:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        snap[k] = p.stdout.strip()
    p = subprocess.run(["ps", "-axo", "pid,rss,comm,args"], capture_output=True, text=True, timeout=15)
    snap["services"] = [
        ln for ln in p.stdout.splitlines()
        if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth-fast", "mlx"))
    ]
    return snap


def parse_kv(line: str, prefix: str) -> dict:
    d = {}
    for tok in line[len(prefix):].strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                d[k] = int(v)
            except ValueError:
                try:
                    d[k] = float(v)
                except ValueError:
                    d[k] = v
    return d


def run_tag(tag: str, model: str, reps: int, warmup: int) -> tuple[list[dict], list[dict], list[dict], list[dict], str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "KB_MODEL": model,
        "KB_TAG": tag,
        "KB_REPS": str(reps),
        "KB_WARMUP": str(warmup),
    })
    cmd = [GFORTH, str(EXP / "forth/kernel-bench.fs")]
    code, out = bench_pids.run_recorded(
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=600, task=f"r003f1-kb-{tag}",
    )
    (EVIDENCE / f"kernel-bench-{tag}.log").write_text(out)
    if code != 0:
        print(out[-2000:], file=sys.stderr)
        raise RuntimeError(f"kernel-bench {tag} failed with rc={code}")
    kb_rows, cpu_rows, cmp_rows, pipes = [], [], [], []
    for ln in out.splitlines():
        if ln.startswith("KBROW "):
            kb_rows.append(parse_kv(ln, "KBROW "))
        elif ln.startswith("CPUROW "):
            cpu_rows.append(parse_kv(ln, "CPUROW "))
        elif ln.startswith("KBCMP "):
            cmp_rows.append(parse_kv(ln, "KBCMP "))
        elif ln.startswith("KB_PIPE "):
            pipes.append(parse_kv(ln, "KB_PIPE "))
    return kb_rows, cpu_rows, cmp_rows, pipes, out


def summarize(kb_rows: list[dict], cpu_rows: list[dict], cmp_rows: list[dict]) -> dict:
    from collections import defaultdict
    gpu_groups = defaultdict(list)
    for r in kb_rows:
        gpu_groups[(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["kern"], r["tx"])].append(r)
    cpu_groups = defaultdict(list)
    for r in cpu_rows:
        cpu_groups[(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["nw"])].append(r)
    cmp_map = {}
    for r in cmp_rows:
        cmp_map[(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["kern"], r["tx"])] = r

    gpu_summary = []
    for key, rows in sorted(gpu_groups.items()):
        tag, tensor, M, K, B, kern, tx = key
        w_bytes = M * (K // 32) * 34
        x_bytes = B * (K // 32) * 34
        y_bytes = B * M * 4
        gpu_ns = statistics.median(r["gpu_ns"] for r in rows)
        gpu_s = gpu_ns / 1e9 if gpu_ns > 0 else 1e-12
        wait_ns = statistics.median(r["wait_ns"] for r in rows)
        sub_ns = statistics.median(r["enc_ns"] + r["com_ns"] for r in rows)
        cmd_ns = statistics.median(r["cmd_ns"] for r in rows)
        e2e_us = statistics.median(r["e2e_us"] for r in rows)
        cmp_r = cmp_map.get(key, {})
        gpu_summary.append({
            "tag": tag, "tensor": tensor, "M": M, "K": K, "B": B, "kern": kern, "tx": tx,
            "n_reps": len(rows),
            "weight_bytes": w_bytes,
            "total_bytes": w_bytes + x_bytes + y_bytes,
            "gpu_us_median": round(gpu_ns / 1e3, 3),
            "gpu_us_min": round(min(r["gpu_ns"] for r in rows) / 1e3, 3),
            "gpu_us_max": round(max(r["gpu_ns"] for r in rows) / 1e3, 3),
            "weight_gbps": round((w_bytes / 1e9) / gpu_s, 2),
            "total_gbps": round(((w_bytes + x_bytes + y_bytes) / 1e9) / gpu_s, 2),
            "sub_us_median": round(sub_ns / 1e3, 3),
            "wait_us_median": round(wait_ns / 1e3, 3),
            "cmd_us_median": round(cmd_ns / 1e3, 3),
            "e2e_us_median": round(e2e_us, 3),
            "byte_eq": cmp_r.get("byte_eq"),
            "mismatches": cmp_r.get("mism"),
            "nonfinite": cmp_r.get("nonfin"),
            "max_abs": cmp_r.get("max_abs"),
            "max_rel": cmp_r.get("max_rel"),
        })

    cpu_summary = []
    for key, rows in sorted(cpu_groups.items()):
        tag, tensor, M, K, B, nw = key
        w_bytes = M * (K // 32) * 34
        e2e_us = statistics.median(r["e2e_us"] for r in rows)
        cpu_summary.append({
            "tag": tag, "tensor": tensor, "M": M, "K": K, "B": B, "nw": nw,
            "n_reps": len(rows),
            "e2e_us_median": round(e2e_us, 3),
            "weight_gbps": round((w_bytes / 1e9) / (e2e_us / 1e6), 2) if e2e_us > 0 else 0.0,
        })
    return {"gpu": gpu_summary, "cpu": cpu_summary}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    before = host_snapshot()

    all_kb, all_cpu, all_cmp, all_pipes = [], [], [], []
    for tag, model, reps, warmup in [
        ("27b", MODEL_27B, 11, 3),
        ("08b", MODEL_08B, 21, 5),
    ]:
        print(f"Running real-tensor kernel bench: {tag} ...", flush=True)
        kb, cpu, cmp_r, pipes, _ = run_tag(tag, model, reps, warmup)
        all_kb.extend(kb)
        all_cpu.extend(cpu)
        all_cmp.extend(cmp_r)
        all_pipes.append({"tag": tag, "pipelines": pipes})

    after = host_snapshot()
    raw = {
        "host_before": before,
        "host_after": after,
        "pipelines": all_pipes,
        "kb_rows": all_kb,
        "cpu_rows": all_cpu,
        "cmp_rows": all_cmp,
    }
    (EVIDENCE / "kernel-bench-raw.json").write_text(json.dumps(raw, indent=2) + "\n")
    summary = summarize(all_kb, all_cpu, all_cmp)
    (EVIDENCE / "kernel-bench-summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Print compact highlights for 27B B=1 and B=16
    print("\n=== 27B B=1 highlights (median GPU exec us | weight GB/s | byte_eq) ===")
    tensors = []
    for g in summary["gpu"]:
        if g["tag"] == "27b" and g["B"] == 1 and g["tensor"] not in tensors:
            tensors.append(g["tensor"])
    for t in tensors:
        rows = [g for g in summary["gpu"] if g["tag"] == "27b" and g["B"] == 1 and g["tensor"] == t]
        c_rows = [c for c in summary["cpu"] if c["tag"] == "27b" and c["B"] == 1 and c["tensor"] == t]
        M, K = rows[0]["M"], rows[0]["K"]
        print(f"\n  {t} (M={M}, K={K}, {rows[0]['weight_bytes']/1e6:.2f} MB):")
        for c in c_rows:
            print(f"    CPU nw={c['nw']:2d}: {c['e2e_us_median']:9.1f} us  ({c['weight_gbps']:6.1f} GB/s)")
        # Show best tx per kernel
        kerns = []
        for r in rows:
            if r["kern"] not in kerns:
                kerns.append(r["kern"])
        for k in kerns:
            kr = min([r for r in rows if r["kern"] == k], key=lambda x: x["gpu_us_median"])
            print(f"    {k:13s} tx={kr['tx']:3d}: gpu={kr['gpu_us_median']:8.1f} us  wait={kr['wait_us_median']:8.1f} us  "
                  f"({kr['weight_gbps']:6.1f} GB/s)  eq={kr['byte_eq']}  mism={kr['mismatches']}  max_rel={kr['max_rel']}")

    print("\n=== 27B B=16 highlights ===")
    t16 = []
    for g in summary["gpu"]:
        if g["tag"] == "27b" and g["B"] == 16 and g["tensor"] not in t16:
            t16.append(g["tensor"])
    for t in t16:
        rows = [g for g in summary["gpu"] if g["tag"] == "27b" and g["B"] == 16 and g["tensor"] == t]
        M, K = rows[0]["M"], rows[0]["K"]
        print(f"\n  {t} (M={M}, K={K}, B=16):")
        kerns = []
        for r in rows:
            if r["kern"] not in kerns:
                kerns.append(r["kern"])
        for k in kerns:
            kr = min([r for r in rows if r["kern"] == k], key=lambda x: x["gpu_us_median"])
            print(f"    {k:13s} tx={kr['tx']:3d}: gpu={kr['gpu_us_median']:8.1f} us  wait={kr['wait_us_median']:8.1f} us  "
                  f"({kr['weight_gbps']:6.1f} GB/s)  eq={kr['byte_eq']}  mism={kr['mismatches']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
