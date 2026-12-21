#!/usr/bin/env python3
"""R003.F.2 Milestone 1 — Real-tensor Tiled Q8_0 Prefill GEMM Microbenchmark."""
from __future__ import annotations
from collections import defaultdict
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
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"

GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

# Actual trunk projection counts in Qwen3.8-27B (448 Q8_0 projections total).
TRUNK_COUNTS_27B = {
    "blk.0.ffn_gate.weight": 128,   # 64 ffn_gate + 64 ffn_up (both 17408x5120)
    "blk.0.ffn_down.weight": 64,    # 64 ffn_down (5120x17408)
    "blk.0.attn_qkv.weight": 48,    # 48 linear attn_qkv (10240x5120)
    "blk.0.attn_gate.weight": 48,   # 48 linear attn_gate (6144x5120)
    "blk.0.ssm_out.weight": 64,     # 48 ssm_out + 16 attn_output (both 5120x6144)
    "blk.0.ssm_alpha.weight": 96,   # 48 ssm_alpha + 48 ssm_beta (both 48x5120)
}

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
    try:
        p = subprocess.run(["ps", "-axo", "pid,pcpu,rss,comm,args"], capture_output=True, text=True, timeout=15)
        if p.returncode == 0:
            snap["services"] = [
                ln for ln in p.stdout.splitlines()
                if any(t in ln for t in ("llama-server", "acestep", "ollama", "gforth-fast", "mlx", "OrbStack"))
            ]
        else:
            snap["services_error"] = p.stderr.strip()
    except Exception as e:
        snap["services_error"] = str(e)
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


def run_tag(tag: str, model: str, reps: int, warmup: int) -> tuple[list[dict], list[dict], list[dict], list[dict], list[str]]:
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
        cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=900, task=f"r003f2-kb-{tag}",
    )
    (EVIDENCE / f"kernel-bench-{tag}.log").write_text(out)
    if code != 0:
        print(out[-3000:], file=sys.stderr)
        raise RuntimeError(f"kernel-bench {tag} failed with rc={code}")
    kb_rows, cpu_rows, cmp_rows, pipes, fails = [], [], [], [], []
    for ln in out.splitlines():
        if ln.startswith("KBROW "):
            kb_rows.append(parse_kv(ln, "KBROW "))
        elif ln.startswith("CPUROW "):
            cpu_rows.append(parse_kv(ln, "CPUROW "))
        elif ln.startswith("KBCMP "):
            cmp_rows.append(parse_kv(ln, "KBCMP "))
        elif ln.startswith("KB_PIPE "):
            pipes.append(parse_kv(ln, "KB_PIPE "))
        elif ln.startswith("KB_PIPE_FAIL "):
            fails.append(ln)
    return kb_rows, cpu_rows, cmp_rows, pipes, fails


def summarize(kb_rows: list[dict], cpu_rows: list[dict], cmp_rows: list[dict]) -> dict:
    gpu_groups = defaultdict(list)
    for r in kb_rows:
        gpu_groups[(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["kern"], r["tx"])].append(r)
    cpu_groups = defaultdict(list)
    for r in cpu_rows:
        cpu_groups[(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["nw"])].append(r)
    cmp_map = {(r["tag"], r["tensor"], r["M"], r["K"], r["B"], r["kern"], r["tx"]): r for r in cmp_rows}

    # Gather B=1 f2_s32_r1 reference for weight-reuse speedup ratio
    b1_ref_us = {}
    for (tag, tensor, M, K, B, kern, tx), rows in gpu_groups.items():
        if tag == "27b" and B == 1 and kern == "f2_s32_r1":
            b1_ref_us[tensor] = statistics.median(r["gpu_ns"] for r in rows) / 1e3

    gpu_summary = []
    for key, rows in sorted(gpu_groups.items()):
        tag, tensor, M, K, B, kern, tx = key
        w_bytes = M * (K // 32) * 34
        x_bytes = B * (K // 32) * 34
        y_bytes = B * M * 4
        flops = 2.0 * M * K * B
        gpu_ns = statistics.median(r["gpu_ns"] for r in rows)
        gpu_us = gpu_ns / 1e3
        gpu_s = gpu_ns / 1e9 if gpu_ns > 0 else 1e-12
        wait_ns = statistics.median(r["wait_ns"] for r in rows)
        sub_ns = statistics.median(r["enc_ns"] + r["com_ns"] for r in rows)
        cmd_ns = statistics.median(r["cmd_ns"] for r in rows)
        e2e_us = statistics.median(r["e2e_us"] for r in rows)
        cmp_r = cmp_map.get(key, {})
        ref1 = b1_ref_us.get(tensor)
        gpu_us_per_tok = gpu_us / B
        gpu_summary.append({
            "tag": tag, "tensor": tensor, "M": M, "K": K, "B": B, "kern": kern, "tx": tx,
            "n_reps": len(rows),
            "weight_bytes": w_bytes,
            "x_bytes": x_bytes,
            "y_bytes": y_bytes,
            "gpu_us_median": round(gpu_us, 3),
            "gpu_us_min": round(min(r["gpu_ns"] for r in rows) / 1e3, 3),
            "gpu_us_max": round(max(r["gpu_ns"] for r in rows) / 1e3, 3),
            "gpu_us_per_tok": round(gpu_us_per_tok, 3),
            "logical_weight_single_pass_gbps": round((w_bytes / 1e9) / gpu_s, 2),
            "effective_io_gbps": round(((w_bytes + x_bytes + y_bytes) / 1e9) / gpu_s, 2),
            "gflops": round(flops / (gpu_s * 1e9), 2),
            "reuse_speedup_vs_b1_decode": round(ref1 / gpu_us_per_tok, 3) if (ref1 and gpu_us_per_tok > 0) else None,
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
        flops = 2.0 * M * K * B
        e2e_us = statistics.median(r["e2e_us"] for r in rows)
        e2e_s = e2e_us / 1e6 if e2e_us > 0 else 1e-12
        cpu_summary.append({
            "tag": tag, "tensor": tensor, "M": M, "K": K, "B": B, "nw": nw,
            "n_reps": len(rows),
            "e2e_us_median": round(e2e_us, 3),
            "e2e_us_per_tok": round(e2e_us / B, 3),
            "logical_weight_single_pass_gbps": round((w_bytes / 1e9) / e2e_s, 2),
            "gflops": round(flops / (e2e_s * 1e9), 2),
        })

    # Compute weighted 27B full-trunk estimated GPU ms/tok (448 Q8_0 projections)
    total_w_bytes_27b = 0
    for g in gpu_summary:
        if g["tag"] == "27b" and g["B"] == 16 and g["kern"] == "b1":
            total_w_bytes_27b += g["weight_bytes"] * TRUNK_COUNTS_27B.get(g["tensor"], 0)

    trunk_27b = []
    for B in [2, 4, 8, 16]:
        # Best tx per kernel across all 6 categories
        kerns = sorted({g["kern"] for g in gpu_summary if g["tag"] == "27b" and g["B"] == B})
        for kern in kerns:
            total_us = 0.0
            total_flops = 0.0
            ok = True
            tx_choice = {}
            all_eq = True
            for tname, cnt in TRUNK_COUNTS_27B.items():
                cands = [g for g in gpu_summary if g["tag"] == "27b" and g["B"] == B and g["kern"] == kern and g["tensor"] == tname]
                if not cands:
                    ok = False
                    break
                best = min(cands, key=lambda x: x["gpu_us_median"])
                total_us += best["gpu_us_median"] * cnt
                total_flops += 2.0 * best["M"] * best["K"] * B * cnt
                tx_choice[tname] = best["tx"]
                if best["byte_eq"] != 1:
                    all_eq = False
            if ok:
                ms_per_tok = (total_us / B) / 1e3
                trunk_27b.append({
                    "B": B, "kern": kern,
                    "trunk_gpu_ms_per_batch": round(total_us / 1e3, 3),
                    "trunk_gpu_ms_per_tok": round(ms_per_tok, 3),
                    "trunk_gflops": round(total_flops / ((total_us / 1e6) * 1e9), 2),
                    "logical_weight_single_pass_gbps": round((total_w_bytes_27b / 1e9) / (total_us / 1e6), 2),
                    "byte_eq_all": all_eq,
                    "best_tx": tx_choice,
                })
        # CPU trunk estimate
        total_cpu_us = 0.0
        total_cpu_flops = 0.0
        ok_cpu = True
        for tname, cnt in TRUNK_COUNTS_27B.items():
            cc = [c for c in cpu_summary if c["tag"] == "27b" and c["B"] == B and c["tensor"] == tname]
            if not cc:
                ok_cpu = False
                break
            total_cpu_us += cc[0]["e2e_us_median"] * cnt
            # find M, K
            g0 = next(g for g in gpu_summary if g["tag"] == "27b" and g["tensor"] == tname)
            total_cpu_flops += 2.0 * g0["M"] * g0["K"] * B * cnt
        if ok_cpu:
            trunk_27b.append({
                "B": B, "kern": "cpu_r002_nw10",
                "trunk_gpu_ms_per_batch": round(total_cpu_us / 1e3, 3),
                "trunk_gpu_ms_per_tok": round((total_cpu_us / B) / 1e3, 3),
                "trunk_gflops": round(total_cpu_flops / ((total_cpu_us / 1e6) * 1e9), 2),
                "logical_weight_single_pass_gbps": round((total_w_bytes_27b / 1e9) / (total_cpu_us / 1e6), 2),
                "byte_eq_all": None,
                "best_tx": {},
            })

    # Add speedups vs b1 and f2_t8_r4
    for B in [2, 4, 8, 16]:
        b1_row = next((r for r in trunk_27b if r["B"] == B and r["kern"] == "b1"), None)
        r4_row = next((r for r in trunk_27b if r["B"] == B and r["kern"] == "f2_t8_r4"), None)
        cpu_row = next((r for r in trunk_27b if r["B"] == B and r["kern"] == "cpu_r002_nw10"), None)
        for r in trunk_27b:
            if r["B"] != B:
                continue
            r["speedup_vs_b1"] = round(b1_row["trunk_gpu_ms_per_tok"] / r["trunk_gpu_ms_per_tok"], 3) if b1_row else None
            r["speedup_vs_t8_r4"] = round(r4_row["trunk_gpu_ms_per_tok"] / r["trunk_gpu_ms_per_tok"], 3) if r4_row else None
            r["speedup_vs_cpu_r002"] = round(cpu_row["trunk_gpu_ms_per_tok"] / r["trunk_gpu_ms_per_tok"], 3) if cpu_row else None

    return {
        "bandwidth_convention": (
            "logical_weight_single_pass_gbps = (weight_bytes / 1e9) / gpu_s; "
            "this is logical single-pass weight throughput, NOT measured physical DRAM bandwidth. "
            "effective_io_gbps includes weight + input + output bytes."
        ),
        "trunk_weight_bytes_27b": total_w_bytes_27b,
        "trunk_27b_b1_decode_ref_ms": round(sum(b1_ref_us.get(t, 0.0) * c for t, c in TRUNK_COUNTS_27B.items()) / 1e3, 3),
        "trunk_27b": trunk_27b,
        "gpu": gpu_summary,
        "cpu": cpu_summary,
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    before = host_snapshot()

    all_kb, all_cpu, all_cmp, all_pipes, all_fails = [], [], [], [], []
    for tag, model, reps, warmup in [
        ("27b", MODEL_27B, 9, 2),
        ("08b", MODEL_08B, 15, 3),
    ]:
        print(f"Running R003.F.2 tiled kernel bench: {tag} ...", flush=True)
        kb, cpu, cmp_r, pipes, fails = run_tag(tag, model, reps, warmup)
        all_kb.extend(kb)
        all_cpu.extend(cpu)
        all_cmp.extend(cmp_r)
        all_pipes.append({"tag": tag, "pipelines": pipes, "failures": fails})
        all_fails.extend(fails)
        if fails:
            print(f"  PIPELINE FAILURES ({tag}): {fails}", flush=True)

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

    # Verify exactness of the 7 exact-fused2 tiled candidates
    exact_kerns = {
        "b1", "f2_t8_r4", "f2_s32_r1",
        "f2_t8_r1_b8", "f2_t8_r1_b16", "f2_t8_r2_b8", "f2_t8_r4_b4",
        "f2_t8_r4_b8", "f2_t8_r8_b4", "f2_t8_r4_b16",
        "f2_t8_tg_r1_b16", "f2_t8_tg_2d", "f2_t8_tg_2d_b32",
    }
    exact_rows = [g for g in summary["gpu"] if g["kern"] in exact_kerns]
    bad_rows = [g for g in exact_rows if g["byte_eq"] != 1 or g["mismatches"] != 0 or g["nonfinite"] != 0]
    print(f"\nExact-fused2 check: {len(exact_rows) - len(bad_rows)}/{len(exact_rows)} byte-identical")
    for b in bad_rows[:20]:
        print(f"  MISMATCH: {b['tag']} {b['tensor']} B={b['B']} {b['kern']} tx={b['tx']} mism={b['mismatches']} nonfin={b['nonfinite']} max_abs={b['max_abs']}")

    # Print weighted 27B trunk summary
    print(f"\n27B B=1 f2_s32_r1 trunk decode ref: {summary['trunk_27b_b1_decode_ref_ms']:.2f} ms/tok")
    for B in [2, 4, 8, 16]:
        print(f"\n=== 27B Full-Trunk Estimate (448 Q8_0 projs, B={B}) ===")
        rows = sorted([r for r in summary["trunk_27b"] if r["B"] == B], key=lambda x: x["trunk_gpu_ms_per_tok"])
        for r in rows:
            eq = "-" if r["byte_eq_all"] is None else ("EQ" if r["byte_eq_all"] else "DIFF")
            print(f"  {r['kern']:16s}  {r['trunk_gpu_ms_per_tok']:6.2f} ms/tok  "
                  f"{r['trunk_gflops']:7.1f} GFLOP/s  {r['logical_weight_single_pass_gbps']:6.1f} GB/s(1p)  "
                  f"vs_b1={r['speedup_vs_b1']:5.2f}x  vs_r4={r['speedup_vs_t8_r4']:5.2f}x  "
                  f"vs_cpu={r['speedup_vs_cpu_r002'] if r['speedup_vs_cpu_r002'] else 0:5.2f}x  {eq}")

    return 1 if bad_rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
