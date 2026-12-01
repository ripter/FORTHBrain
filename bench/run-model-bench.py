"""Experiment 007 full-model performance & per-component profiling benchmark.

Measures (>= 15 samples per final configuration, profiling disabled during timing):
  1. Model initialization (`brain-open` + `model-alloc` + `model-free` + `brain-close`)
     plus reusable scratch bytes (`max_seq=1, 8, 32`) and Gforth peak RSS.
  2. Complete `model-forward-last` (final-position logits only):
       - seq_len in {1, 8, 32}
       - workers in {1, 2, 4, 8} (fused4)
  3. Complete `model-forward-all` (all-position logits):
       - seq_len in {1, 8}, workers = 1
  4. Comparable pinned `llama.cpp` (`build/llama-capture-model`, CPU-only, FP32 KV,
     flash_attn=DISABLED, internal `llama_decode` timing):
       - all_logits=0 at seq in {1, 8, 32}, threads in {1, 4}
       - all_logits=1 at seq=8, threads=1
  5. Separate per-component & per-block profiling pass (`m-prof-on = 1`, `profiling-results.csv`):
       - seq in {1, 8, 32}, workers in {1, 4}
       - embd_us, sum of 3 Q4_1 blocks (blk.0,1,10), sum of 27 Q4_0 blocks,
         individual blk.0/1/10/15/29 latencies, final_norm_us, lm_head_us.

Writes:
  experiments/007-model-forward/raw-results.csv
  experiments/007-model-forward/summary-results.csv
  experiments/007-model-forward/profiling-results.csv
  experiments/007-model-forward/environment.json
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.output_paths import resolve_output_dir
BUILD = ROOT / "build"
OUT = resolve_output_dir("007-model-forward")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_MODEL_CAP = BUILD / "llama-capture-model"
FIXTURES_PATH = ROOT / "tests/token_fixtures.json"


def sha256_file(path: Path) -> str | None:
    if not path.exists() or path.is_dir():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_checksums() -> Dict[str, str]:
    out = {}
    for d in (
        "experiments/001-dot-product",
        "experiments/001a-validation",
        "experiments/002-quantized-dot-product",
        "experiments/003-matrix-vector",
        "experiments/003a-parallel-gemv",
        "experiments/004-interactive-programmability",
        "experiments/005-gguf-loading",
        "experiments/006-transformer-block",
    ):
        p = ROOT / d
        if p.exists():
            for f in sorted(p.iterdir()):
                if f.is_file():
                    out[f"{d}/{f.name}"] = sha256_file(f) or ""
    return out


def run_cmd(cmd: List[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (p.stdout + p.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def bench_forth_model(samples: int, tok32: List[int]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, int]]:
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    raw: List[Dict[str, object]] = []
    prof_rows: List[Dict[str, object]] = []
    mem_info: Dict[str, int] = {}

    tinit = " ".join(f"{t} ," for t in tok32)
    with tempfile.TemporaryDirectory() as td:
        lines = [
            f"include {ROOT / 'src/model-forward.fs'}",
            f"Create tok32 {tinit}",
            ": measure-init ( -- )",
            f'  s" {SMOL_MODEL}" brain-open',
            '  1 model-alloc  ." SCRATCH 1 " model-scratch-bytes . cr model-free',
            '  8 model-alloc  ." SCRATCH 8 " model-scratch-bytes . cr model-free',
            '  32 model-alloc ." SCRATCH 32 " model-scratch-bytes . cr model-free',
            "  brain-close",
            f"  {samples} 0 do",
            "    utime drop",
            f'    s" {SMOL_MODEL}" brain-open 32 model-alloc model-free brain-close',
            '    utime drop swap - ." I model_init_seq32 1 " . cr',
            "  loop ;",
            "measure-init",
            f's" {SMOL_MODEL}" brain-open',
            "32 model-alloc",
            "model-vocab-size 8 * 4 * allocate throw constant logits-buf",
            ": obs ( n -- ) ( F: -- r ) 0e 0 do logits-buf i 4 * + sf@ f+ loop ;",
            ": run-last ( seq -- us ) { seq } utime drop tok32 logits-buf 0 seq model-forward-last utime drop swap - ;",
            ": run-all  ( seq -- us ) { seq } utime drop tok32 logits-buf 0 seq model-forward-all  utime drop swap - ;",
            ": bench-fwd ( -- )",
            "  0 m-prof-on !",
        ]

        # 1. model-forward-last across seq={1,8,32} and workers={1,2,4,8}
        for nw in (1, 2, 4, 8):
            if nw == 1:
                lines.append("  matvec-reset")
            else:
                lines.append(f"  {nw} matvec-parallel-on ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel")
            for seq in (1, 8, 32):
                lines.append(f"  {seq} run-last drop")  # warmup
                lines.append(
                    f'  {samples} 0 do ." F model_forward_last {seq} {nw} " {seq} run-last . 16 obs f. cr loop'
                )
            if nw > 1:
                lines.append("  matvec-parallel-off matvec-reset")

        # 2. model-forward-all (seq=1, 8; T=1) to clearly separate all-pos vs last-pos cost
        lines.append("  matvec-reset")
        for seq in (1, 8):
            lines.append(f"  {seq} run-all drop")
            lines.append(
                f'  {samples} 0 do ." F model_forward_all {seq} 1 " {seq} run-all . 16 obs f. cr loop'
            )

        # 3. Separate profiling pass (m-prof-on = 1)
        lines.append("  1 m-prof-on !")
        for nw in (1, 4):
            if nw == 1:
                lines.append("  matvec-reset")
            else:
                lines.append(f"  {nw} matvec-parallel-on ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel")
            for seq in (1, 8, 32):
                pit = 5 if seq <= 8 else 3
                lines += [
                    f"  {seq} run-last drop",
                    "  m-prof-reset",
                    f"  {pit} 0 do {seq} run-last drop loop",
                    f'  ." P {seq} {nw} {pit} " m-prof-embd-us @ . m-prof-norm-us @ . m-prof-lmh-us @ .',
                    "  30 0 do m-prof-blk-us i cells + @ . loop cr",
                ]
            if nw > 1:
                lines.append("  matvec-parallel-off matvec-reset")

        lines += [";", "bench-fwd logits-buf free throw model-free brain-close bye"]
        sc_p = Path(td) / "model_bench.fs"
        sc_p.write_text("\n".join(lines) + "\n")

        # Capture peak RSS via /usr/bin/time -l on macOS
        pr = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=600, check=True)
        for ln in pr.stderr.splitlines():
            if "maximum resident set size" in ln:
                mem_info["gforth_max_rss_bytes"] = int(ln.strip().split()[0])

    sidx: Dict[Tuple[str, int, int], int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "SCRATCH":
            mem_info[f"scratch_bytes_seq_{parts[1]}"] = int(parts[2])
        elif parts[0] == "I":
            bn, it, us = parts[1], int(parts[2]), int(parts[3])
            k = (bn, 32, 1)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(benchmark=bn, engine="forthbrain", mode="init", seq_len=32, workers=1, sample=s, ns_per_op=1000.0 * us / it))
        elif parts[0] == "F":
            bn, seq, nw, us = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
            mode = "last_pos" if bn.endswith("_last") else "all_pos"
            k = (bn, seq, nw)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(benchmark=bn, engine="forthbrain", mode=mode, seq_len=seq, workers=nw, sample=s, ns_per_op=1000.0 * us))
        elif parts[0] == "P":
            seq, nw, pit = int(parts[1]), int(parts[2]), int(parts[3])
            embd_us = int(parts[4]) / pit
            norm_us = int(parts[5]) / pit
            lmh_us = int(parts[6]) / pit
            blks = [int(parts[7 + i]) / pit for i in range(30)]
            q41_us = blks[0] + blks[1] + blks[10]
            q40_us = sum(blks) - q41_us
            tot_us = embd_us + sum(blks) + norm_us + lmh_us
            row = {
                "seq_len": seq, "workers": nw, "iterations": pit,
                "total_profiled_us": round(tot_us, 2),
                "embd_us": round(embd_us, 2), "embd_pct": round(100.0 * embd_us / tot_us, 2),
                "q4_1_3blks_us": round(q41_us, 2), "q4_1_3blks_pct": round(100.0 * q41_us / tot_us, 2),
                "q4_0_27blks_us": round(q40_us, 2), "q4_0_27blks_pct": round(100.0 * q40_us / tot_us, 2),
                "final_norm_us": round(norm_us, 2), "final_norm_pct": round(100.0 * norm_us / tot_us, 2),
                "lm_head_us": round(lmh_us, 2), "lm_head_pct": round(100.0 * lmh_us / tot_us, 2),
                "blk0_q41_us": round(blks[0], 2),
                "blk1_q41_us": round(blks[1], 2),
                "blk10_q41_us": round(blks[10], 2),
                "blk15_q40_us": round(blks[15], 2),
                "blk29_q40_us": round(blks[29], 2),
                "avg_q40_blk_us": round(q40_us / 27.0, 2),
            }
            prof_rows.append(row)
    print(f"[forth] collected {len(raw)} samples, {len(prof_rows)} profile rows, mem={mem_info}", flush=True)
    return raw, prof_rows, mem_info


def bench_llama_cpp(samples: int, tok32: List[int]) -> List[Dict[str, object]]:
    """Measure comparable pinned llama.cpp llama_decode wall-clock time (CPU-only, FP32 KV, flash_attn=DISABLED)."""
    raw: List[Dict[str, object]] = []
    configs = [
        (0, 1, 1), (0, 8, 1), (0, 32, 1),
        (0, 1, 4), (0, 8, 4), (0, 32, 4),
        (1, 8, 1),
    ]
    for all_l, seq, nw in configs:
        toks = [str(t) for t in tok32[:seq]]
        cmd = [str(LLAMA_MODEL_CAP), str(SMOL_MODEL), "-", str(all_l), str(nw)] + toks
        # 1 warmup
        subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True, timeout=60)
        bn = "llama_decode_all" if all_l else "llama_decode_last"
        mode = "all_pos" if all_l else "last_pos"
        for s in range(samples):
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True, timeout=60)
            dt_us = None
            for ln in p.stdout.splitlines():
                if ln.startswith("DECODE_RC=0"):
                    for tok in ln.split():
                        if tok.startswith("DECODE_US="):
                            dt_us = float(tok.split("=")[1])
            assert dt_us is not None
            raw.append(dict(benchmark=bn, engine="pinned_llama_cpp", mode=mode, seq_len=seq, workers=nw, sample=s, ns_per_op=1000.0 * dt_us))
    print(f"[llama.cpp] collected {len(raw)} decode samples", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, str, int, int], List[float]] = {}
    for r in raw:
        k = (str(r["benchmark"]), str(r["engine"]), str(r["mode"]), int(r["seq_len"]), int(r["workers"]))
        groups.setdefault(k, []).append(float(r["ns_per_op"]))
    out = []
    for k, vals in sorted(groups.items()):
        s = sorted(vals)
        med = st.median(s)
        q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
        out.append({
            "benchmark": k[0], "engine": k[1], "mode": k[2], "seq_len": k[3], "workers": k[4],
            "samples": len(s),
            "median_ms": round(med / 1e6, 4),
            "min_ms": round(s[0] / 1e6, 4),
            "max_ms": round(s[-1] / 1e6, 4),
            "iqr_ms": round((q[2] - q[0]) / 1e6, 4),
            "ms_per_prompt_token": round((med / 1e6) / max(k[3], 1), 4),
        })
    return out


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=15)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    fixtures = json.loads(FIXTURES_PATH.read_text())["fixtures"]
    tok32 = [fx["tokens"] for fx in fixtures if fx["name"] == "seq32_forth_apple_silicon"][0]
    assert len(tok32) == 32

    raw_fb, prof_rows, mem_info = bench_forth_model(args.samples, tok32)
    raw_ll = bench_llama_cpp(args.samples, tok32)
    all_raw = raw_fb + raw_ll

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier experiment archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "primary_coding_model": "openrouter/google/gemini-4-neon",
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "reference_model": str(SMOL_MODEL),
        "reference_model_sha256": sha256_file(SMOL_MODEL),
        "libllama_sha256": sha256_file(BUILD / "pinned-llama-build/bin/libllama.dylib"),
        "libggml_cpu_sha256": sha256_file(BUILD / "pinned-llama-build/bin/libggml-cpu.dylib"),
        "memory_metrics": mem_info,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no local AI model leased during benchmarks.",
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    save_csv(OUT / "profiling-results.csv", prof_rows)
    print(f"\nDONE! Saved {len(all_raw)} raw samples + {len(prof_rows)} profile rows. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
