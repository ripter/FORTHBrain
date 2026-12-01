"""Experiment 006 performance & per-operation profiling benchmark for SmolLM2-135M blocks.

Measures (15 samples per final repeated configuration):
  1. Standalone activation quantization (`op-quant-q8_0` at K=576 and K=1536) vs
     pinned GGML NEON `quantize_row_q8_0`.
  2. Scratch initialization overhead (`tb-alloc` + `tb-free`, max_seq=32) & bytes.
  3. Complete transformer block latency (profiling DISABLED, tb-prof-on=0):
       - blk.0 (Q4_1 ffn_down) and blk.15 (Q4_0 ffn_down)
       - seq_len in {1, 4, 8, 16, 32}
       - worker counts T in {1, 2, 4, 8} (fused4, plus rowloop at T=1, 4 on blk.15)
  4. Separate per-operation profiling breakdown (`profiling-results.csv`, tb-prof-on=1)
     on blk.0 and blk.15 at seq in {1, 8, 32} and T in {1, 4}.

Writes:
  experiments/006-transformer-block/raw-results.csv
  experiments/006-transformer-block/summary-results.csv
  experiments/006-transformer-block/profiling-results.csv
  experiments/006-transformer-block/environment.json
"""
from __future__ import annotations

import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.oracle_transformer_block import load_token_embeddings

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("006-transformer-block")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GGML_DRV = BUILD / "libggml_gemv_driver.dylib"
TIMER_GEMV = BUILD / "libtimer_gemv_q4q8.dylib"

SEED = 0xF047B006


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


def bench_quant_and_init(samples: int) -> Tuple[List[Dict[str, object]], int]:
    """Measure standalone Forth Q8_0/Q8_1 quantizers vs GGML NEON + tb-alloc/tb-free."""
    raw = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    # GGML NEON quantize_row_q8_0 baseline at K=576 and K=1536
    drv = ct.CDLL(str(GGML_DRV))
    tmr = ct.CDLL(str(TIMER_GEMV))
    tmr.timed_batch_quant_q8.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_void_p, ct.c_size_t, ct.c_size_t]
    tmr.timed_batch_quant_q8.restype = ct.c_double
    rng = np.random.default_rng(SEED)
    for K in (576, 1536):
        xf = rng.normal(0.0, 1.0, K).astype(np.float32)
        xq = np.empty((K // 32) * 34, dtype=np.uint8)
        iters = 50000
        tmr.timed_batch_quant_q8(drv.ggml_quantize_x_q8_0, xf.ctypes.data_as(ct.POINTER(ct.c_float)), xq.ctypes.data, K, 100)
        for s in range(samples):
            ns = tmr.timed_batch_quant_q8(drv.ggml_quantize_x_q8_0, xf.ctypes.data_as(ct.POINTER(ct.c_float)), xq.ctypes.data, K, iters)
            raw.append(dict(benchmark=f"quant_q8_0_ggml_neon_K{K}", blk_idx=-1, seq_len=1, workers=1, kernel="ggml_neon", sample=s, iterations=iters, ns_per_op=ns))

    # Forth portable quantize-f32>q8_0 & q8_1 + tb-alloc/tb-free
    with tempfile.TemporaryDirectory() as td:
        xf1536 = rng.normal(0.0, 1.0, 1536).astype(np.float32)
        xp = Path(td) / "x.bin"; xf1536.tofile(xp)
        sc = f"""include {ROOT / 'src/transformer-block.fs'}
s" {SMOL_MODEL}" brain-open
1536 4 * allocate throw constant xv
1536 5 rshift 36 * allocate throw constant qv
s" {xp}" r/o open-file throw value fdi
xv 1536 4 * fdi read-file throw drop fdi close-file throw
: run-q80 ( K iters -- us ) {{ K it }} utime drop it 0 do xv qv K op-quant-q8_0 loop utime drop swap - ;
: run-q81 ( K iters -- us ) {{ K it }} utime drop it 0 do xv qv K op-quant-q8_1 loop utime drop swap - ;
: bench-q ( -- )
  576 200 run-q80 drop
  {samples} 0 do ." Q quant_q8_0_forth_K576 2000 " 576 2000 run-q80 . cr loop
  1536 200 run-q80 drop
  {samples} 0 do ." Q quant_q8_0_forth_K1536 1000 " 1536 1000 run-q80 . cr loop
  1536 200 run-q81 drop
  {samples} 0 do ." Q quant_q8_1_forth_K1536 1000 " 1536 1000 run-q81 . cr loop
  32 tb-alloc ." SCRATCH_32 " tb-scratch-bytes . cr tb-free
  {samples} 0 do
    utime drop 50 0 do 32 tb-alloc tb-free loop utime drop swap -
    ." Q tb_alloc_free_seq32 50 " . cr
  loop ;
bench-q brain-close bye
"""
        pr = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=120, check=True)
    scratch_32 = 0
    sidx: Dict[str, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "SCRATCH_32":
            scratch_32 = int(parts[1])
        elif parts[0] == "Q":
            bn, it, us = parts[1], int(parts[2]), int(parts[3])
            s = sidx.get(bn, 0); sidx[bn] = s + 1
            raw.append(dict(benchmark=bn, blk_idx=-1, seq_len=1, workers=1, kernel="forth_portable", sample=s, iterations=it, ns_per_op=1000.0 * us / it))
    print(f"[quant/init] scratch(max_seq=32)={scratch_32} B", flush=True)
    return raw, scratch_32


def bench_blocks_and_profile(samples: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    raw = []
    prof_rows = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    rng = np.random.default_rng(SEED + 1)
    max_seq = 32
    inp32 = rng.normal(0.0, 0.5, (max_seq, 576)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        inp_p = Path(td) / "inp32.bin"
        inp32.tofile(inp_p)

        # Build one persistent Gforth session for all steady-state block benchmarks (tb-prof-on = 0)
        lines = [
            f"include {ROOT / 'src/transformer-block.fs'}",
            f's" {SMOL_MODEL}" brain-open',
            f"{max_seq} tb-alloc",
            f"{inp32.nbytes} allocate throw constant inb",
            f"{inp32.nbytes} allocate throw constant outb",
            f's" {inp_p}" r/o open-file throw value fdi',
            f"inb {inp32.nbytes} fdi read-file throw drop fdi close-file throw",
            ": obs ( seq -- ) ( F: -- r ) 576 * 0e 0 do outb i 4 * + sf@ f+ loop ;",
            ": run-blk ( seq blk iters -- us ) { seq blk it } utime drop it 0 do inb outb 0 seq blk op-transformer-block loop utime drop swap - ;",
            ": bench-all ( -- )",
            "  0 tb-prof-on !",
        ]

        configs = []
        # Sweep blk.0 (Q4_1 down) and blk.15 (Q4_0 down) across seq={1,4,8,16,32} and T={1,2,4,8}
        for blk in (0, 15):
            for nw in (1, 2, 4, 8):
                kern_list = [("fused4", "gemv-q4-q8-forth-fused4")]
                if blk == 15 and nw in (1, 4):
                    kern_list.append(("rowloop", "gemv-q4-q8-forth-rowloop"))
                for klabel, kword in kern_list:
                    if nw == 1:
                        lines.append(f"  ['] {kword} matvec-use")
                    else:
                        lines.append(f"  {nw} matvec-parallel-on ['] {kword} matvec-parallel-kernel")
                    for seq in (1, 4, 8, 16, 32):
                        # Target ~15-25 ms per sample
                        est_us = (140.0 if blk == 15 else 380.0) * seq / (1.0 if nw == 1 else min(nw, 3.0))
                        iters = min(300, max(3, int(15000.0 / max(est_us, 10.0))))
                        lines.append(f"  {seq} {blk} 2 run-blk drop")
                        lines.append(f'  {samples} 0 do ." B block_forward {blk} {seq} {nw} {klabel} {iters} " {seq} {blk} {iters} run-blk . {seq} obs f. cr loop')
                        configs.append((blk, seq, nw, klabel, iters))
                    if nw == 1:
                        lines.append("  matvec-reset")
                    else:
                        lines.append("  matvec-parallel-off matvec-reset")

        # Separate per-operation profiling breakdown (tb-prof-on = 1)
        lines.append("  1 tb-prof-on !")
        for blk in (0, 15):
            for nw in (1, 4):
                if nw == 1:
                    lines.append("  matvec-reset")
                else:
                    lines.append(f"  {nw} matvec-parallel-on ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel")
                for seq in (1, 8, 32):
                    piters = 50 if seq == 1 else (15 if seq == 8 else 5)
                    lines += [
                        f"  {seq} {blk} 2 run-blk drop",
                        "  tb-prof-reset",
                        f"  {seq} {blk} {piters} run-blk drop",
                        f'  ." P {blk} {seq} {nw} {piters} " '
                        "prof-anorm-us @ . prof-quant-us @ . prof-qkv-us @ . prof-rope-us @ . "
                        "prof-attn-us @ . prof-o-us @ . prof-res1-us @ . prof-fnorm-us @ . "
                        "prof-gateup-us @ . prof-swiglu-us @ . prof-down-us @ . prof-res2-us @ . cr",
                    ]
                if nw > 1:
                    lines.append("  matvec-parallel-off matvec-reset")

        lines += [";", "bench-all tb-free brain-close bye"]
        sc_p = Path(td) / "blk_bench.fs"
        sc_p.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=300, check=True)

    sidx: Dict[Tuple[int, int, int, str], int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "B":
            blk, seq, nw, klabel, it, us = int(parts[2]), int(parts[3]), int(parts[4]), parts[5], int(parts[6]), int(parts[7])
            key = (blk, seq, nw, klabel)
            s = sidx.get(key, 0); sidx[key] = s + 1
            raw.append(dict(
                benchmark="block_forward", blk_idx=blk, seq_len=seq, workers=nw, kernel=klabel,
                sample=s, iterations=it, ns_per_op=1000.0 * us / it,
            ))
        elif parts[0] == "P":
            blk, seq, nw, pit = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            stage_names = [
                "attn_rmsnorm", "act_quantize", "qkv_proj", "rope", "causal_gqa_attn",
                "o_proj", "res1_add", "ffn_rmsnorm", "gate_up_proj", "swiglu", "down_proj", "res2_add",
            ]
            vals_us = [int(parts[5 + i]) / pit for i in range(len(stage_names))]
            tot_us = sum(vals_us)
            row = dict(blk_idx=blk, seq_len=seq, workers=nw, iterations=pit, total_profiled_us=tot_us)
            for sn, v in zip(stage_names, vals_us):
                row[f"{sn}_us"] = round(v, 3)
                row[f"{sn}_pct"] = round(100.0 * v / max(tot_us, 1e-9), 2)
            prof_rows.append(row)
    print(f"[blocks] collected {len(raw)} block samples and {len(prof_rows)} profile rows", flush=True)
    return raw, prof_rows


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, int, int, int, str], List[float]] = {}
    it_map: Dict[Tuple[str, int, int, int, str], int] = {}
    for r in raw:
        key = (str(r["benchmark"]), int(r["blk_idx"]), int(r["seq_len"]), int(r["workers"]), str(r["kernel"]))
        groups.setdefault(key, []).append(float(r["ns_per_op"]))
        it_map[key] = int(r["iterations"])
    out = []
    for key, vals in sorted(groups.items()):
        s = sorted(vals)
        med = st.median(s)
        q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
        out.append(dict(
            benchmark=key[0], blk_idx=key[1], seq_len=key[2], workers=key[3], kernel=key[4],
            samples=len(s), iterations=it_map[key],
            median_ns=med, min_ns=s[0], max_ns=s[-1], iqr_ns=q[2] - q[0],
            ns_per_token=med / max(key[2], 1),
        ))
    return out


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=15)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    raw_q, scratch_32 = bench_quant_and_init(args.samples)
    raw_b, prof_rows = bench_blocks_and_profile(args.samples)
    all_raw = raw_q + raw_b

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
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
        "scratch_bytes_max_seq_32": scratch_32,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no model leased.",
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
