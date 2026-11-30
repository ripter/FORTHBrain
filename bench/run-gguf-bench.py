"""Experiment 005 performance and resource benchmark for GGUF loading & real tensor execution.

Measures (15 samples for repeated operations):
  1. Open+mmap, metadata parse, tensor-directory parse on real GGUF models:
       - SmolLM2-135M-Instruct-Q4_0.gguf (88 MiB, 37 KV, 272 tensors)
       - Qwen3.8-27B-mmproj-BF16.gguf (888 MiB, 35 KV, 334 tensors)
       - local-sample-q6_k.gguf (27.2 GiB, 49 KV, 733 tensors)
       - local-sample-q8_0.gguf (27.7 GiB, 53 KV, 866 tensors)
  2. Tensor lookup latency (`brain-tensor-find`, 15 samples x 10,000 lookups).
  3. Resource usage: heap descriptor bytes, mapped VA size, RSS & minor/major page
     faults before open, after open, and after first real tensor GEMV.
  4. Real tensor GEMV latency on mapped SmolLM2-135M weights:
       - blk.0.ffn_gate.weight (1536 x 576, Q4_0, 497,664 B, file_off=32,422,240)
       - blk.0.attn_q.weight   ( 576 x 576, Q4_0, 186,624 B, file_off=33,668,704)
     comparing:
       - First GEMV call after brain-open (fresh process)
       - Repeated GEMV on mapped model bytes (1T fused4, 1T rowloop, 4T fused4)
       - Repeated GEMV on a 64-byte-aligned heap copy of the identical weight bytes
       - Pinned GGML ggml_mul_mat (1T and 4T) on the identical weight bytes

Writes:
  experiments/005-gguf-loading/raw-results.csv
  experiments/005-gguf-loading/summary-results.csv
  experiments/005-gguf-loading/environment.json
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
import platform
import statistics as st
import subprocess
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent
from tests.oracle_q4_0_q8_0 import Q8_0_BLOCK_BYTES

BUILD = ROOT / "build"
OUT = ROOT / "experiments/005-gguf-loading"
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
GGML_BASE = BUILD / "pinned-llama-build/bin/libggml-base.dylib"
GGML_MT = BUILD / "libggml_parallel_driver.dylib"

BENCH_MODELS = [
    SMOL_MODEL,
    Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-mmproj-BF16.gguf"),
    Path("/Users/<user>/dev/localGGUF/local-sample-q6_k.gguf"),
    Path("/Users/<user>/dev/localGGUF/local-sample-q8_0.gguf"),
]

SEED = 0xF047B005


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


def measure_loading_and_lookup(samples: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    raw = []
    resource_rows = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))

    for mpath in BENCH_MODELS:
        if not mpath.exists():
            continue
        fsize = mpath.stat().st_size
        # 1. Measure repeated open/mmap/parse (15 samples in one process; OS page cache warm after sample 0)
        sc = f"""include {ROOT / 'src/brain.fs'}
: bench-load ( -- )
  {samples} 0 do
    s" {mpath}" brain-open
    ." LOAD " brain-open-us @ . g-meta-us @ . g-tdir-us @ . brain-n-kv . brain-n-tensors . cr
    brain-close
  loop ;
bench-load bye
"""
        pr = subprocess.run(["gforth-fast", "-e", sc], capture_output=True, text=True, env=env, timeout=120, check=True)
        s = 0
        n_kv = n_t = 0
        for ln in pr.stdout.strip().splitlines():
            parts = ln.split()
            if not parts or parts[0] != "LOAD":
                continue
            o_us, m_us, t_us = int(parts[1]), int(parts[2]), int(parts[3])
            n_kv, n_t = int(parts[4]), int(parts[5])
            for metric, val in (
                ("open_mmap_ns", o_us * 1000.0),
                ("parse_meta_ns", m_us * 1000.0),
                ("parse_tdir_ns", t_us * 1000.0),
                ("total_load_ns", (o_us + m_us + t_us) * 1000.0),
            ):
                raw.append(dict(
                    benchmark=metric, model=mpath.name, tensor="", workers=1,
                    sample=s, iterations=1, ns_per_op=val,
                ))
            s += 1

        # 2. Measure tensor-lookup latency (mid-table and last-table tensor)
        if n_t > 0:
            ref = parse_gguf_independent(mpath)
            mid_name = ref.tensors[n_t // 2].name
            iters_lu = 10000
            sc_lu = f"""include {ROOT / 'src/brain.fs'}
s" {mpath}" brain-open
: bench-lu ( -- )
  1000 0 do s" {mid_name}" brain-tensor-find drop loop
  {samples} 0 do
    utime drop {iters_lu} 0 do s" {mid_name}" brain-tensor-find drop loop utime drop swap -
    ." LU " . cr
  loop ;
bench-lu brain-close bye
"""
            pr_lu = subprocess.run(["gforth-fast", "-e", sc_lu], capture_output=True, text=True, env=env, timeout=60, check=True)
            s = 0
            for ln in pr_lu.stdout.strip().splitlines():
                parts = ln.split()
                if parts and parts[0] == "LU":
                    raw.append(dict(
                        benchmark="tensor_lookup_mid_ns", model=mpath.name, tensor=mid_name, workers=1,
                        sample=s, iterations=iters_lu, ns_per_op=1000.0 * int(parts[1]) / iters_lu,
                    ))
                    s += 1

        # 3. Resource usage probe (fresh process measuring RSS and page faults via /usr/bin/time -l)
        sc_res = f"""include {ROOT / 'src/brain.fs'}
s" {mpath}" brain-open
brain-close bye
"""
        pr_res = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", "-e", sc_res], capture_output=True, text=True, env=env, timeout=60)
        max_rss = minflt = majflt = 0
        for ln in pr_res.stderr.splitlines():
            s_ln = ln.strip()
            if s_ln.endswith("maximum resident set size"):
                max_rss = int(s_ln.split()[0])
            elif s_ln.endswith("page reclaims"):
                minflt = int(s_ln.split()[0])
            elif s_ln.endswith("page faults"):
                majflt = int(s_ln.split()[0])
        heap_desc_bytes = n_kv * 56 + n_t * 96
        resource_rows.append({
            "model": mpath.name,
            "file_size_bytes": fsize,
            "n_kv": n_kv,
            "n_tensors": n_t,
            "descriptor_heap_bytes": heap_desc_bytes,
            "mapped_va_bytes": fsize,
            "process_max_rss_bytes": max_rss,
            "page_reclaims_minor": minflt,
            "page_faults_major": majflt,
        })
        print(f"[load] {mpath.name:42s} size={fsize/1048576:8.1f} MiB heap={heap_desc_bytes:6d} B rss={max_rss/1048576:5.1f} MiB minflt={minflt} majflt={majflt}", flush=True)

    return raw, resource_rows


def measure_real_tensor_gemv(samples: int) -> List[Dict[str, object]]:
    """Measure first-access vs repeated mapped GEMV, copied-buffer GEMV, and pinned GGML on real SmolLM2 tensors."""
    raw = []
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    ref = parse_gguf_independent(SMOL_MODEL)
    tmap = {t.name: t for t in ref.tensors}

    base = ct.CDLL(str(GGML_BASE))
    base.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    ggml_mt = ct.CDLL(str(GGML_MT))
    ggml_mt.ggml_mt_plan_create.argtypes = [ct.c_size_t, ct.c_size_t, ct.c_int, ct.c_int]
    ggml_mt.ggml_mt_plan_create.restype = ct.c_void_p
    ggml_mt.ggml_mt_plan_destroy.argtypes = [ct.c_void_p]
    ggml_mt.timed_batch_ggml_mt.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
        ct.POINTER(ct.c_float), ct.c_size_t, ct.c_size_t, ct.c_size_t,
    ]
    ggml_mt.timed_batch_ggml_mt.restype = ct.c_double

    K = 576
    rng = np.random.default_rng(SEED)
    x_f32 = rng.normal(0.0, 1.0, K).astype(np.float32)
    x_q8 = (ct.c_uint8 * ((K // 32) * Q8_0_BLOCK_BYTES))()
    base.quantize_row_q8_0_ref(x_f32.ctypes.data_as(ct.POINTER(ct.c_float)), x_q8, K)
    x_q8_bytes = bytes(x_q8)

    with tempfile.TemporaryDirectory() as td:
        xp = Path(td) / "x.q8"
        xp.write_bytes(x_q8_bytes)

        for tname in ("blk.0.ffn_gate.weight", "blk.0.attn_q.weight"):
            ti = tmap[tname]
            M = ti.dims[1]
            with SMOL_MODEL.open("rb") as f:
                f.seek(ti.file_offset)
                w_bytes = f.read(ti.nbytes)
            w_arr = np.frombuffer(w_bytes, dtype=np.uint8)
            x_arr = np.frombuffer(x_q8_bytes, dtype=np.uint8)

            # 1. Measure first GEMV access in fresh processes (5 runs to observe page-cache-warm first-touch cost)
            for s in range(5):
                sc_first = f"""include {ROOT / 'src/brain.fs'}
{len(x_q8_bytes)+64} allocate throw dup 63 + 63 invert and constant ax
s" {xp}" r/o open-file throw value fdx
ax {len(x_q8_bytes)} fdx read-file throw drop fdx close-file throw
{4*M+64} allocate throw dup 63 + 63 invert and constant oy
s" {SMOL_MODEL}" brain-open
s" {tname}" brain-tensor-find constant tid
: go ( -- )
  utime drop tid ax oy brain-matvec-q4-q8 utime drop swap - ." FIRST " . oy sf@ f. cr
  utime drop tid ax oy brain-matvec-q4-q8 utime drop swap - ." SECOND " . oy sf@ f. cr ;
go brain-close bye
"""
                pr = subprocess.run(["gforth-fast", "-e", sc_first], capture_output=True, text=True, env=env, timeout=30, check=True)
                for ln in pr.stdout.strip().splitlines():
                    parts = ln.split()
                    if parts and parts[0] in ("FIRST", "SECOND"):
                        bname = "real_gemv_first_call_ns" if parts[0] == "FIRST" else "real_gemv_second_call_ns"
                        raw.append(dict(benchmark=bname, model=SMOL_MODEL.name, tensor=tname, workers=1, sample=s, iterations=1, ns_per_op=1000.0 * int(parts[1])))

            # 2. Measure repeated mapped GEMV vs 64B-aligned copied-buffer GEMV (15 samples each)
            iters_1t = 1200 if M == 1536 else 3000
            iters_4t = 3500 if M == 1536 else 8000
            sc_rep = f"""include {ROOT / 'src/brain.fs'}
{len(x_q8_bytes)+64} allocate throw dup 63 + 63 invert and constant ax
s" {xp}" r/o open-file throw value fdx
ax {len(x_q8_bytes)} fdx read-file throw drop fdx close-file throw
{4*M+64} allocate throw dup 63 + 63 invert and constant oy
s" {SMOL_MODEL}" brain-open
s" {tname}" brain-tensor-find constant tid
tid brain-tensor-data {ti.nbytes} min drop constant w-mapped
{ti.nbytes + 64} allocate throw dup 63 + 63 invert and constant w-copied
w-mapped w-copied {ti.nbytes} move
: obs ( -- ) ( F: -- r ) 0e {M} 0 do oy i 4 * + sf@ f+ loop ;
: b-mapped ( n -- us ) utime drop swap 0 do tid ax oy brain-matvec-q4-q8 loop utime drop swap - ;
: b-copied ( n -- us ) utime drop swap 0 do w-copied ax oy {M} {K} matvec-q4-q8 loop utime drop swap - ;
: run-all ( -- )
  matvec-reset
  20 b-mapped drop
  {samples} 0 do ." R mapped_fused4 1 {iters_1t} " {iters_1t} b-mapped . obs f. cr loop
  20 b-copied drop
  {samples} 0 do ." R copied_fused4 1 {iters_1t} " {iters_1t} b-copied . obs f. cr loop
  ['] gemv-q4-q8-forth-rowloop matvec-use
  20 b-mapped drop
  {samples} 0 do ." R mapped_rowloop 1 {iters_1t} " {iters_1t} b-mapped . obs f. cr loop
  matvec-reset
  4 matvec-parallel-on ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel
  20 b-mapped drop
  {samples} 0 do ." R mapped_fused4 4 {iters_4t} " {iters_4t} b-mapped . obs f. cr loop
  20 b-copied drop
  {samples} 0 do ." R copied_fused4 4 {iters_4t} " {iters_4t} b-copied . obs f. cr loop
  matvec-parallel-off matvec-reset ;
run-all brain-close bye
"""
            pr_r = subprocess.run(["gforth-fast", "-e", sc_rep], capture_output=True, text=True, env=env, timeout=120, check=True)
            sidx: Dict[Tuple[str, int], int] = {}
            for ln in pr_r.stdout.strip().splitlines():
                parts = ln.split()
                if not parts or parts[0] != "R":
                    continue
                bn, nw, it, us = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
                s = sidx.get((bn, nw), 0)
                sidx[(bn, nw)] = s + 1
                raw.append(dict(benchmark=f"real_gemv_{bn}_ns", model=SMOL_MODEL.name, tensor=tname, workers=nw, sample=s, iterations=it, ns_per_op=1000.0 * us / it))

            # 3. Pinned GGML persistent threadpool on identical tensor bytes (1T and 4T)
            wp = (ct.c_void_p * 1)(w_arr.ctypes.data)
            xp_c = (ct.c_void_p * 1)(x_arr.ctypes.data)
            y_c = np.zeros(M, dtype=np.float32)
            yp_c = y_c.ctypes.data_as(ct.POINTER(ct.c_float))
            for nw, it in ((1, iters_1t), (4, iters_4t)):
                gp = ggml_mt.ggml_mt_plan_create(M, K, nw, 0)
                try:
                    ggml_mt.timed_batch_ggml_mt(gp, wp, xp_c, yp_c, M, 1, 20)
                    for s in range(samples):
                        ns = ggml_mt.timed_batch_ggml_mt(gp, wp, xp_c, yp_c, M, 1, it)
                        raw.append(dict(benchmark="real_gemv_ggml_q8_ns", model=SMOL_MODEL.name, tensor=tname, workers=nw, sample=s, iterations=it, ns_per_op=ns))
                finally:
                    ggml_mt.ggml_mt_plan_destroy(gp)
            print(f"[gemv] completed real tensor {tname} ({M}x{K})", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str, str, int], List[float]] = {}
    it_map: Dict[Tuple[str, str, str, int], int] = {}
    for r in raw:
        key = (str(r["benchmark"]), str(r["model"]), str(r["tensor"]), int(r["workers"]))
        groups.setdefault(key, []).append(float(r["ns_per_op"]))
        it_map[key] = int(r["iterations"])
    out = []
    for key, vals in sorted(groups.items()):
        s = sorted(vals)
        med = st.median(s)
        q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
        out.append(dict(
            benchmark=key[0], model=key[1], tensor=key[2], workers=key[3],
            samples=len(s), iterations=it_map[key],
            median_ns=med, min_ns=s[0], max_ns=s[-1], iqr_ns=q[2] - q[0],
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

    raw_load, res_rows = measure_loading_and_lookup(args.samples)
    raw_gemv = measure_real_tensor_gemv(args.samples)
    all_raw = raw_load + raw_gemv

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
        "primary_real_model": {
            "path": str(SMOL_MODEL),
            "sha256": sha256_file(SMOL_MODEL),
            "source": "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_0.gguf",
            "license": "Apache-2.0 (derived from HuggingFaceTB/SmolLM2-135M-Instruct)",
        },
        "resource_measurements": res_rows,
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    print(f"\nDONE! Saved {len(all_raw)} raw samples to {OUT}. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
