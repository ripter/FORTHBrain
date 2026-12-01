"""Experiment 004 benchmark runner: overhead of late-bound Defer & composable wrappers.

Measures (15 samples per configuration under gforth-fast):
  1. Isolated empty-op dispatch overhead (1,000,000 calls/sample):
       direct-noop vs defer-noop vs wrap-count-noop
  2. Single-thread GEMV across representative small, medium, and large shapes
     (1x32, 64x512, 256x256, 1024x1024, 4096x4096, 14336x4096, 131072x4096):
       - direct-fused4            (direct call to gemv-q4-q8-forth-fused4)
       - defer-fused4             (replaceable matvec-q4-q8 -> gemv-q4-q8-forth-fused4)
       - defer-wrap-count         (matvec-q4-q8 -> wrap-count -> fused4)
       - defer-wrap-stats-finite  (matvec-q4-q8 -> wrap-stats -> wrap-check-finite -> fused4)
  3. Parallel GEMV (T=4 and T=8 on 1024x4096, 4096x4096, 14336x4096, 131072x4096):
       - direct-pool-gemv         (direct call to pool-gemv)
       - defer-pool-gemv          (replaceable matvec-q4-q8 -> pool-gemv)

Writes:
  experiments/004-interactive-programmability/raw-results.csv
  experiments/004-interactive-programmability/summary-results.csv
  experiments/004-interactive-programmability/environment.json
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

from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0
from tests.oracle_gemv_q4_0_q8_0 import gemv_oracle_np, gemv_row_fp32_bounds

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("004-interactive-programmability")
GGML_BASE = Path(os.environ.get("GGML_BASE_LIB", str(BUILD / "pinned-llama-build/bin/libggml-base.dylib")))

SEED = 0xF047B004

ST_SHAPES = [
    (1, 32),
    (64, 512),
    (256, 256),
    (1024, 1024),
    (4096, 4096),
    (14336, 4096),
    (131072, 4096),
]

MT_SHAPES = [
    (1024, 4096),
    (4096, 4096),
    (14336, 4096),
    (131072, 4096),
]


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


def snapshot_processes() -> Dict[str, object]:
    ps_out = run_cmd(["ps", "aux"])
    ai_lines = [
        ln for ln in ps_out.splitlines()[1:]
        if any(k in ln.lower() for k in ("llama", "ollama", "mlx", "luallm", "vllm", "lmstudio", "gforth"))
    ]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ai_or_forth_processes": ai_lines,
    }


def quantize_shape(base_lib, M: int, K: int):
    nb = K // QK4_0
    w_stride = M * nb * Q4_0_BLOCK_BYTES
    x_stride = nb * Q8_0_BLOCK_BYTES
    rng = np.random.default_rng(SEED + M * 1009 + K * 17)
    qw = np.empty(w_stride, dtype=np.uint8)
    qx = np.empty(x_stride, dtype=np.uint8)
    xf = rng.normal(0.0, 1.0, K).astype(np.float32)
    base_lib.quantize_row_q8_0_ref(xf.ctypes.data_as(ct.POINTER(ct.c_float)), qx.ctypes.data, K)
    chunk_rows = max(1, min(M, (16 * 1024 * 1024) // max(K, 1)))
    r0 = 0
    while r0 < M:
        r1 = min(M, r0 + chunk_rows)
        wf = rng.normal(0.0, 1.0, (r1 - r0) * K).astype(np.float32)
        base_lib.quantize_row_q4_0_ref(
            wf.ctypes.data_as(ct.POINTER(ct.c_float)),
            ct.c_void_p(qw.ctypes.data + r0 * nb * Q4_0_BLOCK_BYTES),
            (r1 - r0) * K,
        )
        r0 = r1
    h = hashlib.sha256()
    h.update(qw.data)
    h.update(qx.data)
    return qw, qx, h.hexdigest()


def bench_isolated_dispatch(samples: int) -> List[Dict[str, object]]:
    """Measure pure Defer & wrapper dispatch cost on an empty ( W x y M K -- ) op."""
    iters = 1000000
    sc = f"""include {ROOT / 'src/interactive-gemv.fs'}
include {ROOT / 'src/interactive-wrappers.fs'}
: noop5 ( W x y M K -- ) 2drop 2drop drop ;
: run-direct ( n -- us ) utime drop swap 0 do 0 0 0 0 32 noop5 loop utime drop swap - ;
: run-defer  ( n -- us ) utime drop swap 0 do 0 0 0 0 32 matvec-q4-q8 loop utime drop swap - ;
: bench ( -- )
  50000 run-direct drop
  {samples} 0 do ." R direct-noop 1 0 0 {iters} " {iters} run-direct . cr loop
  ['] noop5 matvec-use
  50000 run-defer drop
  {samples} 0 do ." R defer-noop 1 0 0 {iters} " {iters} run-defer . cr loop
  enable-count
  50000 run-defer drop
  {samples} 0 do ." R defer-wrap-count-noop 1 0 0 {iters} " {iters} run-defer . cr loop
  matvec-reset ;
bench bye
"""
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "disp.fs"
        p.write_text(sc)
        pr = subprocess.run(["gforth-fast", str(p)], capture_output=True, text=True, env=env, timeout=60, check=True)
    rows = []
    sidx: Dict[str, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts or parts[0] != "R":
            continue
        cand = parts[1]
        s = sidx.get(cand, 0)
        sidx[cand] = s + 1
        us = int(parts[6])
        rows.append(dict(
            candidate=cand, workers=1, M=0, K=0, sha256="", sample=s,
            iterations=iters, ns_per_op=1000.0 * us / iters, timer="Gforth utime/batch",
        ))
    return rows


def bench_shape(base_lib, M: int, K: int, samples: int, min_ms: float, do_st: bool, mt_workers: List[int]):
    qw, qx, digest = quantize_shape(base_lib, M, K)
    nb = K // QK4_0
    w_len, x_len = len(qw), len(qx)
    # Validate inputs independently once outside timed loop
    refs, sab, sae = gemv_oracle_np(memoryview(qw), memoryview(qx), M, K)
    bounds = gemv_row_fp32_bounds(nb, sab, sae)

    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        in_p = td_path / "in.bin"
        in_p.write_bytes(qw.tobytes() + qx.tobytes())
        out_p = td_path / "val.bin"

        est_1t_us = max(0.01, (M * K) / 50000.0)
        st_iters = min(500000, max(2, int((min_ms * 1000.0) / max(est_1t_us, 0.02))))
        if M >= 131072:
            st_iters = 2

        lines = [
            f"include {ROOT / 'src/interactive-gemv.fs'}",
            f"include {ROOT / 'src/interactive-wrappers.fs'}",
            f"{w_len + x_len + 64} allocate throw dup 63 + 63 invert and constant inb",
            f's" {in_p}" r/o open-file throw value fd-in',
            f"inb {w_len + x_len} fd-in read-file throw drop fd-in close-file throw",
            f"{4 * M + 64} allocate throw dup 63 + 63 invert and constant outb",
            f": call-dir-f4   ( -- ) inb inb {w_len} + outb {M} {K} gemv-q4-q8-forth-fused4 ;",
            f": call-dir-pool ( -- ) inb inb {w_len} + outb {M} {K} pool-gemv ;",
            f": call-defer    ( -- ) inb inb {w_len} + outb {M} {K} matvec-q4-q8 ;",
            f": obs-sum ( -- ) ( F: -- r ) 0e {M} 0 ?do outb i 4 * + sf@ f+ loop ;",
            ": run-dir-f4   ( iters -- ) utime drop swap 0 do call-dir-f4   loop utime drop swap - obs-sum f. . cr ;",
            ": run-dir-pool ( iters -- ) utime drop swap 0 do call-dir-pool loop utime drop swap - obs-sum f. . cr ;",
            ": run-defer    ( iters -- ) utime drop swap 0 do call-defer    loop utime drop swap - obs-sum f. . cr ;",
            # Validate output through defer-fused4 before timing
            "matvec-reset call-defer",
            f's" {out_p}" w/o create-file throw value fd-o',
            f"outb {4 * M} fd-o write-file throw fd-o close-file throw",
            ": do-bench ( -- )",
        ]

        if do_st:
            lines += [
                # 1. Direct fused4
                "  2 0 do call-dir-f4 loop",
                f'  {samples} 0 do ." R direct-fused4 1 {M} {K} {st_iters} " {st_iters} run-dir-f4 loop',
                # 2. Replaceable matvec-q4-q8 -> fused4 (instrumentation disabled)
                "  matvec-reset",
                "  2 0 do call-defer loop",
                f'  {samples} 0 do ." R defer-fused4 1 {M} {K} {st_iters} " {st_iters} run-defer loop',
                # 3. Lightweight counter wrapper
                "  enable-count",
                "  2 0 do call-defer loop",
                f'  {samples} 0 do ." R defer-wrap-count 1 {M} {K} {st_iters} " {st_iters} run-defer loop',
                "  matvec-restore",
                # 4. Composed stats + finite-check wrapper
                "  enable-check-finite enable-stats",
                "  2 0 do call-defer loop",
                f'  {samples} 0 do ." R defer-wrap-stats-finite 1 {M} {K} {st_iters} " {st_iters} run-defer loop',
                "  matvec-reset",
            ]

        for nw in mt_workers:
            mt_iters = min(50000, max(4, int((min_ms * 1000.0) / max(est_1t_us / min(nw, 5), 1.0))))
            if M >= 131072:
                mt_iters = 6
            lines += [
                f"  {nw} matvec-parallel-on",
                "  ['] gemv-q4-q8-forth-fused4 matvec-parallel-kernel",
                "  2 0 do call-dir-pool loop",
                f'  {samples} 0 do ." R direct-pool-gemv {nw} {M} {K} {mt_iters} " {mt_iters} run-dir-pool loop',
                "  2 0 do call-defer loop",
                f'  {samples} 0 do ." R defer-pool-gemv {nw} {M} {K} {mt_iters} " {mt_iters} run-defer loop',
                "  matvec-parallel-off",
                "  matvec-reset",
            ]

        lines += [";", "do-bench", "bye"]
        sc_p = td_path / "b.fs"
        sc_p.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=240, check=True)

        # Verify every output row against independent oracle
        y_got = np.frombuffer(out_p.read_bytes(), dtype="<f4")
        errs = np.abs(y_got.astype(np.float64) - refs)
        assert bool(np.all(np.isfinite(y_got)) and np.all(errs <= bounds)), f"Oracle check failed on {M}x{K}"

    rows = []
    sidx: Dict[Tuple[str, int], int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts or parts[0] != "R":
            continue
        cand = parts[1]
        nw = int(parts[2])
        iters = int(parts[5])
        us = int(parts[-1])
        s = sidx.get((cand, nw), 0)
        sidx[(cand, nw)] = s + 1
        rows.append(dict(
            candidate=cand, workers=nw, M=M, K=K, sha256=digest, sample=s,
            iterations=iters, ns_per_op=1000.0 * us / iters, timer="Gforth utime/batch",
        ))
    print(f"[done] {M:6d}x{K:<5d} st={do_st} mt={mt_workers} rows={len(rows)}", flush=True)
    return rows


def summarize(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, int, int, int], List[float]] = {}
    iters_map: Dict[Tuple[str, int, int, int], int] = {}
    for r in raw_rows:
        key = (str(r["candidate"]), int(r["workers"]), int(r["M"]), int(r["K"]))
        groups.setdefault(key, []).append(float(r["ns_per_op"]))
        iters_map[key] = int(r["iterations"])

    out = []
    for (cand, nw, M, K), vals in sorted(groups.items(), key=lambda kv: (kv[0][2]*kv[0][3], kv[0][1], kv[0][0])):
        s = sorted(vals)
        med = st.median(s)
        q = st.quantiles(s, n=4, method="inclusive") if len(s) > 1 else [med, med, med]
        out.append(dict(
            candidate=cand, workers=nw, M=M, K=K, samples=len(s),
            iterations=iters_map[(cand, nw, M, K)],
            median_ns=med, min_ns=s[0], max_ns=s[-1], iqr_ns=q[2] - q[0],
        ))

    lu = {(r["candidate"], r["workers"], r["M"], r["K"]): r["median_ns"] for r in out}
    for r in out:
        base_cand = "direct-noop" if r["M"] == 0 else ("direct-pool-gemv" if r["workers"] > 1 else "direct-fused4")
        base = lu.get((base_cand, r["workers"], r["M"], r["K"]))
        if base:
            r["ratio_vs_direct"] = r["median_ns"] / base
            r["delta_ns_vs_direct"] = r["median_ns"] - base
        else:
            r["ratio_vs_direct"] = ""
            r["delta_ns_vs_direct"] = ""
    return out


def save_csv(path: Path, rows: List[Dict[str, object]]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--min-ms", type=float, default=15.0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()
    pre_proc = snapshot_processes()

    base_lib = ct.CDLL(str(GGML_BASE))
    base_lib.quantize_row_q4_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]
    base_lib.quantize_row_q8_0_ref.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p, ct.c_int64]

    raw = bench_isolated_dispatch(args.samples)
    all_shapes = sorted(set(ST_SHAPES) | set(MT_SHAPES), key=lambda x: (x[0] * x[1], x[0]))
    for M, K in all_shapes:
        raw.extend(bench_shape(
            base_lib, M, K, args.samples, args.min_ms,
            do_st=((M, K) in ST_SHAPES),
            mt_workers=[4, 8] if (M, K) in MT_SHAPES else [],
        ))

    post_proc = snapshot_processes()
    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_status_short": run_cmd(["git", "status", "--short"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "process_snapshot_before": pre_proc,
        "process_snapshot_after": post_proc,
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", raw)
    save_csv(OUT / "summary-results.csv", summarize(raw))
    print(f"\nDONE! Saved {len(raw)} raw samples to {OUT}. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
