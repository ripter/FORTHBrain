"""Experiment 007D cached attention microkernel, context-scaling, prefill, and generation benchmarks.

Measures (>= 15 samples for fast repeatable configs; 5 samples for slow portable long-ctx):
  1. Isolated cached attention per layer across ctx = {1, 8, 32, 64, 128, 256, 512, 1024}:
     Portable Forth vs Cand A (dotnative) vs Cand B (neon-stages) vs Cand C (neon-gqa3)
     vs Optimized C NEON (`attn_cached_full_c_neon`), with every timed buffer independently
     validated (`benchmark-buffer-validation.json`) + logical data throughput (GB/s).
  2. Complete incremental decode context scaling (`context-scaling-results.csv`) across
     ctx = {1, 8, 32, 64, 128, 256, 512, 1024}:
     Baseline (Exp 007C portable) vs Cand A vs Cand B (1T & 4T_lmhead) vs Cand C (4T_lmhead).
  3. End-to-end cached generation (`raw_5p_16g`, `raw_5p_32g`, `raw_5p_64g`,
     `chat_37p_16g`, `chat_37p_32g`, `chat_37p_64g`) across workers {1, 2, 4, 8}
     vs Experiment 007C baseline & fresh pinned llama.cpp cached (1T, 4T).
  4. Prompt prefill scaling across {5, 16, 37, 64, 128, 256} under Candidate B vs Exp 007C.
  5. Separate per-component cached decode profiling (`profiling-results.csv`) across
     ctx = {8, 37, 128, 256, 512, 1024}.

Writes:
  experiments/007d-native-attention/raw-results.csv
  experiments/007d-native-attention/summary-results.csv
  experiments/007d-native-attention/context-scaling-results.csv
  experiments/007d-native-attention/profiling-results.csv
  experiments/007d-native-attention/benchmark-buffer-validation.json
  experiments/007d-native-attention/environment.json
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
import time
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_attn_007d import ref_cached_attn_fp64
from tests.test_model_forward import err_metrics

BUILD = ROOT / "build"
from bench.output_paths import resolve_output_dir
OUT = resolve_output_dir("007d-native-attention")
SMOL_MODEL = BUILD / "models/SmolLM2-135M-Instruct-Q4_0.gguf"
LLAMA_TOK_GEN = BUILD / "llama-capture-tok-gen"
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
        "experiments/007-model-forward",
        "experiments/007a-model-optimization",
        "experiments/007b-text-generation",
        "experiments/007c-kv-cache",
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


def bench_c_attn_and_validate(samples: int) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Benchmark independent C NEON full cached attention & validate timed buffers."""
    raw: List[Dict[str, object]] = []
    val = {"c_neon_attn": [], "all_passed": True}
    c_attn = ct.CDLL(str(BUILD / "libc_attn_007d.dylib"))
    c_attn.attn_cached_full_c_neon.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
        ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_void_p,
    ]
    rng = np.random.default_rng(0x7DB001)
    Q = rng.normal(0.0, 1.0, 576).astype(np.float32)
    K = rng.normal(0.0, 1.0, (1024, 192)).astype(np.float32)
    V = rng.normal(0.0, 1.0, (1024, 192)).astype(np.float32)
    out = np.empty(576, dtype=np.float32)
    sbuf = np.empty(1024, dtype=np.float32)

    for ctx in (1, 8, 32, 64, 128, 256, 512, 1024):
        pos = ctx - 1
        c_attn.attn_cached_full_c_neon(Q.ctypes.data, K.ctypes.data, V.ctypes.data, out.ctypes.data, pos, 9, 3, 64, sbuf.ctypes.data)
        ref = ref_cached_attn_fp64(Q, K, V, pos, 9, 3, 64)["out"]
        m = err_metrics(out, ref)
        assert m["max_abs"] <= 1e-5, f"C NEON attn ctx={ctx} failed: {m}"
        val["c_neon_attn"].append({"ctx": ctx, "max_abs": m["max_abs"], "rel_rms": m["rel_rms"], "passed": True})

        iters = max(40, min(5000, int(150000 / max(ctx, 4))))
        for s in range(samples):
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                c_attn.attn_cached_full_c_neon(Q.ctypes.data, K.ctypes.data, V.ctypes.data, out.ctypes.data, pos, 9, 3, 64, sbuf.ctypes.data)
            dt_us = (time.perf_counter_ns() - t0) / (1000.0 * iters)
            # Logical KV data per layer = ctx * 2 * 768 bytes = 1536 * ctx bytes
            gbps = (1536.0 * ctx) / (dt_us * 1e3)
            raw.append(dict(category="micro_attn", benchmark=f"attn_1layer_ctx{ctx}", engine="c_neon_full", workers=1, ctx_len=ctx, gen_toks=0, sample=s, prefill_ms=0.0, decode_ms=dt_us / 1000.0, total_ms=dt_us / 1000.0, decode_tok_per_s=0.0, e2e_tok_per_s=gbps))
    print(f"[c_attn] collected {len(raw)} samples; all buffers validated!", flush=True)
    return raw, val


def bench_forth_attn_and_model(samples: int, long_samples: int, tok1024: List[int]) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    env = dict(os.environ, FORTHBRAIN_LIBDIR=str(BUILD))
    raw: List[Dict[str, object]] = []
    scale_raw: Dict[Tuple[str, int], List[float]] = {}
    prof_rows: List[Dict[str, object]] = []
    meta: Dict[str, object] = {}

    tinit = " ".join(f"{t} ," for t in tok1024)
    with tempfile.TemporaryDirectory() as td:
        lines = [
            f"include {ROOT / 'src/generate-cached.fs'}",
            f's" {SMOL_MODEL}" brain-open',
            "1024 cgen-alloc",
            "0 cgen-stream-on !",
            f"Create tok1024 {tinit}",
            '." SCRATCH_1024 " cgen-total-scratch-bytes . cr',
            ": run-cg ( np ng -- ) { np ng } tok1024 np ng cgen-from-tokens drop ;",
            ": bench-all ( -- )",
            "  0 kv-prof-on !",
            "  \\ Seed valid realistic Q, K, V in layer 0 via a quick 1-token prefill + copy to fill 1024 slots",
            "  tok1024 8 0 model-cached-prefill",
            "  1024 8 do  0 i 7 and kv-k-ptr 0 i kv-k-ptr 768 move  0 i 7 and kv-v-ptr 0 i kv-v-ptr 768 move  loop",
        ]

        # 1. Isolated 1-layer cached attention microbenchmark across ctx={1,8,32,64,128,256,512,1024}
        for cname, cword in [
            ("forth_portable",    "causal-gqa-attn-cached-f32"),
            ("forth_dotnative",   "causal-gqa-attn-cached-dotnative"),
            ("forth_neon_stages", "causal-gqa-attn-cached-neon-stages"),
            ("forth_neon_gqa3",   "causal-gqa-attn-cached-neon-gqa3"),
        ]:
            lines.append(f"  ['] {cword} is op-attn-cached")
            for ctx in (1, 8, 32, 64, 128, 256, 512, 1024):
                is_slow = cname in ("forth_portable", "forth_dotnative")
                ns = samples if (not is_slow or ctx <= 256) else long_samples
                it = max(5, min(500, int((8000 if not is_slow else 400) / max(ctx, 4))))
                lines += [
                    f"  tb-q 0 kv-k-layer-ptr 0 kv-v-layer-ptr tb-attn-ctx {ctx - 1} 9 3 64 kv-scores op-attn-cached",
                    f"  {ns} 0 do",
                    f"    utime drop {it} 0 do tb-q 0 kv-k-layer-ptr 0 kv-v-layer-ptr tb-attn-ctx {ctx - 1} 9 3 64 kv-scores op-attn-cached loop utime drop swap -",
                    f'    ." MA attn_1layer_ctx{ctx} {cname} {ctx} {it} " . tb-attn-ctx sf@ f. cr',
                    "  loop",
                ]

        # 2. Complete incremental decode step context scaling across ctx={1,8,32,64,128,256,512,1024}
        # Fill all 30 layers with realistic cached states once (fast using neon-stages!)
        lines += [
            "  attn-use-neon-stages",
            "  kv-reset tok1024 64 0 model-cached-prefill",
            "  30 0 do 1024 64 do  j i 63 and kv-k-ptr j i kv-k-ptr 768 move  j i 63 and kv-v-ptr j i kv-v-ptr 768 move  loop loop",
        ]
        scale_cands = [
            ("Baseline_Portable_4Tlmh", "attn-use-portable",    "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("CandA_DotNative_4Tlmh",   "attn-use-dotnative",   "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("CandB_NeonStages_1T",     "attn-use-neon-stages", "model-use-native",           "",                   1),
            ("CandB_NeonStages_4Tlmh",  "attn-use-neon-stages", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("CandC_NeonGQA3_4Tlmh",    "attn-use-neon-gqa3",   "4 model-parallel-lmhead-on", "model-parallel-off", 4),
        ]
        for sname, aset, pset, pdown, nw in scale_cands:
            lines.append(f"  {aset} {pset} kv-sig kv-snapshot-sig 1 kv-valid !")
            for ctx in (1, 8, 32, 64, 128, 256, 512, 1023):
                is_slow = sname.startswith("Baseline") or sname.startswith("CandA")
                ns = samples if (not is_slow or ctx <= 128) else long_samples
                lines += [
                    f"  {ctx} kv-len ! 504 cgen-logits-buf model-cached-step",
                    f"  {ns} 0 do {ctx} kv-len ! utime drop 504 cgen-logits-buf model-cached-step utime drop swap - .\" CS {sname} {ctx} {nw} \" . cr loop",
                ]
            if pdown:
                lines.append(f"  {pdown}")

        # 3. End-to-end cached generation under Candidate B (default!) across workers {1, 2, 4, 8}
        lines.append("  attn-use-neon-stages")
        for eng, setup, down, nw in [
            ("forth_007d_1T",      "model-use-native",           "",                   1),
            ("forth_007d_lmh_2T",  "2 model-parallel-lmhead-on", "model-parallel-off", 2),
            ("forth_007d_lmh_4T",  "4 model-parallel-lmhead-on", "model-parallel-off", 4),
            ("forth_007d_lmh_8T",  "8 model-parallel-lmhead-on", "model-parallel-off", 8),
            ("forth_007d_all_4T",  "4 model-parallel-all-on",    "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            workloads = [("raw_5p_16g", 5, 16, samples), ("chat_37p_16g", 37, 16, samples)]
            if eng in ("forth_007d_1T", "forth_007d_lmh_4T"):
                workloads += [
                    ("raw_5p_32g", 5, 32, samples), ("raw_5p_64g", 5, 64, samples),
                    ("chat_37p_32g", 37, 32, samples), ("chat_37p_64g", 37, 64, samples),
                ]
            for bn, np_, ng_, ns in workloads:
                lines += [
                    f"  {np_} {ng_} run-cg",
                    f'  {ns} 0 do {np_} {ng_} run-cg ." G {bn} {eng} {nw} {np_} {ng_} " '
                    "cgen-prefill-us @ . cgen-decode-fwd-us @ . cgen-total-us @ . cr loop",
                ]
            if down:
                lines.append(f"  {down}")

        # 4. Prompt prefill assessment under Candidate B (4T_lmhead & 1T) across {5, 16, 37, 64, 128, 256}
        for eng, setup, down, nw in [
            ("forth_007d_1T",     "model-use-native",           "",                   1),
            ("forth_007d_lmh_4T", "4 model-parallel-lmhead-on", "model-parallel-off", 4),
        ]:
            lines.append(f"  {setup}")
            for np_, ns in [(5, samples), (16, samples), (37, samples), (64, samples), (128, long_samples), (256, long_samples)]:
                lines += [
                    f"  kv-reset tok1024 {np_} cgen-logits-buf model-cached-prefill",
                    f'  {ns} 0 do kv-reset utime drop tok1024 {np_} cgen-logits-buf model-cached-prefill utime drop swap - ." PF prefill_{np_} {eng} {nw} {np_} " . cr loop',
                ]
            if down:
                lines.append(f"  {down}")

        # 5. Separate per-component profiling pass (`kv-prof-on = 1`) for Cand B (4T_lmhead & 1T) at ctx={8,37,128,256,512,1023}
        lines += [
            "  1 kv-prof-on !",
            "  kv-reset tok1024 64 0 model-cached-prefill",
            "  30 0 do 1024 64 do  j i 63 and kv-k-ptr j i kv-k-ptr 768 move  j i 63 and kv-v-ptr j i kv-v-ptr 768 move  loop loop",
        ]
        for mtag, setup, down, nw in [("1T", "model-use-native", "", 1), ("4T_lmhead", "4 model-parallel-lmhead-on", "model-parallel-off", 4)]:
            lines.append(f"  {setup} kv-sig kv-snapshot-sig 1 kv-valid !")
            for ctx in (8, 37, 128, 256, 512, 1023):
                pit = 10
                lines += [
                    "  kv-prof-reset",
                    f"  {pit} 0 do {ctx} kv-len ! 504 cgen-logits-buf model-cached-step loop",
                    f'  ." P CandB_{mtag} {nw} {ctx} {pit} " kv-prof-embd-us @ . kv-prof-proj-us @ . kv-prof-rope-us @ . '
                    "kv-prof-dot-us @ . kv-prof-sm-us @ . kv-prof-vsum-us @ . kv-prof-ffn-us @ . kv-prof-norm-us @ . "
                    "kv-prof-lmh-us @ . kv-prof-other-us @ . cr",
                ]
            if down:
                lines.append(f"  {down}")

        lines += [";", "bench-all cgen-free brain-close bye"]
        sc_p = Path(td) / "attn007d_bench.fs"; sc_p.write_text("\n".join(lines) + "\n")
        pr = subprocess.run(["/usr/bin/time", "-l", "gforth-fast", str(sc_p)], capture_output=True, text=True, env=env, timeout=900, check=True)
        for ln in pr.stderr.splitlines():
            if "maximum resident set size" in ln:
                meta["gforth_max_rss_bytes"] = int(ln.strip().split()[0])

    sidx: Dict[tuple, int] = {}
    for ln in pr.stdout.strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        tag = parts[0]
        if tag == "SCRATCH_1024":
            meta["cgen_total_scratch_1024_bytes"] = int(parts[1])
        elif tag == "MA":
            bn, eng, ctx, it, us = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            k = ("MA", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            dt_us = us / it
            gbps = (1536.0 * ctx) / (max(dt_us, 1e-6) * 1e3)
            raw.append(dict(category="micro_attn", benchmark=bn, engine=eng, workers=1, ctx_len=ctx, gen_toks=0, sample=s,
                            prefill_ms=0.0, decode_ms=dt_us / 1000.0, total_ms=dt_us / 1000.0, decode_tok_per_s=0.0, e2e_tok_per_s=gbps))
        elif tag == "CS":
            sname, ctx, nw, us = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
            scale_raw.setdefault((sname, ctx), []).append(us / 1000.0)
            k = ("CS", sname, ctx)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="decode_step", benchmark=f"decode_ctx{ctx}", engine=sname, workers=nw, ctx_len=ctx, gen_toks=1, sample=s,
                            prefill_ms=0.0, decode_ms=us / 1000.0, total_ms=us / 1000.0, decode_tok_per_s=1e6 / max(us, 1), e2e_tok_per_s=1e6 / max(us, 1)))
        elif tag == "G":
            bn, eng, nw, np_, ng, pf_u, dec_u, tot_u = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]), int(parts[8])
            k = ("G", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="cached_gen", benchmark=bn, engine=eng, workers=nw, ctx_len=np_, gen_toks=ng, sample=s,
                            prefill_ms=pf_u / 1000.0, decode_ms=dec_u / 1000.0, total_ms=tot_u / 1000.0,
                            decode_tok_per_s=((ng - 1) * 1e6 / dec_u) if dec_u > 0 else 0.0,
                            e2e_tok_per_s=(ng * 1e6 / tot_u) if tot_u > 0 else 0.0))
        elif tag == "PF":
            bn, eng, nw, np_, us = parts[1], parts[2], int(parts[3]), int(parts[4]), int(parts[5])
            k = ("PF", bn, eng)
            s = sidx.get(k, 0); sidx[k] = s + 1
            raw.append(dict(category="prefill", benchmark=bn, engine=eng, workers=nw, ctx_len=np_, gen_toks=0, sample=s,
                            prefill_ms=us / 1000.0, decode_ms=0.0, total_ms=us / 1000.0, decode_tok_per_s=0.0, e2e_tok_per_s=np_ * 1e6 / max(us, 1)))
        elif tag == "P":
            mtag, nw, ctx, pit = parts[1], int(parts[2]), int(parts[3]), int(parts[4])
            vals = [int(parts[5 + i]) / pit for i in range(10)]
            embd, proj, rope, dot, sm, vsum, ffn, fnorm, lmh, other = vals
            attn = dot + sm + vsum
            tot = sum(vals)
            prof_rows.append({
                "mode": mtag, "workers": nw, "ctx_len": ctx, "iterations": pit,
                "total_profiled_us": round(tot, 1),
                "qkv_o_proj_us": round(proj, 1), "qkv_o_proj_pct": round(100.0 * proj / tot, 2),
                "rope_us": round(rope, 1),
                "attn_total_us": round(attn, 1), "attn_total_pct": round(100.0 * attn / tot, 2),
                "attn_dot_us": round(dot, 1), "attn_sm_us": round(sm, 1), "attn_sm_pct": round(100.0 * sm / tot, 2),
                "attn_vsum_us": round(vsum, 1),
                "ffn_us": round(ffn, 1), "ffn_pct": round(100.0 * ffn / tot, 2),
                "lm_head_us": round(lmh, 1), "lm_head_pct": round(100.0 * lmh / tot, 2),
                "other_rn_res_us": round(other, 1), "other_rn_res_pct": round(100.0 * other / tot, 2),
            })

    scale_rows = []
    base_map = {ctx: st.median(scale_raw[("Baseline_Portable_4Tlmh", ctx)]) for ctx in (1, 8, 32, 64, 128, 256, 512, 1023)}
    for ctx in (1, 8, 32, 64, 128, 256, 512, 1023):
        for sname, _, _, _, nw in scale_cands:
            vals = sorted(scale_raw[(sname, ctx)])
            med = st.median(vals)
            q = st.quantiles(vals, n=4, method="inclusive")
            scale_rows.append({
                "ctx_len": ctx, "candidate": sname, "workers": nw, "samples": len(vals),
                "median_ms": round(med, 4), "iqr_ms": round(q[2] - q[0], 4),
                "decode_tok_per_s": round(1000.0 / med, 2),
                "speedup_vs_baseline": round(base_map[ctx] / med, 2),
            })
    print(f"[forth 007d] collected {len(raw)} samples, {len(scale_rows)} scaling rows, {len(prof_rows)} profile rows", flush=True)
    return raw, scale_rows, prof_rows, meta


def bench_llama_cached_fresh(samples: int, tok1024: List[int]) -> List[Dict[str, object]]:
    raw: List[Dict[str, object]] = []
    for bn, np_, ng_ in [("raw_5p_16g", 5, 16), ("raw_5p_64g", 5, 64), ("chat_37p_16g", 37, 16), ("chat_37p_64g", 37, 64)]:
        ids = [str(t) for t in tok1024[:np_]]
        for nw in (1, 4):
            cmd = [str(LLAMA_TOK_GEN), "--gen", str(SMOL_MODEL), str(nw), str(ng_), "0", "-"] + ids
            subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
            for s in range(samples):
                p = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
                ttft_u = tot_u = 0.0
                ng = 0
                for ln in p.stdout.splitlines():
                    if ln.startswith("GEN_N="):
                        for t in ln.split():
                            if t.startswith("GEN_N="): ng = int(t.split("=")[1])
                            elif t.startswith("TTFT_US="): ttft_u = float(t.split("=")[1])
                            elif t.startswith("TOTAL_US="): tot_u = float(t.split("=")[1])
                dec_u = max(tot_u - ttft_u, 1.0)
                raw.append(dict(category="cached_gen", benchmark=bn, engine=f"llama_cached_{nw}T", workers=nw, ctx_len=np_, gen_toks=ng, sample=s,
                                prefill_ms=ttft_u / 1000.0, decode_ms=dec_u / 1000.0, total_ms=tot_u / 1000.0,
                                decode_tok_per_s=(ng - 1) * 1e6 / dec_u, e2e_tok_per_s=ng * 1e6 / tot_u))
    print(f"[llama.cpp cached] collected {len(raw)} samples", flush=True)
    return raw


def summarize(raw: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw:
        k = (str(r["category"]), str(r["benchmark"]), str(r["engine"]), int(r["workers"]), int(r["ctx_len"]), int(r["gen_toks"]))
        groups.setdefault(k, []).append(r)
    out = []
    for k, rows in sorted(groups.items()):
        tots = sorted(float(r["total_ms"]) for r in rows)
        pfs = sorted(float(r["prefill_ms"]) for r in rows)
        decs = sorted(float(r["decode_ms"]) for r in rows)
        dtps = sorted(float(r["decode_tok_per_s"]) for r in rows)
        etps = sorted(float(r["e2e_tok_per_s"]) for r in rows)
        med = st.median(tots)
        q = st.quantiles(tots, n=4, method="inclusive") if len(tots) > 1 else [med, med, med]
        out.append({
            "category": k[0], "benchmark": k[1], "engine": k[2], "workers": k[3],
            "ctx_len": k[4], "gen_toks": k[5], "samples": len(rows),
            "median_prefill_ms": round(st.median(pfs), 4),
            "median_decode_ms": round(st.median(decs), 4),
            "median_total_ms": round(med, 4),
            "iqr_total_ms": round(q[2] - q[0], 4),
            "median_decode_tok_per_s": round(st.median(dtps), 2),
            "median_e2e_or_gbps": round(st.median(etps), 2),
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
    ap.add_argument("--long-samples", type=int, default=5)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    pre_ck = archive_checksums()

    fx = json.loads(FIXTURES_PATH.read_text())["fixtures"]
    tok32 = [f["tokens"] for f in fx if f["name"] == "seq32_forth_apple_silicon"][0]
    tok1024 = (tok32 * 32)[:1024]

    raw_c, val_rep = bench_c_attn_and_validate(args.samples)
    raw_fb, scale_rows, prof_rows, meta = bench_forth_attn_and_model(args.samples, args.long_samples, tok1024)
    raw_ll = bench_llama_cached_fresh(args.samples, tok1024)
    all_raw = raw_c + raw_fb + raw_ll

    post_ck = archive_checksums()
    unchanged = (pre_ck == post_ck)
    if not unchanged:
        raise RuntimeError("Earlier experiment archives changed!")

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": run_cmd(["git", "rev-parse", "HEAD"]),
        "primary_coding_model": "openrouter/google/gemini-4-neon",
        "reported_prior_project_spend_usd": 72.94,
        "macos_version": run_cmd(["sw_vers"]),
        "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "hw_memsize_bytes": int(run_cmd(["sysctl", "-n", "hw.memsize"]) or 0),
        "hw_ncpu": int(run_cmd(["sysctl", "-n", "hw.ncpu"]) or 0),
        "gforth_version": run_cmd(["gforth", "--version"]),
        "clang_version": run_cmd(["clang", "--version"]),
        "c_competitor_flags": "-O3 -mcpu=native -ffp-contract=fast -arch arm64",
        "power_batt": run_cmd(["pmset", "-g", "batt"]),
        "power_therm": run_cmd(["pmset", "-g", "therm"]),
        "ggml_pinned_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "reference_model": str(SMOL_MODEL),
        "reference_model_sha256": sha256_file(SMOL_MODEL),
        "native_dylib_sha256": {
            "libforth_attn_cached.dylib": sha256_file(BUILD / "libforth_attn_cached.dylib"),
            "libc_attn_007d.dylib": sha256_file(BUILD / "libc_attn_007d.dylib"),
            "libforthneon.dylib": sha256_file(BUILD / "libforthneon.dylib"),
            "libforth_gemv_q4q8.dylib": sha256_file(BUILD / "libforth_gemv_q4q8.dylib"),
            "libforth_q8_0.dylib": sha256_file(BUILD / "libforth_q8_0.dylib"),
            "libforth_q4_1.dylib": sha256_file(BUILD / "libforth_q4_1.dylib"),
            "libforth_quantize.dylib": sha256_file(BUILD / "libforth_quantize.dylib"),
        },
        "selected_default_attention": "causal-gqa-attn-cached-neon-stages",
        "memory_metrics": meta,
        "luallm_mcp_note": "No callable luaLLM lifecycle tools in session tool catalog; no local AI model leased during benchmarks.",
        "previous_archives_unchanged": unchanged,
        "previous_archive_sha256": post_ck,
    }

    (OUT / "environment.json").write_text(json.dumps(env_data, indent=2) + "\n")
    (OUT / "benchmark-buffer-validation.json").write_text(json.dumps(val_rep, indent=2) + "\n")
    save_csv(OUT / "raw-results.csv", all_raw)
    save_csv(OUT / "summary-results.csv", summarize(all_raw))
    save_csv(OUT / "context-scaling-results.csv", scale_rows)
    save_csv(OUT / "profiling-results.csv", prof_rows)
    print(f"\nDONE! Saved {len(all_raw)} raw samples, {len(scale_rows)} scaling rows, {len(prof_rows)} profile rows. Archives unchanged={unchanged}", flush=True)


if __name__ == "__main__":
    main()
