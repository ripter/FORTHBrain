#!/usr/bin/env python3
"""R003.G.2A — modeled total vsum execution time per whole-model workload.

Computes the exact graph=4 vsum dispatch schedule for each 27B/0.8B benchmark
workload (prefill chunks of batch<=32 and 47 committed decode steps, one dispatch
per GPU full-attention block per forward) and measures the production incumbent
and optimized kernel GPU time for every distinct (B, slot0) call shape on the
production shader. Total vsum time is the shape-weighted sum times the GPU
full-attention layer count. This is an isolated-kernel schedule model (not
per-dispatch hardware counters); it is combined with measured whole-engine GPU
active time in PERFORMANCE-ANALYSIS.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402
import host_conditions  # noqa: E402

SHADER = EXP / "metal/kernels.metal"
POISON = 0x7FC0BEEF
WORKLOAD_PROMPTS = {
    "27b": {"w3_short": 55, "card185": 166, "long512": 547, "long1200": 1352},
    "08b": {"w3_short": 55, "card185": 166, "long512": 547},
}
SHAPES = {
    "27b": {"nh": 24, "nkv": 4, "hd": 256, "gpu_layers": 16},
    "08b": {"nh": 8, "nkv": 2, "hd": 256, "gpu_layers": 3},
}
CAP = 4096
BATCH = 32
DECODE_STEPS = 47


def schedule(prompt_len: int) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    start = 0
    while start < prompt_len:
        B = min(BATCH, prompt_len - start)
        counts[(B, start)] = counts.get((B, start), 0) + 1
        start += B
    for j in range(DECODE_STEPS):
        key = (1, prompt_len + j)
        counts[key] = counts.get(key, 0) + 1
    return counts


def make_fixture(B, nh, nkv, hd, slot0, seed):
    rng = np.random.default_rng(seed)
    qdim, kvdim = nh * hd, nkv * hd
    rows = B * nh
    probs = np.full((rows, CAP), POISON, dtype=np.uint32)
    for r in range(rows):
        b = r // nh
        nv = slot0 + b + 1
        x = np.abs(rng.standard_normal(nv)).astype(np.float32)
        s = float(np.sum(x, dtype=np.float64))
        if s > 0:
            x = (x / np.float32(s)).astype(np.float32)
        probs[r, :nv] = x.view(np.uint32)
    v = np.full((CAP, kvdim), POISON, dtype=np.uint32)
    vf = (rng.standard_normal((slot0 + B, kvdim)) * 0.7).astype(np.float32)
    v[:slot0 + B] = vf.view(np.uint32)
    return probs, v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "vsum-time-model.json"))
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    ctx = MetalContext()
    lib = ctx.library(SHADER.read_text())
    p_inc = ctx.pipeline(lib, "r4d_attn_vsum_f32_exact")
    p_opt = ctx.pipeline(lib, "r4d_attn_vsum_f32_exact_perdim")
    shape_cache = {}
    all_shapes = {}
    for tag, wls in WORKLOAD_PROMPTS.items():
        s = set()
        for P in wls.values():
            s.update(schedule(P).keys())
        all_shapes[tag] = sorted(s)
    for tag, shapes in all_shapes.items():
        nh, nkv, hd = SHAPES[tag]["nh"], SHAPES[tag]["nkv"], SHAPES[tag]["hd"]
        qdim, kvdim = nh * hd, nkv * hd
        groups = (hd + 63) // 64
        for (B, slot0) in shapes:
            probs, v = make_fixture(B, nh, nkv, hd, slot0, 9000 + B * 131 + slot0)
            pbuf = ctx.buffer(probs.nbytes + 64, np.ascontiguousarray(probs).tobytes())
            vbuf = ctx.buffer(v.nbytes + 64, np.ascontiguousarray(v).tobytes())
            out_inc = ctx.buffer(B * qdim * 4 + 64)
            out_opt = ctx.buffer(B * qdim * 4 + 64)
            params = pack_u32s(B, nh, nkv, hd, qdim, kvdim, CAP, slot0, groups, 0, 0, 0)
            bufs_inc = [(pbuf.handle, 0), (vbuf.handle, 0), (out_inc.handle, 0)]
            bufs_opt = [(pbuf.handle, 0), (vbuf.handle, 0), (out_opt.handle, 0)]
            def bench(pipe, bufs, grid):
                ctx.dispatch(pipe, bufs, params, grid, (32, 1, 1))
                g = []
                for _ in range(args.reps):
                    g.append(ctx.dispatch(pipe, bufs, params, grid, (32, 1, 1))["gpu_ms"])
                return {
                    "gpu_ms_median": statistics.median(g),
                    "gpu_ms_min": min(g), "gpu_ms_max": max(g), "samples": g,
                }
            ti = bench(p_inc, bufs_inc, (groups, B * nh, 1))
            to = bench(p_opt, bufs_opt, (hd, B * nh, 1))
            ctx.dispatch(p_inc, bufs_inc, params, (groups, B * nh, 1), (32, 1, 1))
            ctx.dispatch(p_opt, bufs_opt, params, (hd, B * nh, 1), (32, 1, 1))
            inc_w = np.frombuffer(out_inc.read(B * qdim * 4), dtype=np.uint32)
            opt_w = np.frombuffer(out_opt.read(B * qdim * 4), dtype=np.uint32)
            diffs = int(np.count_nonzero(inc_w != opt_w))
            shape_cache[(tag, B, slot0)] = {
                "shape": {"B": B, "slot0": slot0, "L_max": slot0 + B},
                "incumbent": ti, "optimized": to,
                "bit_differences": diffs,
            }
            for b in (pbuf, vbuf, out_inc, out_opt):
                ctx.lib.fbm_buffer_release(b.handle)
                if b in ctx._buffers:
                    ctx._buffers.remove(b)
        print(f"measured {tag} unique shapes={len(shapes)}", flush=True)

    # Load measured whole-engine summary if available for share calculation.
    llm_path = EV / "whole-engine-bench.json"
    bench = json.loads(llm_path.read_text()) if llm_path.exists() else {}
    gpu_exec_med = {}
    for key, blk in (bench.get("summary") or {}).items():
        # key model/workload/engine
        parts = key.split("/")
        if len(parts) == 3:
            gpu_exec_med[(parts[0], parts[1], parts[2])] = blk.get("gpu_exec_ms", {}).get("median")
    results = {}
    for tag, wls in WORKLOAD_PROMPTS.items():
        layers = SHAPES[tag]["gpu_layers"]
        for wl, P in wls.items():
            counts = schedule(P)
            prefill_shapes = {k: n for k, n in counts.items() if k[0] > 1 or k[1] < P}
            decode_shapes = {k: n for k, n in counts.items() if k[0] == 1 and k[1] >= P}
            total_inc = 0.0
            total_opt = 0.0
            pre_inc = pre_opt = dec_inc = dec_opt = 0.0
            for (B, slot0), n in counts.items():
                sc = shape_cache[(tag, B, slot0)]
                ti = sc["incumbent"]["gpu_ms_median"] * n * layers
                to = sc["optimized"]["gpu_ms_median"] * n * layers
                total_inc += ti
                total_opt += to
                if (B, slot0) in decode_shapes:
                    dec_inc += ti
                    dec_opt += to
                else:
                    pre_inc += ti
                    pre_opt += to
            g_inc = gpu_exec_med.get((tag, wl, "metal_g4_inc"))
            g_opt = gpu_exec_med.get((tag, wl, "metal_g4_opt"))
            rec = {
                "prompt_tokens": P,
                "decode_steps": DECODE_STEPS,
                "gpu_layers": layers,
                "vsum_dispatches": layers * sum(counts.values()),
                "prefill_chunks": sum(1 for k in counts if k[1] < P),
                "modeled_vsum_gpu_ms": {
                    "incumbent": round(total_inc, 4),
                    "optimized": round(total_opt, 4),
                    "incumbent_prefill": round(pre_inc, 4),
                    "incumbent_decode": round(dec_inc, 4),
                    "optimized_prefill": round(pre_opt, 4),
                    "optimized_decode": round(dec_opt, 4),
                    "speedup": round(total_inc / total_opt, 3) if total_opt else None,
                },
                "measured_whole_engine_gpu_exec_ms": {
                    "incumbent": g_inc, "optimized": g_opt,
                },
                "modeled_vsum_share_of_measured_gpu_exec": {
                    "incumbent": round(total_inc / g_inc, 5) if g_inc else None,
                    "optimized": round(total_opt / g_opt, 5) if g_opt else None,
                },
            }
            results[f"{tag}/{wl}"] = rec
            print(f"{tag}/{wl}: inc={total_inc:.2f}ms opt={total_opt:.2f}ms "
                  f"speedup={rec['modeled_vsum_gpu_ms']['speedup']}x "
                  f"share_inc={rec['modeled_vsum_share_of_measured_gpu_exec']['incumbent']} "
                  f"share_opt={rec['modeled_vsum_share_of_measured_gpu_exec']['optimized']}",
                  flush=True)
    doc = {
        "description": "Modeled total graph=4 vsum GPU execution time from exact dispatch schedule and shape-specific isolated production-kernel timings (not per-dispatch hardware timestamps)",
        "shader": str(SHADER.relative_to(ROOT)),
        "shader_sha256": hashlib.sha256(SHADER.read_bytes()).hexdigest(),
        "method": "For each workload: prefill chunks of batch<=32 from slot0=0 plus 47 B=1 decode steps at slot0=P..P+46; one vsum per GPU full-attention block per forward; layers=16 (27B) or 3 (0.8B eligible GPU blocks); shape timings measured on identical production shader kernels (warmup=1, reps=3, sync GPUStart/End median).",
        "shape_timings": [
            {"model": k[0], **v}
            for k, v in sorted(shape_cache.items())
        ],
        "workloads": results,
        "all_bit_differences_zero": all(v["bit_differences"] == 0 for v in shape_cache.values()),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"VSUM_TIME_MODEL all_ok={doc['all_bit_differences_zero']}")
    ctx.close()
    return 0 if doc["all_bit_differences_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
