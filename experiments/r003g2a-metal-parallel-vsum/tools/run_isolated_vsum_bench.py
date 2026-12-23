#!/usr/bin/env python3
"""R003.G.2A Milestone 5.1 — isolated production vsum kernel benchmarks.

Compares production shader kernels r4d_attn_vsum_f32_exact (incumbent) and
r4d_attn_vsum_f32_exact_perdim (optimized) with identical inputs, output
dimensions, buffers, parameter struct, warmup/reps, and synchronous
single-dispatch timing boundary. Also records repeated group-encoded GPU
times, client-visible command times, workgroup geometry, logical traffic,
and bitwise numerical agreement.
"""
from __future__ import annotations

import argparse
import ctypes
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


def make_fixture(B, nh, nkv, hd, slot0, cap, seed):
    rng = np.random.default_rng(seed)
    rows = B * nh
    kvdim = nkv * hd
    maxvalid = slot0 + B
    probs = np.full((rows, cap), POISON, dtype=np.uint32)
    for r in range(rows):
        b = r // nh
        nv = slot0 + b + 1
        x = np.abs(rng.standard_normal(nv)).astype(np.float32)
        s = float(np.sum(x, dtype=np.float64))
        if s > 0:
            x = (x / np.float32(s)).astype(np.float32)
        probs[r, :nv] = x.view(np.uint32)
    vf = (rng.standard_normal((maxvalid, kvdim)) * 0.7).astype(np.float32)
    v = np.full((cap, kvdim), POISON, dtype=np.uint32)
    v[:maxvalid] = vf.view(np.uint32)
    return probs, v


def bench_sync(ctx, pipe, buffers, params, grid, threads, reps, warmup=2):
    for _ in range(warmup):
        ctx.dispatch(pipe, buffers, params, grid, threads)
    rows = [ctx.dispatch(pipe, buffers, params, grid, threads) for _ in range(reps)]
    def med(k): return statistics.median(r[k] for r in rows)
    def mn(k): return min(r[k] for r in rows)
    def mx(k): return max(r[k] for r in rows)
    return {
        "reps": reps, "warmup": warmup,
        "geometry": {"grid": list(grid), "threads": list(threads)},
        "gpu_ms_median": med("gpu_ms"), "gpu_ms_min": mn("gpu_ms"),
        "gpu_ms_max": mx("gpu_ms"),
        "command_ms_median": med("command_ms"), "command_ms_min": mn("command_ms"),
        "command_ms_max": mx("command_ms"),
        "wait_ms_median": med("wait_ms"), "wait_ms_min": mn("wait_ms"),
        "wait_ms_max": mx("wait_ms"),
        "encode_ms_median": med("encode_ms"),
        "commit_ms_median": med("commit_ms"),
    }


def bench_group(ctx, pipe, buffers, params, grid, threads, repeats):
    r = ctx.group_bench([{"pipe": pipe, "buffers": buffers, "params": params,
                          "grid": grid, "threads": threads}],
                        repeats=repeats, barrier_between=True, warmup=1)
    return {
        "repeats_per_command": repeats,
        "samples": r["reps"],
        "gpu_ms_per_dispatch_median": r["gpu_ms_per_repeat"],
        "gpu_ms_command_median": r["gpu_ms_median"],
        "gpu_ms_command_min": r["gpu_ms_min"],
        "gpu_ms_command_max": r["gpu_ms_max"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "isolated-vsum-bench.json"))
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    ctx = MetalContext()
    ctx.lib.fbm_pipeline_execution_width.restype = ctypes.c_uint64
    ctx.lib.fbm_pipeline_execution_width.argtypes = [ctypes.c_void_p]
    lib = ctx.library(SHADER.read_text())
    pipes = {}

    def pipe(name):
        if name not in pipes:
            pipes[name] = ctx.pipeline(lib, name)
        return pipes[name]

    # Determine pipeline properties for diagnostics.
    pipe_props = {}
    for name in ("r4d_attn_vsum_f32_exact", "r4d_attn_vsum_f32_exact_perdim"):
        h = pipe(name)
        pipe_props[name] = {
            "max_total_threads_per_threadgroup": int(ctx.lib.fbm_pipeline_max_threads(h)),
            "thread_execution_width": int(ctx.lib.fbm_pipeline_execution_width(h)),
        }

    cases = []
    specs = []
    for tag, nh, nkv in (("27b", 24, 4), ("08b", 8, 2)):
        for L in (55, 166, 547, 1352, 2048):
            specs.append((f"{tag}_decode_L{L}", tag, 1, 24 if tag == "27b" else 8,
                          nkv, 256, L - 1, 4096, 1000 + L))
        specs.append((f"{tag}_batch32_chunk0", tag, 32, nh, nkv, 256, 0, 4096, 3100 + nh))
        specs.append((f"{tag}_batch32_slot512", tag, 32, nh, nkv, 256, 512, 4096, 3200 + nh))
        specs.append((f"{tag}_batch7_partial547", tag, 7, nh, nkv, 256, 540, 4096, 3300 + nh))

    for name, tag, B, nh, nkv, hd, slot0, cap, seed in specs:
        qdim, kvdim = nh * hd, nkv * hd
        groups = (hd + 63) // 64
        probs, v = make_fixture(B, nh, nkv, hd, slot0, cap, seed)
        pbuf = ctx.buffer(probs.nbytes + 64, np.ascontiguousarray(probs).tobytes())
        vbuf = ctx.buffer(v.nbytes + 64, np.ascontiguousarray(v).tobytes())
        inc_out = ctx.buffer(B * qdim * 4 + 64)
        opt_out = ctx.buffer(B * qdim * 4 + 64)
        params = pack_u32s(B, nh, nkv, hd, qdim, kvdim, cap, slot0, groups, 0, 0, 0)
        bufs_inc = [(pbuf.handle, 0), (vbuf.handle, 0), (inc_out.handle, 0)]
        bufs_opt = [(pbuf.handle, 0), (vbuf.handle, 0), (opt_out.handle, 0)]
        grid_inc = (groups, B * nh, 1)
        grid_opt = (hd, B * nh, 1)
        # Correctness dispatch (full write) then compare all bits.
        ctx.dispatch(pipe("r4d_attn_vsum_f32_exact"), bufs_inc, params, grid_inc, (32, 1, 1))
        ctx.dispatch(pipe("r4d_attn_vsum_f32_exact_perdim"), bufs_opt, params, grid_opt, (32, 1, 1))
        inc_w = np.frombuffer(inc_out.read(B * qdim * 4), dtype=np.uint32)
        opt_w = np.frombuffer(opt_out.read(B * qdim * 4), dtype=np.uint32)
        diffs = int(np.count_nonzero(inc_w != opt_w))

        reps = args.reps
        t_inc = bench_sync(ctx, pipe("r4d_attn_vsum_f32_exact"), bufs_inc, params,
                           grid_inc, (32, 1, 1), reps)
        t_opt = bench_sync(ctx, pipe("r4d_attn_vsum_f32_exact_perdim"), bufs_opt, params,
                           grid_opt, (32, 1, 1), reps)
        # Adaptive repeated group timing targeting ~60 ms per command for the
        # incumbent; same repeat count is used for both kernels.
        target_ms = 60.0
        repeats = max(1, min(200, int(round(target_ms / max(t_inc["gpu_ms_median"], 1e-6)))))
        g_inc = bench_group(ctx, pipe("r4d_attn_vsum_f32_exact"), bufs_inc, params,
                            grid_inc, (32, 1, 1), repeats)
        g_opt = bench_group(ctx, pipe("r4d_attn_vsum_f32_exact_perdim"), bufs_opt, params,
                            grid_opt, (32, 1, 1), repeats)
        # Logical traffic (not hardware counters):
        # V logical read counts every (b,h,position,d) element read; GQA
        # amplification is nh/nkv relative to unique V. Probability read has
        # one f32 per (b,h,valid position); output writes one f32 per element.
        sum_nvalid = sum(slot0 + b + 1 for b in range(B))
        v_logical_bytes = int(sum_nvalid * nh * hd * 4)
        unique_v_bytes = int((slot0 + B) * kvdim * 4)
        prob_bytes = int(sum_nvalid * nh * 4)
        out_bytes = int(B * qdim * 4)
        logical_read_bytes = v_logical_bytes + prob_bytes
        logical_total_bytes = logical_read_bytes + out_bytes
        inc_gpu = t_inc["gpu_ms_median"]
        opt_gpu = t_opt["gpu_ms_median"]
        rec = {
            "name": name, "model": tag,
            "shape": {"B": B, "nh": nh, "nkv": nkv, "hd": hd, "slot0": slot0,
                      "L_max": slot0 + B, "prob_stride": cap, "kv_cap": cap,
                      "gqa_group": nh // nkv, "qdim": qdim, "kvdim": kvdim},
            "geometry": {
                "incumbent": {"kernel": "r4d_attn_vsum_f32_exact",
                              "grid": list(grid_inc), "threads": [32, 1, 1],
                              "total_threads": groups * B * nh,
                              "threadgroups": ((groups + 31) // 32) * B * nh},
                "optimized": {"kernel": "r4d_attn_vsum_f32_exact_perdim",
                              "grid": list(grid_opt), "threads": [32, 1, 1],
                              "total_threads": hd * B * nh,
                              "threadgroups": ((hd + 31) // 32) * B * nh},
                "dispatch_count": 1,
            },
            "timing_boundary": "synchronous single-dispatch fbm_dispatch_offsets: GPU=GPUEnd-GPUStart, client=command_ms median; repeated group-encoded same command buffer with barriers as secondary GPU estimate",
            "timings": {"incumbent": t_inc, "optimized": t_opt,
                        "group_incumbent": g_inc, "group_optimized": g_opt},
            "speedup_gpu_median": inc_gpu / opt_gpu,
            "speedup_client_command_median": t_inc["command_ms_median"] / t_opt["command_ms_median"],
            "speedup_group_gpu_median": g_inc["gpu_ms_per_dispatch_median"] / g_opt["gpu_ms_per_dispatch_median"],
            "numerical": {"elements": int(B * qdim), "bit_differences": diffs},
            "logical_traffic_bytes": {
                "v_read_amplified": v_logical_bytes,
                "unique_v": unique_v_bytes,
                "gqa_amplification": round(v_logical_bytes / unique_v_bytes, 3) if unique_v_bytes else None,
                "probabilities_read": prob_bytes,
                "output_write": out_bytes,
                "total_logical": logical_total_bytes,
                "note": "logical bytes derived from contract access pattern, not measured physical GPU memory traffic",
            },
            "effective_logical_bandwidth_gb_s": {
                "v_read_incumbent": v_logical_bytes / (inc_gpu * 1e6),
                "v_read_optimized": v_logical_bytes / (opt_gpu * 1e6),
                "total_incumbent": logical_total_bytes / (inc_gpu * 1e6),
                "total_optimized": logical_total_bytes / (opt_gpu * 1e6),
            },
            "logical_fma_count": int(sum_nvalid * nh * hd),
        }
        cases.append(rec)
        print(f"{name}: inc_gpu={inc_gpu:.4f}ms opt_gpu={opt_gpu:.4f}ms "
              f"speedup={rec['speedup_gpu_median']:.2f}x "
              f"client_speedup={rec['speedup_client_command_median']:.2f}x "
              f"group_speedup={rec['speedup_group_gpu_median']:.2f}x diffs={diffs}",
              flush=True)
        for b in (pbuf, vbuf, inc_out, opt_out):
            ctx.lib.fbm_buffer_release(b.handle)
            if b in ctx._buffers:
                ctx._buffers.remove(b)

    # Workgroup geometry sweep for the optimized kernel (same exact kernel).
    geometry_sweep = []
    for name, tag, nh, nkv, L in (
        ("27b_decode_L547", "27b", 24, 4, 547),
        ("27b_decode_L1352", "27b", 24, 4, 1352),
        ("08b_decode_L547", "08b", 8, 2, 547),
    ):
        hd = 256
        qdim, kvdim = nh * hd, nkv * hd
        groups = (hd + 63) // 64
        probs, v = make_fixture(1, nh, nkv, hd, L - 1, 4096, 5550 + L + nh)
        pbuf = ctx.buffer(probs.nbytes + 64, np.ascontiguousarray(probs).tobytes())
        vbuf = ctx.buffer(v.nbytes + 64, np.ascontiguousarray(v).tobytes())
        ref_out = ctx.buffer(qdim * 4 + 64)
        params = pack_u32s(1, nh, nkv, hd, qdim, kvdim, 4096, L - 1, groups, 0, 0, 0)
        ctx.dispatch(pipe("r4d_attn_vsum_f32_exact"),
                     [(pbuf.handle, 0), (vbuf.handle, 0), (ref_out.handle, 0)],
                     params, (groups, nh, 1), (32, 1, 1))
        ref_w = np.frombuffer(ref_out.read(qdim * 4), dtype=np.uint32)
        rows = []
        for threads in (32, 64, 128):
            opt_out = ctx.buffer(qdim * 4 + 64)
            bufs = [(pbuf.handle, 0), (vbuf.handle, 0), (opt_out.handle, 0)]
            t = bench_sync(ctx, pipe("r4d_attn_vsum_f32_exact_perdim"), bufs, params,
                           (hd, nh, 1), (threads, 1, 1), args.reps)
            ctx.dispatch(pipe("r4d_attn_vsum_f32_exact_perdim"), bufs, params,
                         (hd, nh, 1), (threads, 1, 1))
            out_w = np.frombuffer(opt_out.read(qdim * 4), dtype=np.uint32)
            diffs = int(np.count_nonzero(ref_w != out_w))
            repeats = max(1, min(200, int(round(60.0 / 6.0))))
            g = bench_group(ctx, pipe("r4d_attn_vsum_f32_exact_perdim"), bufs, params,
                            (hd, nh, 1), (threads, 1, 1), 20)
            rows.append({
                "threads": [threads, 1, 1],
                "gpu_ms_median": t["gpu_ms_median"],
                "gpu_ms_min": t["gpu_ms_min"],
                "gpu_ms_max": t["gpu_ms_max"],
                "command_ms_median": t["command_ms_median"],
                "group_gpu_ms_per_dispatch_median": g["gpu_ms_per_dispatch_median"],
                "bit_differences": diffs,
            })
            ctx.lib.fbm_buffer_release(opt_out.handle)
            if opt_out in ctx._buffers:
                ctx._buffers.remove(opt_out)
        geometry_sweep.append({"name": name, "shape": {"B": 1, "nh": nh, "nkv": nkv,
                                                       "hd": 256, "L": L},
                               "variants": rows})
        print(f"geometry_sweep {name}: " + ", ".join(
            f"t{r['threads'][0]}:{r['gpu_ms_median']:.4f}ms" for r in rows), flush=True)
        for b in (pbuf, vbuf, ref_out):
            ctx.lib.fbm_buffer_release(b.handle)
            if b in ctx._buffers:
                ctx._buffers.remove(b)

    # Summaries.
    by_model = {}
    for tag in ("27b", "08b"):
        sub = [c for c in cases if c["model"] == tag]
        by_model[tag] = {
            "cases": len(sub),
            "decode_speedups": {c["name"]: c["speedup_gpu_median"] for c in sub if "_decode_" in c["name"]},
            "batch_speedups": {c["name"]: c["speedup_gpu_median"] for c in sub if "_batch" in c["name"]},
            "min_speedup": min(c["speedup_gpu_median"] for c in sub),
            "max_speedup": max(c["speedup_gpu_median"] for c in sub),
            "all_bit_differences_zero": all(c["numerical"]["bit_differences"] == 0 for c in sub),
        }
    doc = {
        "description": "R003.G.2A isolated production strict vsum kernel benchmarks (global GPU times; not whole-model throughput)",
        "shader": str(SHADER.relative_to(ROOT)),
        "shader_sha256": hashlib.sha256(SHADER.read_bytes()).hexdigest(),
        "pipeline_properties": pipe_props,
        "timing_methodology": {
            "sync": "identical buffers/params; warmup=2 reps=5; fbm_dispatch_offsets; GPU from GPUStart/End; client=command_ms; group repeated command buffer with barriers for secondary GPU estimate",
            "group_repeats": "adaptive per case: target ~60 ms incumbent command time, same repeats for both kernels, cap 200",
            "bandwidth": "logical bytes from contract access pattern (includes GQA amplification), not physical memory counters",
        },
        "cases": cases,
        "geometry_sweep": geometry_sweep,
        "summary": {"by_model": by_model,
                    "all_ok": all(c["numerical"]["bit_differences"] == 0 for c in cases)
                              and all(v["bit_differences"] == 0 for g in geometry_sweep
                                      for v in g["variants"])},
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
    }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print("ISOLATED_VSUM_BENCH all_ok=" + str(doc["summary"]["all_ok"]))
    ctx.close()
    return 0 if doc["summary"]["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
