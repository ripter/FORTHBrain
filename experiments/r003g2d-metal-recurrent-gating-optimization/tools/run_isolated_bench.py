#!/usr/bin/env python3
"""R003.G.2D Milestone 7 — isolated incumbent-vs-optimized recurrent kernel
timing on identical shapes and inputs (production merged shader).
Records GPU execution time, client-visible latency, geometry, dispatch count,
device fast/refinement/exact counters, numerical agreement and raw samples."""
from __future__ import annotations

import json
import math
import random
import statistics
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
FIX = EV / "fixtures"

sys.path.insert(0, str(ROOT / "experiments/r003g1-metal-performance-characterization/tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402

SHADER = EXP / "metal/kernels.metal"


def load_triples(path: Path, nv: int):
    raw = path.read_bytes()
    ncall = len(raw) // (12 * nv)
    out = []
    for c in range(ncall):
        base = c * 12 * nv
        alpha = [struct.unpack_from("<I", raw, base + 12 * h)[0] for h in range(nv)]
        dtb = [struct.unpack_from("<I", raw, base + 12 * h + 4)[0] for h in range(nv)]
        aa = [struct.unpack_from("<I", raw, base + 12 * h + 8)[0] for h in range(nv)]
        out.append((alpha, dtb, aa))
    return out


def make_batch(calls, nv: int, B: int):
    # Use the first call's dtb/a (a head-constant layer) and alpha values drawn
    # from captured real activation calls to fill B tokens.
    _, dtb, aa = calls[0]
    alphas = []
    for i in range(B * nv):
        c = calls[i % len(calls)][0]
        alphas.append(c[i % nv])
    return alphas, dtb, aa


def bytes_u32(vals):
    return b"".join(struct.pack("<I", v & 0xFFFFFFFF) for v in vals)


def f32b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def main() -> int:
    ctx = MetalContext()
    lib = ctx.library_from_file(SHADER)
    pipes = {n: ctx.pipeline(lib, n) for n in [
        "ssm_gate_decay_f32_exact", "ssm_gate_decay_f32_opt",
        "ssm_sigmoid_f32_exact", "ssm_sigmoid_f32_opt", "ssm_decay_from_g_exact"]}
    P27 = load_triples(FIX / "real-27b-gate-triples.bin", 48)
    P08 = load_triples(FIX / "real-08b-gate-triples.bin", 16)
    rows = []
    for model, calls, nv in (("27b", P27, 48), ("08b", P08, 16)):
        for B in (1, 8, 32):
            al, dt, aa = make_batch(calls, nv, B)
            n = B * nv
            ab = ctx.buffer(n * 4, bytes_u32(al))
            db = ctx.buffer(nv * 4, bytes_u32(dt))
            aab = ctx.buffer(nv * 4, bytes_u32(aa))
            grid = ((n + 127) // 128 * 128, 1, 1)
            th = (128, 1, 1)
            params = pack_u32s(B, nv, 0, 0)
            # outputs
            def run_gate(pipe, stats=False):
                g = ctx.buffer(max(64, n * 4)); dec = ctx.buffer(max(64, n * 8)); st = ctx.buffer(64, b"\x00" * 64)
                bufs = [(ab.handle, 0), (db.handle, 0), (aab.handle, 0), (g.handle, 0), (dec.handle, 0)]
                if stats:
                    bufs.append((st.handle, 0))
                return pipes[pipe], bufs, g, dec, st
            inc = run_gate("ssm_gate_decay_f32_exact")
            opt = run_gate("ssm_gate_decay_f32_opt", True)
            ctx.dispatch(inc[0], inc[1], params, grid, th)
            ctx.dispatch(opt[0], opt[1], params, grid, th)
            inc_g = inc[2].read(n * 4); inc_d = inc[3].read(n * 8)
            opt_g = opt[2].read(n * 4); opt_d = opt[3].read(n * 8)
            stats = struct.unpack("<4I", opt[4].read(16)[:16])
            dg = sum(1 for i in range(n) if inc_g[i * 4:i * 4 + 4] != opt_g[i * 4:i * 4 + 4])
            dd = sum(1 for i in range(n) if inc_d[i * 8:i * 8 + 8] != opt_d[i * 8:i * 8 + 8])
            # paired alternating rounds
            inc_gpu, opt_gpu, inc_wait, opt_wait = [], [], [], []
            for r in range(3):
                order = (("inc", inc), ("opt", opt)) if r % 2 == 0 else (("opt", opt), ("inc", inc))
                for tag, tup in order:
                    r1 = ctx.dispatch(tup[0], tup[1], params, grid, th)
                    if tag == "inc":
                        inc_gpu.append(r1["gpu_ms"] * 1000); inc_wait.append(r1["wait_ms"] * 1000)
                    else:
                        opt_gpu.append(r1["gpu_ms"] * 1000); opt_wait.append(r1["wait_ms"] * 1000)
            rows.append({
                "kind": "gate_decay", "model": model, "B": B, "n_v": nv, "elements": n,
                "grid": list(grid), "threads": list(th), "dispatches_per_call": 1,
                "incumbent_kernel": "ssm_gate_decay_f32_exact",
                "optimized_kernel": "ssm_gate_decay_f32_opt",
                "incumbent_gpu_us_median": statistics.median(inc_gpu), "incumbent_gpu_us_samples": inc_gpu,
                "optimized_gpu_us_median": statistics.median(opt_gpu), "optimized_gpu_us_samples": opt_gpu,
                "speedup_median": statistics.median(inc_gpu) / statistics.median(opt_gpu),
                "incumbent_client_wait_us_median": statistics.median(inc_wait),
                "optimized_client_wait_us_median": statistics.median(opt_wait),
                "bit_diffs_g": dg, "bit_diffs_decay": dd,
                "device_stats": {"total": stats[0], "fallback": stats[1], "guard": stats[2], "cert": stats[3],
                                 "fast_acceptance_pct": 100.0 * (stats[0] - stats[1]) / max(1, stats[0]),
                                 "fallback_pct": 100.0 * stats[1] / max(1, stats[0])},
            })
            # sigmoid timings
            if B in (1, 32):
                sig_in = ctx.buffer(n * 4, bytes_u32(al))
                def sig_run(pipe, stats=False):
                    ob = ctx.buffer(max(64, n * 4)); st = ctx.buffer(64, b"\x00" * 64)
                    bufs = [(sig_in.handle, 0), (ob.handle, 0)]
                    if stats:
                        bufs.append((st.handle, 0))
                    return pipes[pipe], bufs, ob, st
                si = sig_run("ssm_sigmoid_f32_exact")
                so = sig_run("ssm_sigmoid_f32_opt", True)
                sp = pack_u32s(n, 0, 0, 0)
                ctx.dispatch(si[0], si[1], sp, grid, th)
                ctx.dispatch(so[0], so[1], sp, grid, th)
                ig = si[2].read(n * 4); og = so[2].read(n * 4)
                sst = struct.unpack("<4I", so[3].read(16)[:16])
                sd = sum(1 for i in range(n) if ig[i * 4:i * 4 + 4] != og[i * 4:i * 4 + 4])
                si_gpu, so_gpu, si_w, so_w = [], [], [], []
                for r in range(3):
                    order = (("inc", si), ("opt", so)) if r % 2 == 0 else (("opt", so), ("inc", si))
                    for tag, tup in order:
                        rr = ctx.dispatch(tup[0], tup[1], sp, grid, th)
                        if tag == "inc":
                            si_gpu.append(rr["gpu_ms"] * 1000); si_w.append(rr["wait_ms"] * 1000)
                        else:
                            so_gpu.append(rr["gpu_ms"] * 1000); so_w.append(rr["wait_ms"] * 1000)
                rows.append({
                    "kind": "sigmoid", "model": model, "B": B, "n_v": nv, "elements": n,
                    "grid": list(grid), "threads": list(th), "dispatches_per_call": 1,
                    "incumbent_kernel": "ssm_sigmoid_f32_exact",
                    "optimized_kernel": "ssm_sigmoid_f32_opt",
                    "incumbent_gpu_us_median": statistics.median(si_gpu), "incumbent_gpu_us_samples": si_gpu,
                    "optimized_gpu_us_median": statistics.median(so_gpu), "optimized_gpu_us_samples": so_gpu,
                    "speedup_median": statistics.median(si_gpu) / statistics.median(so_gpu),
                    "incumbent_client_wait_us_median": statistics.median(si_w),
                    "optimized_client_wait_us_median": statistics.median(so_w),
                    "bit_diffs": sd,
                    "device_stats": {"total": sst[0], "fallback": sst[1],
                                     "fast_acceptance_pct": 100.0 * (sst[0] - sst[1]) / max(1, sst[0]),
                                     "fallback_pct": 100.0 * sst[1] / max(1, sst[0])},
                })
    # decay_from_g isolated at B=1/32
    for model, calls, nv in (("27b", P27, 48), ("08b", P08, 16)):
        for B in (1, 32):
            al, dt, aa = make_batch(calls, nv, B)
            n = B * nv
            # g values from exact gate path for realistic g
            ab = ctx.buffer(n * 4, bytes_u32(al)); db = ctx.buffer(nv * 4, bytes_u32(dt)); aab = ctx.buffer(nv * 4, bytes_u32(aa))
            g = ctx.buffer(n * 4); dec = ctx.buffer(n * 8)
            grid = ((n + 127) // 128 * 128, 1, 1)
            ctx.dispatch(pipes["ssm_gate_decay_f32_exact"],
                         [(ab.handle, 0), (db.handle, 0), (aab.handle, 0), (g.handle, 0), (dec.handle, 0)],
                         pack_u32s(B, nv, 0, 0), grid, (128, 1, 1))
            vals = []
            for _ in range(5):
                rr = ctx.dispatch(pipes["ssm_decay_from_g_exact"], [(g.handle, 0), (dec.handle, 0)],
                                  pack_u32s(n, 0, 0, 0), grid, (128, 1, 1))
                vals.append(rr["gpu_ms"] * 1000)
            rows.append({"kind": "decay_from_g", "model": model, "B": B, "n_v": nv, "elements": n,
                         "kernel": "ssm_decay_from_g_exact", "gpu_us_median": statistics.median(vals),
                         "gpu_us_samples": vals})
    doc = {"description": "R003.G.2D isolated recurrent gating/decay/sigmoid benchmark",
           "host": {"chip": "Apple M3 Max", "owner_llama_server": "running, untouched",
                    "note": "paired alternating A/B dispatches on identical buffers; synchronous GPU timestamps"},
           "rows": rows}
    (EV / "isolated.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(rows, indent=1))
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
