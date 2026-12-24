#!/usr/bin/env python3
"""R003.G.2B Milestone 2 — paired isolated GEMV candidate screening.

Compares strict Q8_0 decode candidates against the production incumbent
`q8_0_projection_fused2_s32_r1` on identical real GGUF weight slices,
identical Q8_0 activation buffers, grid/thread geometry, and output buffers.
Each candidate is checked bitwise against the incumbent before timing.

Shared-host contention (owner llama-server active on GPU) is mitigated with
alternating A/B paired rounds of repeated grouped commands (~10-20 ms each)
and synchronous single-dispatch medians. Every group command repeats the same
dispatch N times with barriers and reports GPUStart/GPUEnd GPU time.
"""
from __future__ import annotations

import argparse
import json
import statistics
import struct
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402
import host_conditions  # noqa: E402

MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
MODEL_08B = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
SHADER = EXP / "metal/kernels.metal"
INC = "q8_0_projection_fused2_s32_r1"

SHAPES_27B = [
    ("linear_attn_qkv", "blk.0.attn_qkv.weight", 48),
    ("linear_attn_gate", "blk.0.attn_gate.weight", 48),
    ("linear_ssm_beta", "blk.0.ssm_beta.weight", 48),
    ("linear_ssm_alpha", "blk.0.ssm_alpha.weight", 48),
    ("linear_ssm_out", "blk.0.ssm_out.weight", 48),
    ("linear_ffn_up", "blk.0.ffn_up.weight", 64),
    ("linear_ffn_gate", "blk.0.ffn_gate.weight", 64),
    ("linear_ffn_down", "blk.0.ffn_down.weight", 64),
    ("full_attn_output", "blk.3.attn_output.weight", 16),
]
SHAPES_08B = [
    ("08b_qkv", "blk.0.attn_qkv.weight", 18),
    ("08b_ffn_up", "blk.0.ffn_up.weight", 19),
    ("08b_ffn_down", "blk.0.ffn_down.weight", 19),
    ("08b_full_q", "blk.3.attn_q.weight", 3),
    ("08b_full_k", "blk.3.attn_k.weight", 3),
    ("08b_full_v", "blk.3.attn_v.weight", 6),
    ("08b_attn_output", "blk.3.attn_output.weight", 6),
]


def q8_bytes(B: int, K: int, seed: int = 77) -> bytes:
    rng = random.Random(seed)
    blocks = K // 32
    out = bytearray(B * blocks * 34)
    pos = 0
    for _ in range(B * blocks):
        struct.pack_into("<e", out, pos, 0.02 + rng.random() * 0.01)
        for j in range(32):
            out[pos + 2 + j] = rng.randrange(-60, 61) & 0xFF
        pos += 34
    return bytes(out)


def geom(kernel: str, B: int, M: int, tx: int) -> tuple:
    if kernel.startswith("q8_0_projection_fused2_s16"):
        if tx % 32:
            raise ValueError("s16 tx must be multiple of 32")
        rows_per_tg = tx // 16
        gx = ((M + rows_per_tg - 1) // rows_per_tg) * tx
        return (gx, B, 1), (tx, 1, 1)
    return (M * 32, B, 1), (tx, 1, 1)


def group_once(ctx, op, repeats):
    return ctx.group_bench([{"pipe": op["pipe"], "buffers": op["buffers"],
                             "params": op["params"], "grid": op["grid"],
                             "threads": op["threads"]}],
                           repeats=repeats, barrier_between=True, warmup=1)


def paired_group(ctx, inc_op, cand_op, rounds: int, target_ms: float):
    # Estimate repeats from a small synchronous measurement.
    est = ctx.bench(inc_op["pipe"], inc_op["buffers"], inc_op["params"],
                    inc_op["grid"], inc_op["threads"], warmup=1, reps=3)["gpu_ms_median"]
    repeats = max(2, min(2000, int(round(target_ms / max(est, 1e-6)))))
    rows = []
    for r in range(rounds):
        order = [("inc", inc_op), ("cand", cand_op)]
        if r % 2:
            order.reverse()
        vals = {}
        for tag, op in order:
            g = group_once(ctx, op, repeats)
            vals[tag] = g
        rows.append({
            "round": r, "repeats": repeats,
            "inc_ms_per_dispatch": vals["inc"]["gpu_ms_per_repeat"],
            "cand_ms_per_dispatch": vals["cand"]["gpu_ms_per_repeat"],
            "ratio_cand_over_inc": vals["cand"]["gpu_ms_per_repeat"] / vals["inc"]["gpu_ms_per_repeat"],
            "inc_cmd_ms": vals["inc"]["gpu_ms_median"],
            "cand_cmd_ms": vals["cand"]["gpu_ms_median"],
            "inc_cmd_min": vals["inc"]["gpu_ms_min"],
            "cand_cmd_min": vals["cand"]["gpu_ms_min"],
        })
    inc_med = statistics.median(x["inc_ms_per_dispatch"] for x in rows)
    cand_med = statistics.median(x["cand_ms_per_dispatch"] for x in rows)
    ratios = [x["ratio_cand_over_inc"] for x in rows]
    return {
        "rounds": rows,
        "repeats": repeats,
        "inc_gpu_ms_median": inc_med,
        "cand_gpu_ms_median": cand_med,
        "ratio_median": statistics.median(ratios),
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        "speedup_median": inc_med / cand_med if cand_med > 0 else None,
        "speedup_paired_median": 1.0 / statistics.median(ratios),
    }


def paired_sync(ctx, inc_op, cand_op, rounds: int, reps: int):
    rows = []
    for r in range(rounds):
        order = [("inc", inc_op), ("cand", cand_op)]
        if r % 2:
            order.reverse()
        times = {}
        for tag, op in order:
            times[tag] = ctx.bench(op["pipe"], op["buffers"], op["params"],
                                   op["grid"], op["threads"], warmup=1, reps=reps)
        rows.append({
            "round": r,
            "inc_gpu_ms": times["inc"]["gpu_ms_median"],
            "cand_gpu_ms": times["cand"]["gpu_ms_median"],
            "ratio_cand_over_inc": times["cand"]["gpu_ms_median"] / times["inc"]["gpu_ms_median"],
        })
    inc_med = statistics.median(x["inc_gpu_ms"] for x in rows)
    cand_med = statistics.median(x["cand_gpu_ms"] for x in rows)
    ratios = [x["ratio_cand_over_inc"] for x in rows]
    return {
        "rounds": rows,
        "inc_gpu_ms_median": inc_med,
        "cand_gpu_ms_median": cand_med,
        "ratio_median": statistics.median(ratios),
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        "speedup_median": inc_med / cand_med if cand_med > 0 else None,
        "speedup_paired_median": 1.0 / statistics.median(ratios),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "gemv-candidates.json"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--sync-rounds", type=int, default=3)
    ap.add_argument("--sync-reps", type=int, default=5)
    ap.add_argument("--target-ms", type=float, default=12.0)
    ap.add_argument("--include-08b", action="store_true")
    ap.add_argument("--kernels", default="s16_r1@64,s16_r1@128,s32_r1_u16@128,s32_r1_u32@128")
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    host_before = host_conditions.snapshot()
    ctx = MetalContext()
    lib = ctx.library(SHADER.read_text())
    pipes = {}
    def pipe(name):
        if name not in pipes:
            pipes[name] = ctx.pipeline(lib, name)
        return pipes[name]

    cands = []
    for spec in a.kernels.split(","):
        label, tx = spec.split("@")
        if label == "s16_r1":
            kname = "q8_0_projection_fused2_s16_r1"
        elif label in ("s32_r1_u16", "s32_r1_u24", "s32_r1_u32", "s32_r1_u16_m16",
                       "s32_r1_u16_p2", "s32_r1_p2", "s32_r1_v2"):
            kname = "q8_0_projection_fused2_" + label
        else:
            kname = label
        cands.append((f"{label}_tx{tx}", kname, int(tx)))

    t27 = {t.name: t for t in parse_gguf_independent(MODEL_27B).tensors}
    t08 = {t.name: t for t in parse_gguf_independent(MODEL_08B).tensors}
    w27 = ctx.wrap_file(MODEL_27B)
    w08 = ctx.wrap_file(MODEL_08B)
    xbuf = ctx.buffer((17408 // 32) * 34 + 64, q8_bytes(1, 17408))
    yinc = ctx.buffer(248320 * 4 + 64)
    ycand = ctx.buffer(248320 * 4 + 64)

    results = {"27b": [], "08b": []}
    all_shapes = [("27b", SHAPES_27B, t27, w27)]
    if a.include_08b:
        all_shapes.append(("08b", SHAPES_08B, t08, w08))
    for tag, shapes, tensors, wb in all_shapes:
        for slabel, tname, count in shapes:
            t = tensors[tname]
            M, K = t.dims[1], t.dims[0]
            wbytes = (K // 32) * 34 * M
            inc_grid, inc_thr = geom(INC, 1, M, 128)
            ctx.dispatch(pipe(INC), [(wb.handle, t.file_offset), (xbuf.handle, 0),
                                     (yinc.handle, 0)], pack_u32s(1, M, K, 0),
                         inc_grid, inc_thr)
            ref = yinc.read(M * 4)
            for clabel, ckern, ctx_threads in cands:
                cgrid, cthr = geom(ckern, 1, M, ctx_threads)
                ycand.fill(0xCC)
                ctx.dispatch(pipe(ckern), [(wb.handle, t.file_offset), (xbuf.handle, 0),
                                           (ycand.handle, 0)], pack_u32s(1, M, K, 0),
                             cgrid, cthr)
                got = ycand.read(M * 4)
                diffs = sum(1 for i in range(0, len(ref), 4) if ref[i:i+4] != got[i:i+4])
                inc_bufs = [(wb.handle, t.file_offset), (xbuf.handle, 0), (yinc.handle, 0)]
                cand_bufs = [(wb.handle, t.file_offset), (xbuf.handle, 0), (ycand.handle, 0)]
                params = pack_u32s(1, M, K, 0)
                inc_op = {"pipe": pipe(INC), "buffers": inc_bufs, "params": params,
                          "grid": inc_grid, "threads": inc_thr}
                cand_op = {"pipe": pipe(ckern), "buffers": cand_bufs, "params": params,
                           "grid": cgrid, "threads": cthr}
                pg = paired_group(ctx, inc_op, cand_op, a.rounds, a.target_ms)
                ps = paired_sync(ctx, inc_op, cand_op, a.sync_rounds, a.sync_reps)
                rec = {
                    "label": slabel, "candidate": clabel, "kernel": ckern,
                    "tensor": tname, "M": M, "K": K, "weight_bytes": wbytes,
                    "calls_per_forward": count,
                    "inc_grid": list(inc_grid), "inc_threads": list(inc_thr),
                    "cand_grid": list(cgrid), "cand_threads": list(cthr),
                    "bit_differences": diffs,
                    "group": pg, "sync": ps,
                    "inc_logical_gb_s_group": (wbytes / 1e9) / (pg["inc_gpu_ms_median"] / 1000.0),
                    "cand_logical_gb_s_group": (wbytes / 1e9) / (pg["cand_gpu_ms_median"] / 1000.0),
                }
                results[tag].append(rec)
                print(f"[{tag}] {slabel:18s} {clabel:18s} M={M:5d} K={K:5d} "
                      f"grp_inc={pg['inc_gpu_ms_median']*1000:7.1f}us "
                      f"grp_cand={pg['cand_gpu_ms_median']*1000:7.1f}us "
                      f"grp_spd={pg['speedup_paired_median']:.3f}x "
                      f"sync_spd={ps['speedup_paired_median']:.3f}x diff={diffs}", flush=True)

    weighted = {}
    for clabel, ckern, cthreads in cands:
        rows = [r for r in results["27b"] if r["candidate"] == clabel]
        if len(rows) != len(SHAPES_27B):
            continue
        wb = sum(r["weight_bytes"] * r["calls_per_forward"] for r in rows)
        ti_g = sum(r["group"]["inc_gpu_ms_median"] * r["calls_per_forward"] for r in rows)
        tc_g = sum(r["group"]["cand_gpu_ms_median"] * r["calls_per_forward"] for r in rows)
        ti_s = sum(r["sync"]["inc_gpu_ms_median"] * r["calls_per_forward"] for r in rows)
        tc_s = sum(r["sync"]["cand_gpu_ms_median"] * r["calls_per_forward"] for r in rows)
        weighted[clabel] = {
            "weight_bytes": wb,
            "inc_ms_per_forward_group": ti_g, "cand_ms_per_forward_group": tc_g,
            "inc_gb_s_group": (wb / 1e9) / (ti_g / 1000.0),
            "cand_gb_s_group": (wb / 1e9) / (tc_g / 1000.0),
            "speedup_group": ti_g / tc_g,
            "inc_ms_per_forward_sync": ti_s, "cand_ms_per_forward_sync": tc_s,
            "inc_gb_s_sync": (wb / 1e9) / (ti_s / 1000.0),
            "cand_gb_s_sync": (wb / 1e9) / (tc_s / 1000.0),
            "speedup_sync": ti_s / tc_s,
        }
        print(f"WEIGHTED {clabel}: group inc={weighted[clabel]['inc_gb_s_group']:.1f} "
              f"cand={weighted[clabel]['cand_gb_s_group']:.1f} GB/s "
              f"spd={weighted[clabel]['speedup_group']:.3f}x | "
              f"sync spd={weighted[clabel]['speedup_sync']:.3f}x")

    doc = {
        "description": "R003.G.2B paired isolated decode GEMV candidate screening (real 27B/0.8B GGUF slices, identical activations/outputs)",
        "shader": str(SHADER.relative_to(ROOT)),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
        "group_rounds": a.rounds, "sync_rounds": a.sync_rounds,
        "sync_reps": a.sync_reps, "target_group_ms": a.target_ms,
        "timing_boundary": "group = repeated grouped command GPU time / dispatch (barrier between repetitions), alternating A/B rounds; sync = synchronous single-dispatch GPU median, alternating A/B rounds",
        "candidates": [{"label": l, "kernel": k, "threads": t} for l, k, t in cands],
        "results": results,
        "weighted_27b": weighted,
    }
    out = Path(a.out)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
