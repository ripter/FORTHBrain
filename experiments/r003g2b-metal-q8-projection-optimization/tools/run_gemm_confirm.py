#!/usr/bin/env python3
"""R003.G.2B — interleaved multi-candidate GEMM confirmation.

Within each round, measures the production baseline and every candidate in a
rotated order using repeated grouped commands (~10-15 ms each), then computes
per-round candidate/baseline ratios. This keeps slow shared-host GPU state
drift common to all kernels in a round.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import struct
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
SHAPES = {
    "linear_attn_qkv": ("blk.0.attn_qkv.weight", 48),
    "linear_ssm_alpha": ("blk.0.ssm_alpha.weight", 48),
    "linear_ssm_out": ("blk.0.ssm_out.weight", 48),
    "linear_ffn_up": ("blk.0.ffn_up.weight", 64),
    "linear_ffn_down": ("blk.0.ffn_down.weight", 64),
    "full_attn_output": ("blk.3.attn_output.weight", 16),
}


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


def prod_kernel(B: int) -> str:
    if B == 1:
        return "q8_0_projection_fused2_s32_r1"
    if B < 4:
        return "q8_0_projection_fused2_t8_r2_b8"
    return "q8_0_projection_fused2_t8_r4_b4"


def geometry(kernel: str, B: int, M: int, tx: int):
    if kernel == "q8_0_projection_fused2_s32_r1":
        return (M * 32, 1, 1), (128, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r2_b8",):
        rows_per_tg = tx // 4
        return (((M + rows_per_tg - 1) // rows_per_tg) * tx, (B + 7) // 8, 1), (tx, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r4_b4",
                  "q8_0_projection_fused2_t8_r4_b4_p2x"):
        rows_per_tg = tx // 2
        return (((M + rows_per_tg - 1) // rows_per_tg) * tx, (B + 3) // 4, 1), (tx, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r4_b8",
                  "q8_0_projection_fused2_t8_r4_b8_p2x"):
        rows_per_tg = tx // 2
        return (((M + rows_per_tg - 1) // rows_per_tg) * tx, (B + 7) // 8, 1), (tx, 1, 1)
    raise ValueError(kernel)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "gemm-confirm.json"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--target-ms", type=float, default=12.0)
    ap.add_argument("--batches", default="32")
    ap.add_argument("--shapes", default="linear_attn_qkv,linear_ssm_alpha,linear_ssm_out,linear_ffn_up,linear_ffn_down")
    ap.add_argument("--kernels", default="q8_0_projection_fused2_t8_r4_b8,q8_0_projection_fused2_t8_r4_b8_p2x,q8_0_projection_fused2_t8_r4_b4_p2x")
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

    t27 = {t.name: t for t in parse_gguf_independent(MODEL_27B).tensors}
    w27 = ctx.wrap_file(MODEL_27B)
    xbuf = ctx.buffer(32 * (17408 // 32) * 34 + 64, q8_bytes(32, 17408))
    ybuf = ctx.buffer(32 * 248320 * 4 + 64)
    ycand = ctx.buffer(32 * 248320 * 4 + 64)

    specs = []
    for cs in a.kernels.split(","):
        if "@" in cs:
            k, t = cs.split("@")
            specs.append((f"{k.split('fused2_')[-1]}_tx{t}", k, int(t)))
        else:
            specs.append((cs.split("fused2_")[-1], cs, 64))
    rows = []
    for slabel in a.shapes.split(","):
        tname, count = SHAPES[slabel]
        t = t27[tname]
        M, K = t.dims[1], t.dims[0]
        wbytes = (K // 32) * 34 * M
        for B in [int(x) for x in a.batches.split(",")]:
            bk = prod_kernel(B)
            def make_op(kernel, tx, yb):
                grid, thr = geometry(kernel, B, M, tx)
                return {"pipe": pipe(kernel), "buffers": [(w27.handle, t.file_offset),
                        (xbuf.handle, 0), (yb.handle, 0)],
                        "params": pack_u32s(B, M, K, 0), "grid": grid, "threads": thr}
            base_op = make_op(bk, 128 if bk.endswith("s32_r1") else 64, ybuf)
            # Estimate repeats using synchronous median.
            est = ctx.bench(base_op["pipe"], base_op["buffers"], base_op["params"],
                            base_op["grid"], base_op["threads"], warmup=1, reps=3)["gpu_ms_median"]
            repeats = max(2, min(1000, int(round(a.target_ms / max(est, 1e-6)))))
            cand_ops = []
            ref = None
            ctx.dispatch(base_op["pipe"], base_op["buffers"], base_op["params"],
                         base_op["grid"], base_op["threads"])
            ref = ybuf.read(B * M * 4)
            for label, kernel, tx in specs:
                op = make_op(kernel, tx, ycand)
                ycand.fill(0xCC)
                ctx.dispatch(op["pipe"], op["buffers"], op["params"], op["grid"], op["threads"])
                got = ycand.read(B * M * 4)
                diffs = sum(1 for i in range(0, len(ref), 4) if ref[i:i+4] != got[i:i+4])
                cand_ops.append((label, op, diffs, kernel))
            rounds = []
            for r in range(a.rounds):
                items = [("__base__", base_op)] + [(lab, op) for lab, op, _, _ in cand_ops]
                off = r % len(items)
                items = items[off:] + items[:off]
                vals = {}
                for lab, op in items:
                    g = ctx.group_bench([{"pipe": op["pipe"], "buffers": op["buffers"],
                                          "params": op["params"], "grid": op["grid"],
                                          "threads": op["threads"]}],
                                        repeats=repeats, barrier_between=True, warmup=1)
                    vals[lab] = g["gpu_ms_per_repeat"]
                rounds.append(vals)
            base_med = statistics.median(x["__base__"] for x in rounds)
            for label, op, diffs, kernel in cand_ops:
                vals = [x[label] for x in rounds]
                ratios = [x[label] / x["__base__"] for x in rounds]
                med = statistics.median(vals)
                rec = {
                    "shape": slabel, "tensor": tname, "M": M, "K": K, "B": B,
                    "weight_bytes": wbytes,
                    "calls_per_forward": count,
                    "base_kernel": bk, "cand_label": label, "cand_kernel": kernel,
                    "cand_grid": list(op["grid"]), "cand_threads": list(op["threads"]),
                    "rounds_repeats": repeats,
                    "base_ms": base_med, "cand_ms": med,
                    "ratio_median": statistics.median(ratios),
                    "ratio_min": min(ratios), "ratio_max": max(ratios),
                    "speedup": base_med / med,
                    "speedup_paired_median": 1.0 / statistics.median(ratios),
                    "bit_differences": diffs,
                    "rounds": [{"base_ms": x["__base__"], "cand_ms": x[label]} for x in rounds],
                }
                rows.append(rec)
                print(f"{slabel:18s} B={B:2d} {label:20s} base={base_med*1000:8.2f}us "
                      f"cand={med*1000:8.2f}us paired={rec['speedup_paired_median']:.3f}x "
                      f"[{min(ratios):.3f},{max(ratios):.3f}] diff={diffs}", flush=True)
    # Weighted summary per batch/candidate across the requested 27B shapes.
    summary = {}
    for label, kernel, tx in specs:
        for B in [int(x) for x in a.batches.split(",")]:
            rs = [r for r in rows if r["cand_label"] == label and r["B"] == B]
            if not rs:
                continue
            wb = sum(r["weight_bytes"] * r["calls_per_forward"] for r in rs)
            tb = sum(r["base_ms"] * r["calls_per_forward"] for r in rs)
            tc = sum(r["cand_ms"] * r["calls_per_forward"] for r in rs)
            # paired-weighted: use per-shape paired speedups
            summary[f"{label}|B{B}"] = {
                "weight_bytes": wb,
                "base_ms_weighted": tb, "cand_ms_weighted": tc,
                "speedup": tb / tc if tc else None,
            }
            print(f"WEIGHTED {label} B={B}: {summary[f'{label}|B{B}']['speedup']:.3f}x")
    doc = {
        "description": "R003.G.2B interleaved multi-candidate GEMM confirmation",
        "shader": str(SHADER.relative_to(ROOT)),
        "host_before": host_before, "host_after": host_conditions.snapshot(),
        "rounds": a.rounds, "target_ms": a.target_ms,
        "rows": rows, "weighted": summary,
    }
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {a.out}")
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
