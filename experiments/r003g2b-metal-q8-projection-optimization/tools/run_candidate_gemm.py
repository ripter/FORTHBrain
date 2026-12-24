#!/usr/bin/env python3
"""R003.G.2B Milestone 3 — paired isolated GEMM candidate screening.

Compares strict Q8_0 batched prefill kernels against the current production
dispatch (B=1 s32_r1, B=2..3 t8_r2_b8, B>=4 t8_r4_b4) on identical real
GGUF weight slices, Q8_0 activation buffers, geometry-compatible outputs, and
batches B=1,2,4,7,8,16,19,32. Every candidate is checked bitwise first.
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
SHADER = EXP / "metal/kernels.metal"

SHAPES = [
    ("linear_attn_qkv", "blk.0.attn_qkv.weight"),
    ("linear_ssm_alpha", "blk.0.ssm_alpha.weight"),
    ("linear_ffn_up", "blk.0.ffn_up.weight"),
    ("linear_ffn_down", "blk.0.ffn_down.weight"),
    ("linear_ssm_out", "blk.0.ssm_out.weight"),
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


def geometry(kernel: str, B: int, M: int, tx: int = 64):
    if kernel == "q8_0_projection_fused2_s32_r1":
        return (M * 32, 1, 1), (128, 1, 1)
    if kernel == "q8_0_projection_fused2_s32_r1_u16":
        return (M * 32, B, 1), (128, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r2_b8",):
        rows_per_tg = tx // 4
        gx = ((M + rows_per_tg - 1) // rows_per_tg) * tx
        return (gx, (B + 7) // 8, 1), (tx, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r4_b4",
                  "q8_0_projection_fused2_t8_r4_b4_x",
                  "q8_0_projection_fused2_t8_r4_b4_p2x"):
        rows_per_tg = tx // 2
        gx = ((M + rows_per_tg - 1) // rows_per_tg) * tx
        return (gx, (B + 3) // 4, 1), (tx, 1, 1)
    if kernel in ("q8_0_projection_fused2_t8_r4_b8",
                  "q8_0_projection_fused2_t8_r4_b8_p2x"):
        rows_per_tg = tx // 2
        gx = ((M + rows_per_tg - 1) // rows_per_tg) * tx
        return (gx, (B + 7) // 8, 1), (tx, 1, 1)
    return (((M + 31) // 32) * 64, (B + 3) // 4, 1), (tx, 1, 1)


def prod_kernel(B: int) -> str:
    if B == 1:
        return "q8_0_projection_fused2_s32_r1"
    if B < 4:
        return "q8_0_projection_fused2_t8_r2_b8"
    return "q8_0_projection_fused2_t8_r4_b4"


def group_bench_once(ctx, op, repeats):
    return ctx.group_bench([{"pipe": op["pipe"], "buffers": op["buffers"],
                             "params": op["params"], "grid": op["grid"],
                             "threads": op["threads"]}],
                           repeats=repeats, barrier_between=True, warmup=1)


def paired_group(ctx, base_op, cand_op, rounds: int, target_ms: float):
    est = ctx.bench(base_op["pipe"], base_op["buffers"], base_op["params"],
                    base_op["grid"], base_op["threads"], warmup=1, reps=3)["gpu_ms_median"]
    repeats = max(2, min(1000, int(round(target_ms / max(est, 1e-6)))))
    rows = []
    for r in range(rounds):
        order = [("base", base_op), ("cand", cand_op)]
        if r % 2:
            order.reverse()
        vals = {}
        for tag, op in order:
            vals[tag] = group_bench_once(ctx, op, repeats)
        rows.append({
            "round": r, "repeats": repeats,
            "base_ms": vals["base"]["gpu_ms_per_repeat"],
            "cand_ms": vals["cand"]["gpu_ms_per_repeat"],
            "ratio": vals["cand"]["gpu_ms_per_repeat"] / vals["base"]["gpu_ms_per_repeat"],
        })
    base_med = statistics.median(x["base_ms"] for x in rows)
    cand_med = statistics.median(x["cand_ms"] for x in rows)
    ratios = [x["ratio"] for x in rows]
    return {
        "rounds": rows, "repeats": repeats,
        "base_ms": base_med, "cand_ms": cand_med,
        "ratio_median": statistics.median(ratios),
        "ratio_min": min(ratios), "ratio_max": max(ratios),
        "speedup_median": base_med / cand_med if cand_med > 0 else None,
        "speedup_paired_median": 1.0 / statistics.median(ratios),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "gemm-candidates.json"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--target-ms", type=float, default=10.0)
    ap.add_argument("--batches", default="2,4,7,8,16,19,32")
    ap.add_argument("--shapes", default="linear_ffn_up,linear_ffn_down,linear_attn_qkv,linear_ssm_alpha,linear_ssm_out")
    ap.add_argument("--kernels", default="q8_0_projection_fused2_t8_r4_b4,q8_0_projection_fused2_t8_r4_b8,q8_0_projection_fused2_t8_r4_b4_x,q8_0_projection_fused2_t8_r4_b4_p2x,q8_0_projection_fused2_t8_r4_b8_p2x")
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
    ybase = ctx.buffer(32 * 248320 * 4 + 64)
    ycand = ctx.buffer(32 * 248320 * 4 + 64)
    batches = [int(x) for x in a.batches.split(",")]
    shape_names = set(a.shapes.split(","))
    cands = a.kernels.split(",")
    rows = []
    for slabel, tname in SHAPES:
        if slabel not in shape_names:
            continue
        t = t27[tname]
        M, K = t.dims[1], t.dims[0]
        wbytes = (K // 32) * 34 * M
        for B in batches:
            base_k = prod_kernel(B)
            bgrid, bthr = geometry(base_k, B, M)
            params = pack_u32s(B, M, K, 0)
            ctx.dispatch(pipe(base_k), [(w27.handle, t.file_offset), (xbuf.handle, 0),
                                        (ybase.handle, 0)], params, bgrid, bthr)
            ref = ybase.read(B * M * 4)
            for cspec in cands:
                if "@" in cspec:
                    ckern, ctxval = cspec.split("@")
                    ctx_tx = int(ctxval)
                    clabel = f"{ckern}_tx{ctx_tx}"
                else:
                    ckern = cspec
                    ctx_tx = 64
                    clabel = ckern
                cgrid, cthr = geometry(ckern, B, M, ctx_tx)
                ycand.fill(0xCC)
                ctx.dispatch(pipe(ckern), [(w27.handle, t.file_offset), (xbuf.handle, 0),
                                           (ycand.handle, 0)], params, cgrid, cthr)
                got = ycand.read(B * M * 4)
                diffs = sum(1 for i in range(0, len(ref), 4) if ref[i:i+4] != got[i:i+4])
                base_op = {"pipe": pipe(base_k), "buffers": [(w27.handle, t.file_offset), (xbuf.handle, 0), (ybase.handle, 0)],
                           "params": params, "grid": bgrid, "threads": bthr}
                cand_op = {"pipe": pipe(ckern), "buffers": [(w27.handle, t.file_offset), (xbuf.handle, 0), (ycand.handle, 0)],
                           "params": params, "grid": cgrid, "threads": cthr}
                pg = paired_group(ctx, base_op, cand_op, a.rounds, a.target_ms)
                rec = {
                    "label": slabel, "tensor": tname, "M": M, "K": K, "B": B,
                    "weight_bytes": wbytes,
                    "base_kernel": base_k, "cand_kernel": ckern,
                    "cand_label": clabel,
                    "base_grid": list(bgrid), "base_threads": list(bthr),
                    "cand_grid": list(cgrid), "cand_threads": list(cthr),
                    "bit_differences": diffs, "group": pg,
                    "base_logical_gb_s": (wbytes / 1e9) / (pg["base_ms"] / 1000.0),
                    "cand_logical_gb_s": (wbytes / 1e9) / (pg["cand_ms"] / 1000.0),
                    "base_gflops": (2 * B * M * K / 1e9) / (pg["base_ms"] / 1000.0),
                    "cand_gflops": (2 * B * M * K / 1e9) / (pg["cand_ms"] / 1000.0),
                }
                rows.append(rec)
                print(f"{slabel:18s} B={B:2d} {clabel.split('fused2_')[-1]:20s} "
                      f"base={pg['base_ms']*1000:8.2f}us cand={pg['cand_ms']*1000:8.2f}us "
                      f"spd={pg['speedup_paired_median']:.3f}x diff={diffs}", flush=True)
    doc = {
        "description": "R003.G.2B paired isolated GEMM candidate screening on real 27B GGUF slices",
        "shader": str(SHADER.relative_to(ROOT)),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
        "rounds": a.rounds, "target_ms": a.target_ms,
        "rows": rows,
    }
    out = Path(a.out)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {out}")
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
