#!/usr/bin/env python3
"""R003.G.2B Milestone 7.1 — final isolated projection comparison.

Compares production incumbent selector (`opt`: s32_r1/r2_b8/r4_b4) with the
qualified optimized selector (`q8opt`: u16 decode; r2_b8 B<4; r4_b8 for
B=32, M>=1024, K>=4096; r4_b4 otherwise) on identical real GGUF tensor slices,
identical realistic Q8_0 activation buffers, and bitwise-checked outputs.

Measures repeated grouped GPU time (barrier between repetitions) and
synchronous single-dispatch GPU/client command time with alternating A/B
rounds under recorded shared-host conditions.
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


def inc_kernel(B: int) -> str:
    if B == 1:
        return "q8_0_projection_fused2_s32_r1"
    if B < 4:
        return "q8_0_projection_fused2_t8_r2_b8"
    return "q8_0_projection_fused2_t8_r4_b4"


def opt_kernel(B: int, M: int, K: int) -> str:
    if B == 1:
        return "q8_0_projection_fused2_s32_r1_u16"
    if B < 4:
        return "q8_0_projection_fused2_t8_r2_b8"
    if B == 32 and M >= 1024 and K >= 4096:
        return "q8_0_projection_fused2_t8_r4_b8"
    return "q8_0_projection_fused2_t8_r4_b4"


def geometry(kernel: str, B: int, M: int):
    if kernel in ("q8_0_projection_fused2_s32_r1", "q8_0_projection_fused2_s32_r1_u16"):
        return (M * 32, B, 1), (128, 1, 1)
    if kernel == "q8_0_projection_fused2_t8_r2_b8":
        return (((M + 15) // 16) * 64, (B + 7) // 8, 1), (64, 1, 1)
    if kernel == "q8_0_projection_fused2_t8_r4_b4":
        return (((M + 31) // 32) * 64, (B + 3) // 4, 1), (64, 1, 1)
    if kernel == "q8_0_projection_fused2_t8_r4_b8":
        return (((M + 31) // 32) * 64, (B + 7) // 8, 1), (64, 1, 1)
    raise ValueError(kernel)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "final-isolated-bench.json"))
    ap.add_argument("--group-rounds", type=int, default=3)
    ap.add_argument("--sync-rounds", type=int, default=2)
    ap.add_argument("--sync-reps", type=int, default=5)
    ap.add_argument("--target-ms", type=float, default=12.0)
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
    t08 = {t.name: t for t in parse_gguf_independent(MODEL_08B).tensors}
    w27 = ctx.wrap_file(MODEL_27B)
    w08 = ctx.wrap_file(MODEL_08B)
    xbuf = ctx.buffer(32 * (17408 // 32) * 34 + 64, q8_bytes(32, 17408))
    yinc = ctx.buffer(32 * 248320 * 4 + 64)
    yopt = ctx.buffer(32 * 248320 * 4 + 64)

    def measure(shape_label, tname, M, K, B, wb, woff, count, model_tag):
        wbytes = (K // 32) * 34 * M
        kinc = inc_kernel(B)
        kopt = opt_kernel(B, M, K)
        ginc, tinc = geometry(kinc, B, M)
        gopt, topt = geometry(kopt, B, M)
        params = pack_u32s(B, M, K, 0)
        def dispatch(k, g, t, y):
            ctx.dispatch(pipe(k), [(wb.handle, woff), (xbuf.handle, 0), (y.handle, 0)],
                         params, g, t)
        dispatch(kinc, ginc, tinc, yinc)
        dispatch(kopt, gopt, topt, yopt)
        ref = yinc.read(B * M * 4)
        got = yopt.read(B * M * 4)
        diffs = sum(1 for i in range(0, len(ref), 4) if ref[i:i+4] != got[i:i+4])
        ops = {}
        for tag, k, g, t, y in (("incumbent", kinc, ginc, tinc, yinc),
                                ("optimized", kopt, gopt, topt, yopt)):
            ops[tag] = {"kernel": k, "grid": list(g), "threads": list(t),
                        "buffers": [(wb.handle, woff), (xbuf.handle, 0), (y.handle, 0)],
                        "params": params, "grid_t": g, "threads_t": t}
        # Estimate repeats from a short sync timing.
        est = ctx.bench(pipe(kinc), ops["incumbent"]["buffers"], params, ginc, tinc,
                        warmup=1, reps=3)["gpu_ms_median"]
        repeats = max(2, min(1000, int(round(a.target_ms / max(est, 1e-6)))))
        grows = []
        for r in range(a.group_rounds):
            order = [("incumbent", ops["incumbent"]), ("optimized", ops["optimized"])]
            if r % 2:
                order.reverse()
            vals = {}
            for tag, op in order:
                g = ctx.group_bench([{"pipe": pipe(op["kernel"]), "buffers": op["buffers"],
                                      "params": op["params"], "grid": op["grid_t"],
                                      "threads": op["threads_t"]}],
                                    repeats=repeats, barrier_between=True, warmup=1)
                vals[tag] = g["gpu_ms_per_repeat"]
            grows.append({"round": r, "repeats": repeats,
                          "inc_ms": vals["incumbent"], "opt_ms": vals["optimized"],
                          "ratio": vals["optimized"] / vals["incumbent"]})
        srows = []
        for r in range(a.sync_rounds):
            order = [("incumbent", ops["incumbent"]), ("optimized", ops["optimized"])]
            if r % 2:
                order.reverse()
            vals = {}
            for tag, op in order:
                rows = []
                for _ in range(2):
                    pass
                # warmup then synchronous dispatches with command_ms
                for _ in range(2):
                    ctx.dispatch(pipe(op["kernel"]), op["buffers"], params,
                                 op["grid_t"], op["threads_t"])
                rs = [ctx.dispatch(pipe(op["kernel"]), op["buffers"], params,
                                   op["grid_t"], op["threads_t"])
                      for _ in range(a.sync_reps)]
                vals[tag] = {
                    "gpu_ms": statistics.median(x["gpu_ms"] for x in rs),
                    "command_ms": statistics.median(x["command_ms"] for x in rs),
                    "wait_ms": statistics.median(x["wait_ms"] for x in rs),
                }
            srows.append({"round": r, "incumbent": vals["incumbent"],
                          "optimized": vals["optimized"]})
        inc_ms = statistics.median(x["inc_ms"] for x in grows)
        opt_ms = statistics.median(x["opt_ms"] for x in grows)
        ratios = [x["ratio"] for x in grows]
        si = [x["incumbent"] for x in srows]
        so = [x["optimized"] for x in srows]
        inc_cmd = statistics.median(x["command_ms"] for x in si)
        opt_cmd = statistics.median(x["command_ms"] for x in so)
        rec = {
            "model": model_tag, "label": shape_label, "tensor": tname,
            "M": M, "K": K, "B": B, "weight_bytes": wbytes,
            "calls_per_forward": count,
            "incumbent": {
                "kernel": kinc, "grid": list(ginc), "threads": list(tinc),
                "group_ms": inc_ms,
                "group_gb_s": (wbytes / 1e9) / (inc_ms / 1000.0),
                "sync_gpu_ms": statistics.median(x["gpu_ms"] for x in si),
                "sync_command_ms": inc_cmd,
                "gflops": (2 * B * M * K / 1e9) / (inc_ms / 1000.0),
            },
            "optimized": {
                "kernel": kopt, "grid": list(gopt), "threads": list(topt),
                "group_ms": opt_ms,
                "group_gb_s": (wbytes / 1e9) / (opt_ms / 1000.0),
                "sync_gpu_ms": statistics.median(x["gpu_ms"] for x in so),
                "sync_command_ms": statistics.median(x["command_ms"] for x in so),
                "gflops": (2 * B * M * K / 1e9) / (opt_ms / 1000.0),
            },
            "speedup_group": inc_ms / opt_ms,
            "speedup_paired_median": 1.0 / statistics.median(ratios),
            "ratio_min": min(ratios), "ratio_max": max(ratios),
            "speedup_sync_gpu": statistics.median(x["gpu_ms"] for x in si) /
                                statistics.median(x["gpu_ms"] for x in so),
            "speedup_client_command": inc_cmd / opt_cmd if opt_cmd else None,
            "bit_differences": diffs,
            "group_rounds": grows,
            "sync_rounds": srows,
        }
        return rec

    out_rows = []
    # GEMV B=1 decode all 27B + 0.8B families.
    for tag, shapes, tensors, wb in (("27b", SHAPES_27B, t27, w27),
                                     ("08b", SHAPES_08B, t08, w08)):
        for label, tname, count in shapes:
            t = tensors[tname]
            M, K = t.dims[1], t.dims[0]
            rec = measure(label, tname, M, K, 1, wb, t.file_offset, count, tag)
            rec["suite"] = "gemv"
            out_rows.append(rec)
            print(f"[GEMV {tag}] {label:18s} inc={rec['incumbent']['group_ms']*1000:7.1f}us "
                  f"opt={rec['optimized']['group_ms']*1000:7.1f}us "
                  f"spd={rec['speedup_paired_median']:.3f}x "
                  f"bw {rec['incumbent']['group_gb_s']:.1f}->{rec['optimized']['group_gb_s']:.1f}GB/s "
                  f"diff={rec['bit_differences']}", flush=True)

    # Batched prefill B sweep on representative 27B + 0.8B shapes.
    gemm27 = ["linear_attn_qkv", "linear_ssm_alpha", "linear_ffn_up",
              "linear_ffn_down", "linear_ssm_out"]
    for label, tname, count in SHAPES_27B:
        if label not in gemm27:
            continue
        t = t27[tname]
        M, K = t.dims[1], t.dims[0]
        for B in (2, 4, 7, 8, 16, 19, 32):
            rec = measure(label, tname, M, K, B, w27, t.file_offset, count, "27b")
            rec["suite"] = "gemm"
            out_rows.append(rec)
            print(f"[GEMM 27b] {label:18s} B={B:2d} "
                  f"inc={rec['incumbent']['group_ms']*1000:8.1f}us "
                  f"opt={rec['optimized']['group_ms']*1000:8.1f}us "
                  f"spd={rec['speedup_paired_median']:.3f}x "
                  f"diff={rec['bit_differences']}", flush=True)
    for label, tname, count in SHAPES_08B:
        if label not in ("08b_qkv", "08b_ffn_up", "08b_ffn_down", "08b_attn_output"):
            continue
        t = t08[tname]
        M, K = t.dims[1], t.dims[0]
        for B in (4, 7, 16, 32):
            rec = measure(label, tname, M, K, B, w08, t.file_offset, count, "08b")
            rec["suite"] = "gemm"
            out_rows.append(rec)
            print(f"[GEMM 08b] {label:18s} B={B:2d} "
                  f"inc={rec['incumbent']['group_ms']*1000:8.1f}us "
                  f"opt={rec['optimized']['group_ms']*1000:8.1f}us "
                  f"spd={rec['speedup_paired_median']:.3f}x "
                  f"diff={rec['bit_differences']}", flush=True)

    # Weighted 27B decode aggregate (448 Q8 projections) and B=32 aggregate.
    def weighted(rows, model, suite, B):
        rs = [r for r in rows if r["model"] == model and r["suite"] == suite
              and r["B"] == B and r["label"] in
              {x[0] for x in (SHAPES_27B if model == "27b" else SHAPES_08B)}]
        if not rs:
            return None
        wb = sum(r["weight_bytes"] * r["calls_per_forward"] for r in rs)
        ti = sum(r["incumbent"]["group_ms"] * r["calls_per_forward"] for r in rs)
        to = sum(r["optimized"]["group_ms"] * r["calls_per_forward"] for r in rs)
        return {"weight_bytes": wb, "inc_ms": ti, "opt_ms": to,
                "inc_gb_s": (wb / 1e9) / (ti / 1000.0),
                "opt_gb_s": (wb / 1e9) / (to / 1000.0),
                "speedup": ti / to}
    weighted_summary = {
        "27b_decode_b1": weighted(out_rows, "27b", "gemv", 1),
        "08b_decode_b1": weighted(out_rows, "08b", "gemv", 1),
    }
    doc = {
        "description": "R003.G.2B final isolated incumbent vs q8opt production dispatch on real GGUF tensors",
        "shader": str(SHADER.relative_to(ROOT)),
        "host_before": host_before,
        "host_after": host_conditions.snapshot(),
        "method": "paired alternating A/B repeated grouped GPU commands with barrier between repetitions (~12 ms target); synchronous single-dispatch GPU/command medians; dates/short-host conditions recorded; bitwise output comparison",
        "rows": out_rows,
        "weighted_summary": weighted_summary,
    }
    Path(a.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {a.out}")
    print(json.dumps(weighted_summary, indent=1))
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
