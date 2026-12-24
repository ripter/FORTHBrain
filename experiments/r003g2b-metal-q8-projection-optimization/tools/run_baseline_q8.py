#!/usr/bin/env python3
"""R003.G.2B Milestone 1 — reproduce current production Q8_0 baseline.

Measures the incumbent production Metal Q8_0 kernels on real GGUF tensor
slices with real-shaped Q8_0 activations:

  * B=1 decode shapes (q8_0_projection_fused2_s32_r1, grid M*32, tx=128)
  * B=32 prefill shapes (q8_0_projection_fused2_t8_r4_b4, tx=64)
  * batch sweep B in {1,2,4,7,8,16,19,32} for representative shapes
  * current-host practical streaming read reference (1 GiB diagnostic)
  * GPU control probe before/after to expose shared-host power/scheduling state

Reports both synchronous single-dispatch GPU time (same boundary as R003.G.1
isolated evidence) and repeated grouped GPU time, plus client-visible command
time. Logical effective bandwidth is weight bytes / GPU time, NOT hardware
DRAM traffic.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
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
PROD_SHADER = ROOT / "experiments/r003g2a-metal-parallel-vsum/metal/kernels.metal"
STREAM_SHADER = ROOT / "experiments/r003g1-metal-performance-characterization/metal/r003g1-bandwidth-kernels.metal"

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


class Bench:
    def __init__(self, shader: Path, reps: int = 7):
        self.host_before = host_conditions.snapshot()
        self.ctx = MetalContext()
        self.shader = shader
        self.lib = self.ctx.library_from_file(shader)
        self.reps = reps
        self._pipe = {}
        self.weight_27b = self.ctx.wrap_file(MODEL_27B)
        self.weight_08b = self.ctx.wrap_file(MODEL_08B)
        self.t27 = {t.name: t for t in parse_gguf_independent(MODEL_27B).tensors}
        self.t08 = {t.name: t for t in parse_gguf_independent(MODEL_08B).tensors}
        # Max activation/output buffers shared by all shapes (overwritten).
        self.xbuf = self.ctx.buffer(32 * (17408 // 32) * 34 + 64, q8_bytes(32, 17408))
        self.ybuf = self.ctx.buffer(32 * 248320 * 4 + 64)
        self.buffers = [self.xbuf, self.ybuf]
        # GPU-state control probe: current production attn_qkv B=1 decode.
        t = self.t27["blk.0.attn_qkv.weight"]
        self.ctrl = {
            "pipe": self.pipe("q8_0_projection_fused2_s32_r1"),
            "buffers": [(self.weight_27b.handle, t.file_offset),
                        (self.xbuf.handle, 0), (self.ybuf.handle, 0)],
            "params": pack_u32s(1, t.dims[1], t.dims[0], 0),
            "grid": (t.dims[1] * 32, 1, 1), "threads": (128, 1, 1),
        }

    def pipe(self, name: str) -> int:
        if name not in self._pipe:
            self._pipe[name] = self.ctx.pipeline(self.lib, name)
        return self._pipe[name]

    def prime(self, attempts: int = 5) -> list[float]:
        probes = []
        for _ in range(attempts):
            self.ctx.group_bench([self.ctrl], repeats=100, barrier_between=True, warmup=0)
            r = self.ctx.bench(self.ctrl["pipe"], self.ctrl["buffers"],
                               self.ctrl["params"], self.ctrl["grid"],
                               self.ctrl["threads"], warmup=2, reps=7)
            probes.append(r["gpu_ms_median"])
            if r["gpu_ms_median"] < 0.22:
                break
        return probes

    def probe(self) -> float:
        r = self.ctx.bench(self.ctrl["pipe"], self.ctrl["buffers"],
                           self.ctrl["params"], self.ctrl["grid"],
                           self.ctrl["threads"], warmup=1, reps=5)
        return r["gpu_ms_median"]

    def measure(self, kernel: str, wb, woff: int, B: int, M: int, K: int,
                wbytes: int, extra: dict | None = None) -> dict:
        if B == 1:
            grid = (M * 32, 1, 1)
            threads = (128, 1, 1)
        elif B < 4:
            grid = (((M + 15) // 16) * 64, (B + 7) // 8, 1)
            threads = (64, 1, 1)
        else:
            grid = (((M + 31) // 32) * 64, (B + 3) // 4, 1)
            threads = (64, 1, 1)
        params = pack_u32s(B, M, K, 0)
        bufs = [(wb.handle, woff), (self.xbuf.handle, 0), (self.ybuf.handle, 0)]
        p = self.pipe(kernel)
        self.prime()
        sync = self.ctx.bench(p, bufs, params, grid, threads,
                              warmup=2, reps=self.reps)
        target_ms = 20.0
        repeats = max(2, min(64, int(round(target_ms / max(sync["gpu_ms_median"], 1e-6)))))
        grp = self.ctx.group_bench(
            [{"pipe": p, "buffers": bufs, "params": params,
              "grid": grid, "threads": threads}],
            repeats=repeats, barrier_between=True, warmup=1)
        post = self.probe()
        g = sync["gpu_ms_median"]
        gg = grp["gpu_ms_per_repeat"]
        out = {
            "kernel": kernel, "B": B, "M": M, "K": K,
            "grid": list(grid), "threads": list(threads),
            "params_byte_capacity_blocks": K // 32,
            "weight_bytes": wbytes,
            "sync_gpu_ms_median": g,
            "sync_gpu_ms_min": sync["gpu_ms_min"],
            "sync_gpu_ms_max": sync["gpu_ms_max"],
            "sync_command_ms_median": self._command_med(p, bufs, params, grid, threads),
            "group_repeats": repeats,
            "group_gpu_ms_per_dispatch": gg,
            "group_gpu_ms_command_median": grp["gpu_ms_median"],
            "post_probe_ms": post,
            "logical_weight_gb_s_sync": (wbytes / 1e9) / (g / 1000.0) if g > 0 else None,
            "logical_weight_gb_s_group": (wbytes / 1e9) / (gg / 1000.0) if gg > 0 else None,
            "logical_flops": 2 * B * M * K,
            "logical_gflops_sync": (2 * B * M * K / 1e9) / (g / 1000.0) if g > 0 else None,
        }
        if extra:
            out.update(extra)
        return out

    def _command_med(self, p, bufs, params, grid, threads) -> float:
        rows = [self.ctx.dispatch(p, bufs, params, grid, threads) for _ in range(5)]
        return statistics.median(r["command_ms"] for r in rows)


def stream_read(ctx: MetalContext, shader: Path) -> dict:
    lib = ctx.library_from_file(shader)
    p = ctx.pipeline(lib, "diag_stream_read")
    nbytes = 1024 * 1024 * 1024
    n4 = nbytes // 16
    b = ctx.buffer(nbytes)
    out = ctx.buffer(64)
    r = ctx.bench(p, [(b.handle, 0), (out.handle, 0)], pack_u32s(n4, 1),
                  (4096 * 128, 1, 1), (128, 1, 1), warmup=1, reps=5)
    return {
        "bytes": nbytes, "gpu_ms_median": r["gpu_ms_median"],
        "logical_gb_s": (nbytes / 1e9) / (r["gpu_ms_median"] / 1000.0),
        "note": "logical read bytes of diagnostic 1 GiB streaming shader; contextual reference, not hardware DRAM counter and not a projection ceiling",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "baseline-q8.json"))
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--shader", default=str(PROD_SHADER))
    ap.add_argument("--batch-sweep", action="store_true")
    a = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    b = Bench(Path(a.shader), reps=a.reps)
    probes_before = b.prime()
    control_before = b.probe()
    stream = stream_read(b.ctx, STREAM_SHADER)
    decode_rows = []
    for label, tname, count in SHAPES_27B:
        t = b.t27[tname]
        M, K = t.dims[1], t.dims[0]
        wbytes = (K // 32) * 34 * M
        row = b.measure("q8_0_projection_fused2_s32_r1", b.weight_27b, t.file_offset,
                        1, M, K, wbytes, {"label": label, "tensor": tname,
                                          "calls_per_forward": count,
                                          "model": "27b"})
        row["weighted_gpu_ms_per_forward"] = row["sync_gpu_ms_median"] * count
        decode_rows.append(row)
        print(f"[27b B=1] {label:18s} M={M:5d} K={K:5d} "
              f"gpu={row['sync_gpu_ms_median']*1000:7.1f}us "
              f"bw={row['logical_weight_gb_s_sync']:6.1f}GB/s", flush=True)
    total_w = sum(r["weight_bytes"] * r["calls_per_forward"] for r in decode_rows)
    total_t = sum(r["weighted_gpu_ms_per_forward"] for r in decode_rows)
    print(f"27b weighted B=1: {total_w/1e9:.3f} GB / {total_t:.3f} ms = {total_w/1e9/(total_t/1000):.1f} GB/s")

    # 0.8B decode shapes (Q8_0 tensors, real counts in production 0.8B model).
    shapes_08 = [
        ("linear_qkv", "blk.0.attn_qkv.weight", (0, 1), 18),
        ("linear_ffn_up", "blk.0.ffn_up.weight", (0, 1), 19),
        ("linear_ffn_gate", "blk.0.ffn_gate.weight", (0, 1), 19),
        ("linear_ffn_down", "blk.0.ffn_down.weight", (0, 1), 19),
        ("full_q", "blk.3.attn_q.weight", (3, 4), 3),
        ("full_k", "blk.3.attn_k.weight", (3, 4), 3),
        ("full_v", "blk.3.attn_v.weight", (3, 4), 6),
        ("full_attn_output", "blk.3.attn_output.weight", (3, 4), 6),
    ]
    rows_08 = []
    for label, tname, _, count in shapes_08:
        t = b.t08[tname]
        M, K = t.dims[1], t.dims[0]
        wbytes = (K // 32) * 34 * M
        row = b.measure("q8_0_projection_fused2_s32_r1", b.weight_08b, t.file_offset,
                        1, M, K, wbytes, {"label": label, "tensor": tname,
                                          "calls_per_forward": count, "model": "08b"})
        row["weighted_gpu_ms_per_forward"] = row["sync_gpu_ms_median"] * count
        rows_08.append(row)
        print(f"[08b B=1] {label:18s} M={M:5d} K={K:5d} "
              f"gpu={row['sync_gpu_ms_median']*1000:7.1f}us "
              f"bw={row['logical_weight_gb_s_sync']:6.1f}GB/s", flush=True)

    # B=32 representative prefill shapes (production t8_r4_b4).
    prefill_rows = []
    for label, tname, count in SHAPES_27B[:-1]:
        t = b.t27[tname]
        M, K = t.dims[1], t.dims[0]
        wbytes = (K // 32) * 34 * M
        row = b.measure("q8_0_projection_fused2_t8_r4_b4", b.weight_27b, t.file_offset,
                        32, M, K, wbytes, {"label": label, "tensor": tname,
                                           "calls_per_forward": count, "model": "27b"})
        row["weighted_gpu_ms_per_forward"] = row["sync_gpu_ms_median"] * count
        prefill_rows.append(row)
        print(f"[27b B=32] {label:18s} M={M:5d} K={K:5d} "
              f"gpu={row['sync_gpu_ms_median']*1000:8.1f}us "
              f"bw={row['logical_weight_gb_s_sync']:6.1f}GB/s "
              f"GFLOP/s={row['logical_gflops_sync']:7.1f}", flush=True)

    sweep = []
    if a.batch_sweep:
        for label, tname in (("linear_attn_qkv", "blk.0.attn_qkv.weight"),
                             ("linear_ffn_up", "blk.0.ffn_up.weight"),
                             ("linear_ffn_down", "blk.0.ffn_down.weight"),
                             ("linear_ssm_out", "blk.0.ssm_out.weight"),
                             ("linear_ssm_alpha", "blk.0.ssm_alpha.weight")):
            t = b.t27[tname]
            M, K = t.dims[1], t.dims[0]
            wbytes = (K // 32) * 34 * M
            for B in (1, 2, 4, 7, 8, 16, 19, 32):
                if B == 1:
                    kern = "q8_0_projection_fused2_s32_r1"
                elif B < 4:
                    kern = "q8_0_projection_fused2_t8_r2_b8"
                else:
                    kern = "q8_0_projection_fused2_t8_r4_b4"
                row = b.measure(kern, b.weight_27b, t.file_offset, B, M, K, wbytes,
                                {"label": label, "tensor": tname, "model": "27b"})
                sweep.append(row)
                print(f"[sweep B={B:2d}] {label:18s} "
                      f"gpu={row['sync_gpu_ms_median']*1000:8.1f}us "
                      f"ms/tok={row['sync_gpu_ms_median']/B*1000:8.2f} "
                      f"GFLOP/s={row['logical_gflops_sync']:7.1f}", flush=True)

    probes_after = b.prime()
    control_after = b.probe()
    doc = {
        "description": "R003.G.2B Milestone 1 reproduced production Q8_0 baseline on real GGUF tensor slices",
        "shader": str(Path(a.shader).relative_to(ROOT)),
        "timing_boundary": "sync_gpu_ms = single synchronous fbm_dispatch_offsets GPUStart/GPUEnd median; group = repeated group-encoded command buffer GPU time / dispatch; command = client-visible single dispatch median",
        "host_before": b.host_before,
        "host_after": host_conditions.snapshot(),
        "gpu_control_probe": {
            "before_ms": control_before, "after_ms": control_after,
            "prime_attempts_before": probes_before,
            "prime_attempts_after": probes_after,
            "note": "current production attn_qkv B=1 s32_r1; fast-state reference from R003.G.1 isolated run 0.1778 ms; slow-state bandwidth-analysis family 0.2638 ms",
        },
        "stream_read_reference": stream,
        "decode_27b": decode_rows,
        "decode_27b_weighted": {
            "weight_bytes": total_w, "sync_gpu_ms": total_t,
            "logical_gb_s": (total_w / 1e9) / (total_t / 1000.0),
        },
        "decode_08b": rows_08,
        "prefill_27b_B32": prefill_rows,
        "batch_sweep_27b": sweep,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"stream read {stream['logical_gb_s']:.1f} GB/s; control before={control_before*1000:.1f}us after={control_after*1000:.1f}us")
    print(f"wrote {out}")
    b.ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
