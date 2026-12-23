#!/usr/bin/env python3
"""R003.G.1 — Isolated production-kernel timing and bandwidth characterization.

Measures representative real model tensor shapes and real 27B GGUF weights
(read-only mmap) for the production kernels used by Metal graph=4, at decode
(B=1) and batched-prefill (B=32) shapes. These are isolated kernel timings,
not complete-model throughput claims. Dispatch geometries and parameter
structs mirror the production Forth wrappers.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from metal_ctypes import MetalContext, pack_u32s, f32_bits  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
_host_conditions = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_host_conditions)

MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
SHADER = ROOT / "experiments/r003f4d-metal-full-attention/metal/kernels.metal"


def realistic_f32(n: int, seed: int = 1234, scale: float = 1.0) -> bytes:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = rng.gauss(0.0, 1.0) * scale
        if rng.random() < 1.0 / 128.0:
            v *= 3.5
        vals.append(v)
    a = array.array("f", vals)
    return a.tobytes()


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


def eps64_bits(model_eps_f32: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(model_eps_f32)))[0]

def rope_table(cap: int, npairs: int, base: float = 10000000.0, nrot: int = 64) -> bytes:
    vals = []
    for pos in range(cap):
        for kk in range(npairs):
            theta = pos * (base ** ((-2.0 * kk) / nrot))
            vals.append(math.sin(theta))
            vals.append(math.cos(theta))
    return struct.pack("<%dd" % len(vals), *vals)




class Bench:
    def __init__(self, out_path: Path, reps: int = 7):
        self.host_before = _host_conditions.snapshot()
        self.ctx = MetalContext()
        self.lib = self.ctx.library_from_file(SHADER)
        self.reps = reps
        self.rows = []
        self.out_path = out_path
        self.model_size = MODEL_27B.stat().st_size
        self.gguf = parse_gguf_independent(MODEL_27B)
        self.tensors = {t.name: t for t in self.gguf.tensors}
        self.weight_buf = self.ctx.wrap_file(MODEL_27B)
        self.eps = float(struct.unpack_from("<f", struct.pack("<f", 9.999999974752427e-07))[0])
        self._cache: dict[str, int] = {}
        self._buffers: dict[str, object] = {}

    def pipe(self, name: str) -> int:
        if name not in self._cache:
            self._cache[name] = self.ctx.pipeline(self.lib, name)
        return self._cache[name]

    def prime_gpu(self) -> None:
        op = getattr(self, "_prime_op", None)
        if op is not None:
            # Short grouped burst keeps shared-host GPU in its boosted state
            # without adding to the measured row's timing.
            self.ctx.group_bench([op], repeats=100, barrier_between=True, warmup=0)

    def add(self, category: str, name: str, kernel: str, shape: dict, grid: tuple,
            threads: tuple, params_bytes: bytes, buffers: list, warmup: int = 2,
            bytes_moved: int = 0, flops: int = 0, extra: dict | None = None,
            reps: int | None = None) -> dict:
        if category != "control_probe":
            self.prime_gpu()
        r = self.ctx.bench(self.pipe(kernel), buffers, params_bytes, grid, threads,
                           warmup=warmup, reps=reps if reps is not None else self.reps)
        g = r["gpu_ms_median"]
        row = {
            "category": category,
            "name": name,
            "kernel": kernel,
            "shape": shape,
            "grid": list(grid),
            "threads": list(threads),
            "gpu_ms_median": g,
            "gpu_ms_min": r["gpu_ms_min"],
            "gpu_ms_max": r["gpu_ms_max"],
            "wait_ms_median": r["wait_ms_median"],
            "bytes_logical": bytes_moved,
            "logical_gb_s": (bytes_moved / 1e9) / (g / 1000.0) if g > 0 and bytes_moved else None,
            "flops": flops,
            "gflops": (flops / 1e9) / (g / 1000.0) if g > 0 and flops else None,
        }
        if extra:
            row.update(extra)
        self.rows.append(row)
        print(f"[{category}] {name:34s} {kernel:38s} B={shape.get('B','-')} "
              f"gpu={g*1000:9.1f}us bw={row['logical_gb_s'] or 0:6.1f}GB/s", flush=True)
        return row

    def category_ops(self) -> None:
        ctx, lib = self.ctx, self.lib
        # Real tensor lookups for 27B.
        def toff(name: str):
            t = self.tensors[name]
            return self.weight_buf.handle, t.file_offset
        def M_K(name: str):
            t = self.tensors[name]
            return t.dims[1], t.dims[0]

        # Q8 input activation max buffer (B=32, K=17408)
        q8_in = ctx.buffer(32 * (17408 // 32) * 34 + 64, q8_bytes(32, 17408))
        q8_out = ctx.buffer(32 * 248320 * 4 + 64)
        # Control probe to detect shared-host GPU slow-state periods. Prime the
        # GPU with a short grouped workload first; shared-host GPU power/scheduling
        # state can otherwise leave early short kernels inflated 2-4x.
        t_ctrl = self.tensors["blk.0.attn_qkv.weight"]
        Mc, Kc = t_ctrl.dims[1], t_ctrl.dims[0]
        ctrl_pipe = self.pipe("q8_0_projection_fused2_s32_r1")
        ctrl_bufs = [(self.weight_buf.handle, t_ctrl.file_offset), (q8_in.handle, 0), (q8_out.handle, 0)]
        ctrl_params = pack_u32s(1, Mc, Kc, 0)
        ctrl_grid = (Mc * 32, 1, 1)
        ctrl_threads = (128, 1, 1)
        ctrl_op = {"pipe": ctrl_pipe, "buffers": ctrl_bufs, "params": ctrl_params,
                   "grid": ctrl_grid, "threads": ctrl_threads}
        self._prime_op = ctrl_op
        for attempt in range(5):
            self.ctx.group_bench([ctrl_op], repeats=200, barrier_between=True, warmup=0)
            rc = self.ctx.bench(ctrl_pipe, ctrl_bufs, ctrl_params, ctrl_grid, ctrl_threads,
                                warmup=2, reps=7)
            print(f"[prime] attempt={attempt} q8_control_gpu={rc['gpu_ms_median']*1000:.1f}us", flush=True)
            if rc["gpu_ms_median"] < 0.4:
                break
        self.add("control_probe", "q8_attn_qkv_control_start", "q8_0_projection_fused2_s32_r1",
                 {"B": 1, "M": Mc, "K": Kc, "model": "27B"},
                 (Mc * 32, 1, 1), (128, 1, 1), pack_u32s(1, Mc, Kc, 0),
                 [(self.weight_buf.handle, t_ctrl.file_offset), (q8_in.handle, 0), (q8_out.handle, 0)],
                 bytes_moved=t_ctrl.nbytes, reps=11)
        # B=1 and B=32 Q8 projection shapes (representative of all trunk families)
        q8_shapes = [
            ("linear_attn_qkv", "blk.0.attn_qkv.weight"),
            ("linear_attn_gate", "blk.0.attn_gate.weight"),
            ("linear_ssm_beta", "blk.0.ssm_beta.weight"),
            ("linear_ssm_alpha", "blk.0.ssm_alpha.weight"),
            ("linear_ssm_out", "blk.0.ssm_out.weight"),
            ("linear_ffn_up", "blk.0.ffn_up.weight"),
            ("linear_ffn_gate", "blk.0.ffn_gate.weight"),
            ("linear_ffn_down", "blk.0.ffn_down.weight"),
            ("full_attn_output", "blk.3.attn_output.weight"),
        ]
        for B, cat, kname, gridfn in [
            (1, "projection_q8_gemv", "q8_0_projection_fused2_s32_r1",
             lambda M, K, B: (M * 32, 1, 1)),
            (32, "projection_q8_gemm", "q8_0_projection_fused2_t8_r4_b4",
             lambda M, K, B: (math.ceil(M / 32) * 64, math.ceil(B / 4), 1)),
        ]:
            threads = (128, 1, 1) if B == 1 else (64, 1, 1)
            for label, tname in q8_shapes:
                M, K = M_K(tname)
                wh, wo = toff(tname)
                wbytes = (K // 32) * 34 * M
                row = self.add(cat, f"{label}_B{B}", "q8_0_projection_fused2_s32_r1" if B == 1
                               else "q8_0_projection_fused2_t8_r4_b4",
                               {"B": B, "M": M, "K": K, "tensor": tname, "model": "27B"},
                               gridfn(M, K, B), threads,
                               pack_u32s(B, M, K, 0),
                               [(wh, wo), (q8_in.handle, 0), (q8_out.handle, 0)],
                               bytes_moved=wbytes + M * B * 4,
                               flops=2 * B * M * K,
                               extra={"weight_bytes": wbytes})
                self._buffers[f"last_{label}"] = row

        # BF16 projections (real tensors, production a6/a6b4)
        bf_shapes = [
            ("full_attn_q", "blk.3.attn_q.weight"),
            ("full_attn_k", "blk.3.attn_k.weight"),
            ("full_attn_v", "blk.3.attn_v.weight"),
            ("output_logits", "output.weight"),
        ]
        bf_x = ctx.buffer(32 * 5120 * 4 + 64, realistic_f32(32 * 5120, seed=31))
        bf_y = ctx.buffer(32 * 248320 * 4 + 64)
        for B, cat in [(1, "projection_bf16_gemv"), (32, "projection_bf16_gemm")]:
            for label, tname in bf_shapes:
                M, K = M_K(tname)
                wh, wo = toff(tname)
                if B >= 16 and M < 65536:
                    pipe = "bf16_a6_strict_dd_cert_s8_b4"
                    gx = math.ceil(M / 16) * 128
                    gy = math.ceil(B / 4)
                    tx = 128
                else:
                    pipe = "bf16_a6_strict_dd_cert_s8"
                    gx = math.ceil(M / 16) * 128
                    gy = B
                    tx = 128
                wbytes = M * K * 2
                self.add(cat, f"{label}_B{B}", pipe,
                         {"B": B, "M": M, "K": K, "tensor": tname, "model": "27B"},
                         (gx, gy, 1), (tx, 1, 1),
                         pack_u32s(B, M, K, M),
                         [(wh, wo), (bf_x.handle, 0), (bf_y.handle, 0)],
                         bytes_moved=wbytes + B * (K * 4 + M * 4),
                         flops=2 * B * M * K,
                         extra={"weight_bytes": wbytes})
                # keep output logits buffer big enough for B=32 * M
        # Q8 input sizes per tensor are <= 17408; q8_in has 32 rows padded; for
        # shapes with K!=17408 the kernel indexes B*K//32 blocks contiguously.
        # We constructed q8_in with K=17408 blocks per row, which is larger than
        # needed and still valid for any K <= 17408 (row stride is K blocks in
        # the kernel, so data is interpreted compactly from offset 0).

        # Recurrent elementwise / normalization kernels at 27B shapes, B=1 and B=32
        d = 5120
        ff = 17408
        qdim = 6144
        conv_dim = 10240
        n_v, n_k, s_k = 48, 16, 128
        value_dim = n_v * s_k
        key_dim = n_k * s_k
        eps_bits = eps64_bits(self.eps)
        eps_lo, eps_hi = eps_bits & 0xFFFFFFFF, eps_bits >> 32
        # Generic owned buffers
        xbuf = ctx.buffer(max(32 * ff, 32 * d) * 4 + 64, realistic_f32(max(32 * ff, 32 * d), 41))
        ybuf = ctx.buffer(max(32 * ff, 32 * d) * 4 + 64)
        wbuf = ctx.buffer(ff * 4 + 64, realistic_f32(ff, 42))
        zbits = ctx.buffer(ff * 4 + 64, realistic_f32(ff, 43))
        q8dst = ctx.buffer(32 * (ff // 32) * 34 + 64)
        gatebuf = ctx.buffer(32 * ff * 4 + 64, realistic_f32(32 * ff, 44))
        upbuf = ctx.buffer(32 * ff * 4 + 64, realistic_f32(32 * ff, 45))
        swibuf = ctx.buffer(32 * ff * 4 + 64)
        vec2 = ctx.buffer(32 * d * 4 + 64, realistic_f32(32 * d, 46))
        vec3 = ctx.buffer(32 * d * 4 + 64)

        for B in (1, 32):
            # RMSNorm full-row (d=5120)
            rows, cols = B, d
            self.add("shared_rmsnorm", f"rmsnorm_f32_exact_B{B}", "rmsnorm_f32_exact",
                     {"B": B, "rows": rows, "cols": cols, "model": "27B"},
                     (rows * 256, 1, 1), (256, 1, 1),
                     pack_u32s(rows, cols, eps_lo, eps_hi),
                     [(xbuf.handle, 0), (wbuf.handle, 0), (ybuf.handle, 0)],
                     bytes_moved=rows * cols * 12,
                     extra={"domain": "realistic normal+outliers"})
            # per-head recurrent RMSNorm: rows=B*n_v, cols=s_k
            rows_h = B * n_v
            self.add("recurrent_norm", f"rmsnorm_head_B{B}", "rmsnorm_head_f32_exact",
                     {"B": B, "rows": rows_h, "cols": s_k, "model": "27B"},
                     (math.ceil(rows_h / 4) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(rows_h, s_k, eps_lo, eps_hi),
                     [(xbuf.handle, 0), (wbuf.handle, 0), (ybuf.handle, 0)],
                     bytes_moved=rows_h * s_k * 12)
            # attention head RMSNorm
            rows_a = B * 24
            self.add("attention_qk_norm", f"attn_rmsnorm_head_B{B}", "r4d_attn_rmsnorm_head_f32_exact",
                     {"B": B, "rows": rows_a, "cols": 256, "model": "27B"},
                     (math.ceil(rows_a / 4) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(rows_a, 256, 512, 256, eps_lo, eps_hi, 0, 0),
                     [(xbuf.handle, 0), (wbuf.handle, 0), (ybuf.handle, 0)],
                     bytes_moved=rows_a * 256 * 12)
            # activation quantization d, qdim, ff
            for label, cnt in [("d", d), ("qdim", qdim), ("ff", ff)]:
                nblk = cnt * B // 32
                tgs = (nblk + 3) // 4
                self.add("projection_activation_quant", f"quant_f32_q8_{label}_B{B}",
                         "quantize_f32_q8_0_exact",
                         {"B": B, "count": cnt * B, "model": "27B"},
                         (tgs * 128, 1, 1), (128, 1, 1),
                         pack_u32s(cnt * B, 0, 0, 0),
                         [(xbuf.handle, 0), (q8dst.handle, 0)],
                         bytes_moved=cnt * B * 4)
            # residual add, SwiGLU
            self.add("shared_residual", f"vec_add_f32_exact_B{B}", "vec_add_f32_exact",
                     {"B": B, "count": d * B, "model": "27B"},
                     (math.ceil(d * B / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(d * B, 0, 0, 0),
                     [(xbuf.handle, 0), (vec2.handle, 0), (vec3.handle, 0)],
                     bytes_moved=d * B * 12)
            self.add("shared_swiglu", f"silu_mul_f32_exact_B{B}", "silu_mul_f32_exact",
                     {"B": B, "count": ff * B, "model": "27B"},
                     (math.ceil(ff * B / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(ff * B, 0, 0, 0),
                     [(gatebuf.handle, 0), (upbuf.handle, 0), (swibuf.handle, 0)],
                     bytes_moved=ff * B * 12)
            self.add("recurrent_gating", f"silu_qdim_B{B}", "silu_mul_f32_exact",
                     {"B": B, "count": qdim * B, "model": "27B"},
                     (math.ceil(qdim * B / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(qdim * B, 0, 0, 0),
                     [(gatebuf.handle, 0), (upbuf.handle, 0), (swibuf.handle, 0)],
                     bytes_moved=qdim * B * 12)

        # Recurrent kernels (synthetic buffers sized for 27B; real shapes)
        # buffers
        nv_buf = n_v * B if False else 48
        sig_in = ctx.buffer(32 * n_v * 4 + 64, realistic_f32(32 * n_v, 51))
        sig_out = ctx.buffer(32 * n_v * 4 + 64)
        dtb = ctx.buffer(n_v * 4 + 64, realistic_f32(n_v, 52))
        abuf = ctx.buffer(n_v * 4 + 64, realistic_f32(n_v, 53))
        gbuf = ctx.buffer(32 * n_v * 4 + 64)
        _drng = random.Random(58)
        decay_bytes = struct.pack("<%dd" % (32 * n_v),
                                  *[math.exp(-abs(_drng.gauss(0.0, 1.0)) * 0.5) for _ in range(32 * n_v)])
        decaybuf = ctx.buffer(32 * n_v * 8 + 64, decay_bytes)
        decay_gate = ctx.buffer(32 * n_v * 8 + 64)
        beta_dn = ctx.buffer(32 * n_v * 4 + 64, realistic_f32(32 * n_v, 59, 0.5))
        qk_dn = ctx.buffer(32 * 2 * key_dim * 4 + 64, realistic_f32(32 * 2 * key_dim, 60))
        v_dn = ctx.buffer(32 * conv_dim * 4 + 64, realistic_f32(32 * conv_dim, 61))
        conv_qkv = ctx.buffer(32 * conv_dim * 4 + 64, realistic_f32(32 * conv_dim, 54))
        conv_w = ctx.buffer(conv_dim * 4 * 4 + 64, realistic_f32(conv_dim * 4, 55))
        hist_in = ctx.buffer(conv_dim * 3 * 4 + 64, realistic_f32(conv_dim * 3, 56))
        conv_out = ctx.buffer(32 * conv_dim * 4 + 64)
        newhist = ctx.buffer(conv_dim * 3 * 4 + 64)
        qk_out = ctx.buffer(32 * 2 * key_dim * 4 + 64)
        state = ctx.buffer(n_v * s_k * s_k * 4 + 64, realistic_f32(n_v * s_k * s_k, 57, 0.02))
        vbuf = ctx.buffer(32 * conv_dim * 4 + 64, realistic_f32(32 * conv_dim, 58))
        del_out = ctx.buffer(32 * value_dim * 4 + 64)
        for B in (1, 32):
            ncount = B * n_v
            self.add("recurrent_sigmoid", f"ssm_sigmoid_B{B}", "ssm_sigmoid_f32_exact",
                     {"B": B, "count": ncount, "model": "27B"},
                     (math.ceil(ncount / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(ncount, 0, 0, 0),
                     [(sig_in.handle, 0), (sig_out.handle, 0)],
                     bytes_moved=ncount * 8)
            self.add("recurrent_gating", f"ssm_gate_decay_B{B}", "ssm_gate_decay_f32_exact",
                     {"B": B, "n_v": n_v, "model": "27B"},
                     (math.ceil(ncount / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(B, n_v, 0, 0),
                     [(sig_in.handle, 0), (dtb.handle, 0), (abuf.handle, 0),
                      (gbuf.handle, 0), (decay_gate.handle, 0)],
                     bytes_moved=ncount * 16)
            self.add("recurrent_conv1d", f"ssm_conv1d_B{B}", "ssm_conv1d_silu_f32_exact",
                     {"B": B, "conv_dim": conv_dim, "kernel": 4, "model": "27B"},
                     (math.ceil(B * conv_dim / 128) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(B, conv_dim, 4, 0),
                     [(conv_qkv.handle, 0), (hist_in.handle, 0), (conv_w.handle, 0),
                      (conv_out.handle, 0), (newhist.handle, 0)],
                     bytes_moved=B * conv_dim * 4 * 3)
            # commit hist count = conv_dim * (kernel-1)
            cnt_commit = conv_dim * 3
            grid_c = ((cnt_commit + 3) // 4 + 127) // 128 * 128
            self.add("recurrent_conv1d", f"ssm_commit_hist_B{B}", "ssm_conv1d_commit_hist",
                     {"B": B, "count": cnt_commit, "model": "27B"},
                     (grid_c, 1, 1), (128, 1, 1),
                     pack_u32s(cnt_commit, 0, 0, 0),
                     [(newhist.handle, 0), (hist_in.handle, 0)],
                     bytes_moved=cnt_commit * 4)
            # L2 norm
            nheads = B * 2 * n_k
            self.add("recurrent_norm", f"ssm_l2_norm_B{B}", "ssm_l2_norm_f32_exact",
                     {"B": B, "conv_dim": conv_dim, "n_k": n_k, "s_k": s_k, "model": "27B"},
                     (math.ceil(nheads / 4) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(B, conv_dim, n_k, s_k, eps_lo, eps_hi),
                     [(conv_out.handle, 0), (qk_out.handle, 0)],
                     bytes_moved=nheads * s_k * 8)
            # DeltaNet (stateful: reset state before every dispatch so repeated
            # timing reps do not accumulate 9*B tokens of decay/fallback state)
            rows_state = n_v * s_k
            state0 = realistic_f32(n_v * s_k * s_k, 57, 0.02)
            delta_pipe = self.pipe("ssm_delta_f32_exact")
            delta_params = pack_u32s(B, n_v, n_k, s_k, conv_dim, 4096, 2 * key_dim, 0)
            delta_grid = (math.ceil(rows_state / 4) * 128, 1, 1)
            delta_threads = (128, 1, 1)
            delta_bufs = [(state.handle, 0), (qk_dn.handle, 0), (v_dn.handle, 0),
                          (decaybuf.handle, 0), (beta_dn.handle, 0), (del_out.handle, 0)]
            self.prime_gpu()
            delta_samples = []
            for di in range(2 + self.reps):
                state.write(state0, 0)
                r = ctx.dispatch(delta_pipe, delta_bufs, delta_params, delta_grid, delta_threads)
                if di >= 2:
                    delta_samples.append(r["gpu_ms"])
            delta_samples.sort()
            gmed = delta_samples[len(delta_samples) // 2]
            row = {
                "category": "recurrent_delta", "name": f"ssm_delta_B{B}",
                "kernel": "ssm_delta_f32_exact",
                "shape": {"B": B, "n_v": n_v, "n_k": n_k, "s_k": s_k,
                          "v_stride": conv_dim, "v_col_offset": 4096, "model": "27B"},
                "grid": list(delta_grid), "threads": list(delta_threads),
                "gpu_ms_median": gmed, "gpu_ms_min": delta_samples[0],
                "gpu_ms_max": delta_samples[-1], "wait_ms_median": r["wait_ms"],
                "bytes_logical": B * n_v * s_k * s_k * 8 + B * (2 * key_dim + conv_dim) * 4,
                "logical_gb_s": (B * n_v * s_k * s_k * 8 + B * (2 * key_dim + conv_dim) * 4) / 1e9 / (gmed / 1000.0),
                "flops": 2 * B * n_v * s_k * s_k,
                "gflops": (2 * B * n_v * s_k * s_k) / 1e9 / (gmed / 1000.0),
                "note": "state reset to identical initial buffer before each dispatch",
            }
            self.rows.append(row)
            print(f"[recurrent_delta] {row['name']:34s} ssm_delta_f32_exact B={B} "
                  f"gpu={gmed*1000:9.1f}us", flush=True)

        # Attention kernels: fixed-shape operations (B=1 decode, B=32 prefill)
        nh, nkv, hd = 24, 4, 256
        qdim_a = nh * hd
        kvdim_a = nkv * hd
        nrot = 64
        npairs = nrot // 2
        cap = 4096
        # q/qg buffer, qk buffer, gate
        qg_buf = ctx.buffer(32 * 2 * qdim_a * 4 + 64, realistic_f32(32 * 2 * qdim_a, 61))
        qk_buf = ctx.buffer(32 * 2 * kvdim_a * 4 + 64, realistic_f32(32 * 2 * kvdim_a, 62))
        k_raw = ctx.buffer(32 * kvdim_a * 4 + 64, realistic_f32(32 * kvdim_a, 67))
        gated_buf = ctx.buffer(32 * qdim_a * 4 + 64)
        rope_tbl = ctx.buffer(cap * npairs * 16 + 64, rope_table(cap, npairs, nrot=nrot))
        kvk_big = ctx.buffer(cap * kvdim_a * 4 + 64)  # per-layer buffer, offsets tested
        kvv_big = ctx.buffer(cap * kvdim_a * 4 + 64, realistic_f32(cap * kvdim_a, 64))
        # mask for capacity test: allocate combined 16-layer KV 256MB? we can
        # test using a larger buffer with layer offset 15*cap*kvdim*4.
        kvk_all = ctx.buffer(16 * cap * kvdim_a * 4 + 64)
        kvv_all = ctx.buffer(16 * cap * kvdim_a * 4 + 64)
        probs_full = ctx.buffer(32 * nh * cap * 4 + 64, realistic_f32(32 * nh * cap, 66))
        maxbuf = ctx.buffer(32 * nh * 4 + 64)
        expbuf = ctx.buffer(32 * nh * cap * 8 + 64)
        out_qdim = ctx.buffer(32 * qdim_a * 4 + 64)
        for B in (1, 32):
            # q/k head norm
            rows = B * nh
            self.add("attention_qk_norm", f"attn_qnorm_B{B}", "r4d_attn_rmsnorm_head_f32_exact",
                     {"B": B, "rows": rows, "cols": hd, "model": "27B"},
                     (math.ceil(rows / 4) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(rows, hd, 2 * hd, hd, eps_lo, eps_hi, 0, 0),
                     [(qg_buf.handle, 0), (wbuf.handle, 0), (gated_buf.handle, 0)],
                     bytes_moved=rows * hd * 12)
            rows_k = B * nkv
            self.add("attention_qk_norm", f"attn_knorm_B{B}", "r4d_attn_rmsnorm_head_f32_exact",
                     {"B": B, "rows": rows_k, "cols": hd, "model": "27B"},
                     (math.ceil(rows_k / 4) * 128, 1, 1), (128, 1, 1),
                     pack_u32s(rows_k, hd, hd, hd, eps_lo, eps_hi, 0, 0),
                     [(k_raw.handle, 0), (wbuf.handle, 0), (qk_buf.handle, 0)],
                     bytes_moved=rows_k * hd * 8)
            # rope q and k
            for label, heads in (("q", nh), ("k", nkv)):
                total = B * heads * npairs
                self.add("attention_rope", f"attn_rope_{label}_B{B}", "r4d_attn_rope_neox_exact",
                         {"B": B, "heads": heads, "hd": hd, "nrot": nrot, "model": "27B"},
                         (total, 1, 1), (128, 1, 1),
                         pack_u32s(B, heads, hd, nrot, hd, npairs, 0, 0),
                         [(gated_buf.handle if label == "q" else qk_buf.handle, 0),
                          (rope_tbl.handle, 0)],
                         bytes_moved=total * 16)
            # kv write (slot0=0, cap=4096)
            total_kv = B * kvdim_a
            self.add("attention_kv_write", f"attn_kvwrite_B{B}", "r4d_attn_kv_write",
                     {"B": B, "kv_dim": kvdim_a, "slot0": 0, "cap": cap, "model": "27B"},
                     (total_kv, 1, 1), (128, 1, 1),
                     pack_u32s(B, kvdim_a, 0, cap),
                     [(qk_buf.handle, 0), (gated_buf.handle, 0),
                      (kvk_big.handle, 0), (kvv_big.handle, 0)],
                     bytes_moved=total_kv * 16)
            # gate
            cnt = B * qdim_a
            self.add("attention_gate", f"attn_gate_B{B}", "r4d_attn_gate_sigmoid_mul_f32_exact",
                     {"B": B, "qdim": qdim_a, "hd": hd, "model": "27B"},
                     (cnt, 1, 1), (128, 1, 1),
                     pack_u32s(B, nh, hd, qdim_a, 0, 0),
                     [(gated_buf.handle, 0), (qg_buf.handle, 0), (gated_buf.handle, 0)],
                     bytes_moved=cnt * 16)

        # Attention score/softmax/vsum scaling at representative populated lengths
        # (decode B=1, slot0=L-1). Same KV buffer; capacity 4096.
        for L in (55, 166, 547, 1352):
            slot0 = L - 1
            B = 1
            probs = ctx.buffer(L * nh * 4 + 64, realistic_f32(L * nh, 71))
            # scores use qk_buf[0..qdim] and kvk_big[0..L*kvdim]
            kvk_big.fill(0)
            kvk_big.write(realistic_f32(L * kvdim_a, 72), 0)
            # fill KV V for vsum (already realistic); probs should be positive
            positive = array.array("f", [abs(x) for x in array.array("f", probs.read(L * nh * 4))])
            probs.write(positive.tobytes(), 0)
            maxb = ctx.buffer(nh * 4 + 64)
            expb = ctx.buffer(nh * L * 8 + 64)
            outb = ctx.buffer(qdim_a * 4 + 64)
            self.add("attention_scores", f"scores_L{L}_B1", "r4d_attn_scores_f32_exact",
                     {"B": 1, "max_nvalid": L, "nh": nh, "nkv": nkv, "hd": hd,
                      "slot0": slot0, "prob_stride": L, "L": L, "model": "27B"},
                     (L, nh, 1), (32, 1, 1),
                     pack_u32s(1, L, nh, nkv, hd, qdim_a, kvdim_a, 0x3D800000, slot0, L, 0, 0),
                     [(qg_buf.handle, 0), (kvk_big.handle, 0), (probs.handle, 0)],
                     bytes_moved=L * nh * hd * 8 + L * nh * 4,
                     flops=2 * L * nh * hd)
            self.add("attention_softmax", f"smax_L{L}_B1", "r4d_attn_softmax_max_f32",
                     {"B": 1, "nh": nh, "slot0": slot0, "prob_stride": L, "L": L},
                     (nh, 1, 1), (128, 1, 1),
                     pack_u32s(1, nh, slot0, L, 0, 0),
                     [(probs.handle, 0), (maxb.handle, 0)],
                     bytes_moved=L * nh * 8)
            self.add("attention_softmax", f"sexp_L{L}_B1", "r4d_attn_exp_f64_exact",
                     {"B": 1, "nh": nh, "slot0": slot0, "prob_stride": L, "L": L},
                     (L, nh, 1), (32, 1, 1),
                     pack_u32s(1, nh, slot0, L, 0, 0),
                     [(probs.handle, 0), (maxb.handle, 0), (expb.handle, 0)],
                     bytes_moved=L * nh * 16)
            self.add("attention_softmax", f"snorm_L{L}_B1", "r4d_attn_softmax_norm_f32_exact",
                     {"B": 1, "nh": nh, "slot0": slot0, "prob_stride": L, "L": L},
                     (nh, 1, 1), (128, 1, 1),
                     pack_u32s(1, nh, slot0, L, 0, 0),
                     [(expb.handle, 0), (probs.handle, 0)],
                     bytes_moved=L * nh * 16)
            groups = (hd + 63) // 64
            self.add("attention_vsum", f"vsum_L{L}_B1", "r4d_attn_vsum_f32_exact",
                     {"B": 1, "nh": nh, "nkv": nkv, "hd": hd, "slot0": slot0,
                      "prob_stride": L, "groups": groups, "L": L},
                     (groups, nh, 1), (32, 1, 1),
                     pack_u32s(1, nh, nkv, hd, qdim_a, kvdim_a, L, slot0, groups, 0, 0, 0),
                     [(probs.handle, 0), (kvv_big.handle, 0), (outb.handle, 0)],
                     bytes_moved=L * nh * hd * 8)

        # Batched prefill attention stages at B=32, later chunk slot0=128 (L=160)
        Bp, L0p, Lp = 32, 128, 160
        qdim_p, kvdim_p = qdim_a, kvdim_a
        probs_p = ctx.buffer(Bp * nh * Lp * 4 + 64, realistic_f32(Bp * nh * Lp, 91))
        maxb_p = ctx.buffer(Bp * nh * 4 + 64)
        expb_p = ctx.buffer(Bp * nh * Lp * 8 + 64)
        outb_p = ctx.buffer(Bp * qdim_p * 4 + 64)
        kvk_big.write(realistic_f32(Lp * kvdim_p, 92), 0)
        kvv_big.write(realistic_f32(Lp * kvdim_p, 93), 0)
        self.add("attention_scores", "scores_B32_slot128", "r4d_attn_scores_f32_exact",
                 {"B": Bp, "slot0": L0p, "max_nvalid": Lp, "nh": nh, "nkv": nkv,
                  "hd": hd, "prob_stride": Lp, "model": "27B"},
                 (Lp, Bp * nh, 1), (32, 1, 1),
                 pack_u32s(Bp, Lp, nh, nkv, hd, qdim_p, kvdim_p, 0x3D800000, L0p, Lp, 0, 0),
                 [(gated_buf.handle, 0), (kvk_big.handle, 0), (probs_p.handle, 0)],
                 bytes_moved=Bp * nh * Lp * hd * 8 + Bp * nh * Lp * 4,
                 flops=2 * nh * hd * (Bp * (L0p + 1) + Bp * (Bp - 1) / 2))
        self.add("attention_softmax", "smax_B32_slot128", "r4d_attn_softmax_max_f32",
                 {"B": Bp, "slot0": L0p, "nh": nh, "prob_stride": Lp},
                 (Bp * nh, 1, 1), (128, 1, 1),
                 pack_u32s(Bp, nh, L0p, Lp, 0, 0),
                 [(probs_p.handle, 0), (maxb_p.handle, 0)],
                 bytes_moved=Bp * nh * Lp * 8)
        self.add("attention_softmax", "sexp_B32_slot128", "r4d_attn_exp_f64_exact",
                 {"B": Bp, "slot0": L0p, "nh": nh, "prob_stride": Lp},
                 (Lp, Bp * nh, 1), (32, 1, 1),
                 pack_u32s(Bp, nh, L0p, Lp, 0, 0),
                 [(probs_p.handle, 0), (maxb_p.handle, 0), (expb_p.handle, 0)],
                 bytes_moved=Bp * nh * Lp * 16)
        self.add("attention_softmax", "snorm_B32_slot128", "r4d_attn_softmax_norm_f32_exact",
                 {"B": Bp, "slot0": L0p, "nh": nh, "prob_stride": Lp},
                 (Bp * nh, 1, 1), (128, 1, 1),
                 pack_u32s(Bp, nh, L0p, Lp, 0, 0),
                 [(expb_p.handle, 0), (probs_p.handle, 0)],
                 bytes_moved=Bp * nh * Lp * 16)
        groups_p = (hd + 63) // 64
        self.add("attention_vsum", "vsum_B32_slot128", "r4d_attn_vsum_f32_exact",
                 {"B": Bp, "slot0": L0p, "nh": nh, "nkv": nkv, "hd": hd,
                  "prob_stride": Lp, "groups": groups_p},
                 (groups_p, Bp * nh, 1), (32, 1, 1),
                 pack_u32s(Bp, nh, nkv, hd, qdim_p, kvdim_p, Lp, L0p, groups_p, 0, 0, 0),
                 [(probs_p.handle, 0), (kvv_big.handle, 0), (outb_p.handle, 0)],
                 bytes_moved=Bp * nh * Lp * hd * 8)

        # Capacity/layer-offset sensitivity at L=547: layer 0 offset vs layer 15
        L = 547
        slot0 = L - 1
        probs = ctx.buffer(L * nh * 4 + 64, realistic_f32(L * nh, 81))
        maxb = ctx.buffer(nh * 4 + 64)
        expb = ctx.buffer(nh * L * 8 + 64)
        outb = ctx.buffer(qdim_a * 4 + 64)
        groups = (hd + 63) // 64
        layer_off = 15 * cap * kvdim_a * 4
        kvk_all.write(realistic_f32(L * kvdim_a, 82), 0)
        kvk_all.write(realistic_f32(L * kvdim_a, 83), layer_off)
        kvv_all.write(realistic_f32(L * kvdim_a, 84), 0)
        kvv_all.write(realistic_f32(L * kvdim_a, 85), layer_off)
        for tag, off in (("layer0", 0), ("layer15", layer_off)):
            self.add("attention_scores", f"scores_L547_{tag}_cap4096", "r4d_attn_scores_f32_exact",
                     {"B": 1, "L": L, "capacity": cap, "layer_offset": off},
                     (L, nh, 1), (32, 1, 1),
                     pack_u32s(1, L, nh, nkv, hd, qdim_a, kvdim_a, 0x3D800000, slot0, L, 0, 0),
                     [(qg_buf.handle, 0), (kvk_all.handle, off), (probs.handle, 0)],
                     bytes_moved=L * nh * hd * 8 + L * nh * 4,
                     flops=2 * L * nh * hd)
            self.add("attention_vsum", f"vsum_L547_{tag}_cap4096", "r4d_attn_vsum_f32_exact",
                     {"B": 1, "L": L, "capacity": cap, "layer_offset": off},
                     (groups, nh, 1), (32, 1, 1),
                     pack_u32s(1, nh, nkv, hd, qdim_a, kvdim_a, L, slot0, groups, 0, 0, 0),
                     [(probs.handle, 0), (kvv_all.handle, off), (outb.handle, 0)],
                     bytes_moved=L * nh * hd * 8)

        # 0.8B representative shapes: d=1024, ff=3584, nh=8,nkv=2,hd=256,
        # conv_dim=6144, n_v=16, n_k=16, s_k=128, qdim=2048, kvdim=512.
        # Q8 decode and BF16-style (0.8B uses F16 CPU for 3 blocks; Q8 elsewhere)
        q8_08 = [
            ("08b_linear_qkv", "blk.0.attn_qkv.weight"),
            ("08b_linear_ffn_up", "blk.0.ffn_up.weight"),
            ("08b_full_qkv", "blk.2.attn_q.weight"),
        ]
        # Use 27B buffer only? Create 0.8B model mmap for real weights.
        model08 = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
        if model08.exists():
            gg08 = parse_gguf_independent(model08)
            t08 = {t.name: t for t in gg08.tensors}
            b08 = ctx.wrap_file(model08)
            q8in08 = ctx.buffer(32 * (3584 // 32) * 34 + 64, q8_bytes(32, 3584))
            q8out08 = ctx.buffer(32 * 248320 * 4 + 64)
            for label, tname in [
                ("08b_linear_qkv", "blk.0.attn_qkv.weight"),
                ("08b_linear_ffn_up", "blk.0.ffn_up.weight"),
            ]:
                t = t08[tname]
                M, K = t.dims[1], t.dims[0]
                for B, cat, pipe, grid, tx in [
                    (1, "projection_q8_gemv", "q8_0_projection_fused2_s32_r1",
                     (M * 32, 1, 1), 128),
                    (32, "projection_q8_gemm", "q8_0_projection_fused2_t8_r4_b4",
                     (math.ceil(M / 32) * 64, math.ceil(B / 4), 1), 64),
                ]:
                    self.add(cat, f"{label}_B{B}", pipe,
                             {"B": B, "M": M, "K": K, "model": "08B"},
                             grid, (tx, 1, 1), pack_u32s(B, M, K, 0),
                             [(b08.handle, t.file_offset), (q8in08.handle, 0),
                              (q8out08.handle, 0)],
                             bytes_moved=(K // 32) * 34 * M + B * M * 4,
                             flops=2 * B * M * K,
                             extra={"weight_bytes": (K // 32) * 34 * M})

        # End control probe (same kernel/shape)
        self.add("control_probe", "q8_attn_qkv_control_end", "q8_0_projection_fused2_s32_r1",
                 {"B": 1, "M": Mc, "K": Kc, "model": "27B"},
                 (Mc * 32, 1, 1), (128, 1, 1), pack_u32s(1, Mc, Kc, 0),
                 [(self.weight_buf.handle, t_ctrl.file_offset), (q8_in.handle, 0), (q8_out.handle, 0)],
                 bytes_moved=t_ctrl.nbytes, reps=11)

    def write(self) -> None:
        self.host_after = _host_conditions.snapshot()
        doc = {
            "description": "Isolated production Metal kernel timings on 27B/0.8B real tensor shapes and weights (not complete-model throughput)",
            "host_before": self.host_before,
            "host_after": self.host_after,
            "method": "production shader, production dispatch geometry/params, synchronous bridge dispatch GPUStart/GPUEnd median; logical bytes/flops exclude repeated DRAM/cache traffic",
            "reps": self.reps,
            "source_shader": str(SHADER.relative_to(ROOT)),
            "shader_sha256": __import__("hashlib").sha256(SHADER.read_bytes()).hexdigest(),
            "model": str(MODEL_27B),
            "rows": self.rows,
        }
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {self.out_path} rows={len(self.rows)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "isolated-kernels.json"))
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()
    b = Bench(Path(args.out), reps=args.reps)
    try:
        b.category_ops()
        b.write()
    finally:
        b.ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
