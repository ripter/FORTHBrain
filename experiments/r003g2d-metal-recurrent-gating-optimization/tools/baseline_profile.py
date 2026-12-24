#!/usr/bin/env python3
"""R003.G.2D Milestone 1 — isolated baseline profile of the production
R003.G.2C recurrent gating / decay / sigmoid kernels and component breakdown
probes (archived shader read-only; diagnostics compiled only in a temporary
shader copy)."""
from __future__ import annotations

import array
import json
import random
import statistics
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g2d"
BASE_SHADER = ROOT / "experiments/r003g2c-metal-bf16-projection-optimization/metal/kernels.metal"

sys.path.insert(0, str(ROOT / "experiments/r003g1-metal-performance-characterization/tools"))
from metal_ctypes import MetalContext, pack_u32s  # noqa: E402

DIAG = r'''
// R003.G.2D baseline breakdown diagnostics (qualification-only copy).
kernel void r2d_diag_softplus(device const uint *alpha_bits [[buffer(0)]],
                              device const uint *dtb_bits   [[buffer(1)]],
                              device uint *out_bits         [[buffer(2)]],
                              constant GateDecayParams &p   [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    Sd sal = sd_from_f32_bits(alpha_bits[idx]);
    Sd sdt = sd_from_f32_bits(dtb_bits[h]);
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL};
    Sd sp;
    if (x.cls == 3u) sp = x;
    else if (sd_cmp(x, TWENTY) > 0) sp = x;
    else {
        Sd ex = sd_exp_exact_hi(x);
        Sd ep1 = sd_add_ieee(ex, SD_ONE);
        sp = sd_ln_exact(ep1);
    }
    out_bits[idx] = sd_to_f32_bits_signed(sp);
}
kernel void r2d_diag_exp_only(device const uint *alpha_bits [[buffer(0)]],
                              device const uint *dtb_bits   [[buffer(1)]],
                              device uint *out_bits         [[buffer(2)]],
                              constant GateDecayParams &p   [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    Sd sal = sd_from_f32_bits(alpha_bits[idx]);
    Sd sdt = sd_from_f32_bits(dtb_bits[h]);
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    Sd ex = sd_exp_exact_hi(x);
    out_bits[idx] = sd_to_f32_bits_signed(ex);
}
kernel void r2d_diag_gate_g(device const uint *alpha_bits [[buffer(0)]],
                            device const uint *dtb_bits   [[buffer(1)]],
                            device const uint *a_bits     [[buffer(2)]],
                            device uint *out_bits         [[buffer(3)]],
                            constant GateDecayParams &p   [[buffer(4)]],
                            uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    Sd sal = sd_from_f32_bits(alpha_bits[idx]);
    Sd sdt = sd_from_f32_bits(dtb_bits[h]);
    Sd sa = sd_from_f32_bits(a_bits[h]);
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL};
    Sd sp;
    if (x.cls == 3u) sp = x;
    else if (sd_cmp(x, TWENTY) > 0) sp = x;
    else {
        Sd ex = sd_exp_exact_hi(x);
        Sd ep1 = sd_add_ieee(ex, SD_ONE);
        sp = sd_ln_exact(ep1);
    }
    Sd g_sd = (sa.cls == 3u) ? sa : sd_mul_exact(sp, sa);
    out_bits[idx] = sd_to_f32_bits_signed(g_sd);
}
kernel void r2d_diag_decay_exp(device const uint *g_bits [[buffer(0)]],
                               device ulong *decay_bits [[buffer(1)]],
                               constant ExecElemParams &p [[buffer(2)]],
                               uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    Sd g_sd = sd_from_f32_bits(g_bits[idx]);
    decay_bits[idx] = sd_to_f64_bits(sd_exp_exact_hi(g_sd));
}
kernel void r2d_diag_sigmoid_exp(device const uint *raw_bits [[buffer(0)]],
                                 device uint *out_bits [[buffer(1)]],
                                 constant ExecElemParams &p [[buffer(2)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    Sd sx = sd_from_f32_bits(raw_bits[idx]);
    if (sx.cls == 3u) { out_bits[idx] = (raw_bits[idx] ^ 0x80000000u) | 0x00400000u; return; }
    Sd e = sd_exp_exact_hi(sd_neg(sx));
    out_bits[idx] = sd_to_f32_bits_signed(e);
}
'''


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def realistic(n: int, seed: int, scale: float = 1.0) -> bytes:
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        v = rng.gauss(0.0, 1.0) * scale
        if rng.random() < 1.0 / 128.0:
            v *= 3.5
        vals.append(v)
    return array.array("f", vals).tobytes()


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True); EV.mkdir(parents=True, exist_ok=True)
    diag_path = TMP / "baseline-diag-shader.metal"
    diag_path.write_text(BASE_SHADER.read_text() + "\n" + DIAG)
    ctx = MetalContext()
    lib = ctx.library_from_file(BASE_SHADER)
    dlib = ctx.library_from_file(diag_path)
    names = ["ssm_gate_decay_f32_exact", "ssm_sigmoid_f32_exact", "ssm_decay_from_g_exact"]
    pipes = {n: ctx.pipeline(lib, n) for n in names}
    dnames = ["r2d_diag_softplus", "r2d_diag_exp_only", "r2d_diag_gate_g",
              "r2d_diag_decay_exp", "r2d_diag_sigmoid_exp"]
    dpipes = {n: ctx.pipeline(dlib, n) for n in dnames}
    rows = []

    def bench(key, kernel, shape, grid, threads, params, bufs, reps=9):
        r = ctx.bench(dpipes.get(kernel) or pipes[kernel], bufs, params, grid, threads,
                      warmup=2, reps=reps)
        row = {"key": key, "kernel": kernel, "shape": shape, "grid": list(grid),
               "threads": list(threads), "gpu_us_median": r["gpu_ms_median"] * 1000,
               "gpu_us_min": r["gpu_ms_min"] * 1000, "gpu_us_max": r["gpu_ms_max"] * 1000,
               "samples_us": [x * 1000 for x in r["samples_gpu_ms"]]}
        rows.append(row)
        print(f"{key:32s} {kernel:34s} {row['gpu_us_median']:9.1f} us", flush=True)

    for model, nv in (("27b", 48), ("08b", 16)):
        for B in (1, 32):
            n = B * nv
            al = ctx.buffer(max(64, n * 4), realistic(n, 51))
            dt = ctx.buffer(max(64, nv * 4), realistic(nv, 52))
            aa = ctx.buffer(max(64, nv * 4), realistic(nv, 53))
            g = ctx.buffer(max(64, n * 4))
            dec = ctx.buffer(max(64, n * 8))
            sig = ctx.buffer(max(64, n * 4))
            grid = ((n + 127) // 128 * 128, 1, 1)
            th = (128, 1, 1)
            shape = {"model": model, "B": B, "n_v": nv, "elements": n}
            bench(f"{model}_gate_decay_B{B}", "ssm_gate_decay_f32_exact", shape, grid, th,
                  pack_u32s(B, nv, 0, 0),
                  [(al.handle, 0), (dt.handle, 0), (aa.handle, 0), (g.handle, 0), (dec.handle, 0)])
            bench(f"{model}_sigmoid_B{B}", "ssm_sigmoid_f32_exact", shape, grid, th,
                  pack_u32s(n, 0, 0, 0), [(al.handle, 0), (sig.handle, 0)])
            bench(f"{model}_decay_from_g_B{B}", "ssm_decay_from_g_exact", shape, grid, th,
                  pack_u32s(n, 0, 0, 0), [(g.handle, 0), (dec.handle, 0)])
            bench(f"{model}_diag_softplus_B{B}", "r2d_diag_softplus", shape, grid, th,
                  pack_u32s(B, nv, 0, 0),
                  [(al.handle, 0), (dt.handle, 0), (sig.handle, 0)])
            bench(f"{model}_diag_exp_only_B{B}", "r2d_diag_exp_only", shape, grid, th,
                  pack_u32s(B, nv, 0, 0),
                  [(al.handle, 0), (dt.handle, 0), (sig.handle, 0)])
            bench(f"{model}_diag_gate_g_B{B}", "r2d_diag_gate_g", shape, grid, th,
                  pack_u32s(B, nv, 0, 0),
                  [(al.handle, 0), (dt.handle, 0), (aa.handle, 0), (g.handle, 0)])
            bench(f"{model}_diag_decay_exp_B{B}", "r2d_diag_decay_exp", shape, grid, th,
                  pack_u32s(n, 0, 0, 0), [(g.handle, 0), (dec.handle, 0)])
            bench(f"{model}_diag_sigmoid_exp_B{B}", "r2d_diag_sigmoid_exp", shape, grid, th,
                  pack_u32s(n, 0, 0, 0), [(sig.handle, 0), (g.handle, 0)])

    base = {r["key"]: r for r in rows}
    # derive component attribution for 27B B=1/B=32 from measured probes
    breakdown = {}
    for B in (1, 32):
        total = base[f"27b_gate_decay_B{B}"]["gpu_us_median"]
        exp_only = base[f"27b_diag_exp_only_B{B}"]["gpu_us_median"]
        sp_only = base[f"27b_diag_softplus_B{B}"]["gpu_us_median"]
        gate_g = base[f"27b_diag_gate_g_B{B}"]["gpu_us_median"]
        dec_exp = base[f"27b_diag_decay_exp_B{B}"]["gpu_us_median"]
        breakdown[f"B{B}"] = {
            "total_gate_decay_us": total,
            "component_kernel_times_us": {
                "softplus_softplus_x_exp_plus_log": sp_only,
                "exp_x_alone": exp_only,
                "log_plus_add_increment": max(0.0, sp_only - exp_only),
                "softplus_plus_multiply_g": gate_g,
                "decay_exp_g_alone": dec_exp,
                "full_kernel": total,
            },
            "approx_components_us": {
                "softplus_plus_multiply": gate_g,
                "decay_exp": max(0.0, total - gate_g),
            },
            "approx_share_pct": {
                "softplus_plus_multiply": 100.0 * gate_g / total if total else None,
                "decay_exp": 100.0 * max(0.0, total - gate_g) / total if total else None,
            },
        }
    doc = {"description": "R003.G.2D isolated baseline profile (archived R003.G.2C production shader)",
           "host": {"chip": "Apple M3 Max", "model": "Qwen3.8-27B / Qwen3.5-0.8B shapes",
                    "note": "shared host with owner llama-server; median of 9 synchronous GPU timings"},
           "rows": rows, "gate_decay_breakdown_27b": breakdown}
    (EV / "baseline-isolated.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", EV / "baseline-isolated.json")
    ctx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
