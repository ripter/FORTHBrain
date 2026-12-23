#!/usr/bin/env python3
"""R003.G.1 — Small sustained Metal workload timing-variation probe.

Runs a deterministic, model-independent streaming compute kernel through the
production Metal bridge (synchronous fbm_dispatch path) and records per-call
GPU execution time, host wait/encode/commit time, wall time, plus periodic
host-condition snapshots. Used only to characterize measurement variation
(cold/warm, continuous vs pause, host contention). It is not a model
benchmark or a public capability claim.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
TMP = ROOT / "build/tmp/r003g1"
PID_DIR = TMP / "pids"

spec = importlib.util.spec_from_file_location("host_conditions", EXP / "tools/host_conditions.py")
host_conditions = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(host_conditions)
spec2 = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec2)
assert spec2.loader
spec2.loader.exec_module(bench_pids)

SHADER = r"""
#include <metal_stdlib>
using namespace metal;

kernel void sustain_stream(device const float4 *buf [[buffer(0)]],
                           device float *out [[buffer(1)]],
                           constant uint &iters [[buffer(2)]],
                           uint gid [[thread_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tg [[threadgroup_position_in_grid]]) {
    // Deterministic streaming read of the whole buffer, grid-stride, repeated.
    uint n4 = 0;
    // caller passes total float4 elements in iters high bits? keep simple:
    // n4 is supplied via out[1] as uint bits (written by host before launch).
    device uint *meta = (device uint *)out;
    n4 = meta[1];
    float acc = 0.0f;
    uint stride = 8192u * 256u;
    uint idx = gid;
    for (uint r = 0; r < iters; r++) {
        for (uint k = 0; k < 32u; k++) {
            if (idx < n4) {
                float4 v = buf[idx];
                acc += v.x + v.y + v.z + v.w;
            }
            idx += stride;
        }
    }
    if (tid == 0 && tg == 0) out[0] = acc;
    else if (acc == 1234567.0f) out[0] = acc;
}
"""

KERNEL_ENTRY = "sustain_stream"
GRID_X = 8192 * 256  # 2,097,152 threads; each loads up to 32 float4 = 512 B -> 1 GiB/iter
THREADS = 256


def load_bridge(libdir: Path):
    lib = ctypes.CDLL(str(libdir / "libforthbrain_metal.dylib"))
    lib.fbm_device_create.restype = ctypes.c_void_p
    lib.fbm_device_create.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.fbm_queue_create.restype = ctypes.c_void_p
    lib.fbm_queue_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
    lib.fbm_release.argtypes = [ctypes.c_void_p]
    lib.fbm_buffer_create.restype = ctypes.c_void_p
    lib.fbm_buffer_create.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
    lib.fbm_buffer_contents.restype = ctypes.c_void_p
    lib.fbm_buffer_contents.argtypes = [ctypes.c_void_p]
    lib.fbm_buffer_length.restype = ctypes.c_uint64
    lib.fbm_buffer_length.argtypes = [ctypes.c_void_p]
    lib.fbm_buffer_release.argtypes = [ctypes.c_void_p]
    lib.fbm_library_create.restype = ctypes.c_void_p
    lib.fbm_library_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
    lib.fbm_pipeline_create.restype = ctypes.c_void_p
    lib.fbm_pipeline_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
    lib.fbm_dispatch.restype = ctypes.c_int
    lib.fbm_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                 ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
                                 ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                 ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                 ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_uint64]
    return lib


def mod_titles() -> str:
    return SHADER


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=float, default=45.0)
    ap.add_argument("--buffer-mib", type=int, default=512)
    ap.add_argument("--pause-s", type=float, default=20.0)
    ap.add_argument("--post-pause-calls", type=int, default=120)
    ap.add_argument("--out-prefix", default="sustained-probe")
    ap.add_argument("--libdir", default=str(ROOT / "build"))
    args = ap.parse_args()

    EV.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    tracker = bench_pids.OwnedProcessTracker(PID_DIR, task="r003g1-sustained-probe")
    tracker.record_own()
    try:
        lib = load_bridge(Path(args.libdir))
        err = ctypes.create_string_buffer(4096)
        dev = lib.fbm_device_create(err, 4096)
        if not dev:
            raise RuntimeError(f"device create failed: {err.value}")
        q = lib.fbm_queue_create(dev, err, 4096)
        if not q:
            raise RuntimeError(f"queue create failed: {err.value}")
        nbytes = args.buffer_mib * 1024 * 1024
        buf = lib.fbm_buffer_create(dev, nbytes, err, 4096)
        if not buf:
            raise RuntimeError(f"buffer create failed: {err.value}")
        # zero buffer + metadata output[1] = n4
        ctypes.memset(lib.fbm_buffer_contents(buf), 0, nbytes)
        outbuf = lib.fbm_buffer_create(dev, 4096, err, 4096)
        outptr = lib.fbm_buffer_contents(outbuf)
        n4 = nbytes // 16
        ctypes.c_uint32.from_address(outptr + 4).value = n4
        src = SHADER.encode()
        library = lib.fbm_library_create(dev, src, len(src), err, 4096)
        if not library:
            raise RuntimeError(f"library compile failed: {err.value}")
        pipe = lib.fbm_pipeline_create(dev, library, KERNEL_ENTRY.encode(), err, 4096)
        if not pipe:
            raise RuntimeError(f"pipeline create failed: {err.value}")
        buffers = (ctypes.c_void_p * 2)(buf, outbuf)
        iters = ctypes.c_uint32(1)
        timings = (ctypes.c_double * 5)()
        host_before = host_conditions.snapshot()
        rows = []

        def call(tag: str) -> dict:
            t0 = time.perf_counter()
            rc = lib.fbm_dispatch(q, pipe, buffers, 2, ctypes.byref(iters), 4,
                                  GRID_X, 1, 1, THREADS, 1, 1,
                                  timings, err, 4096)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                raise RuntimeError(f"dispatch failed rc={rc}: {err.value}")
            return {
                "tag": tag,
                "wall_ms": wall_ms,
                "encode_ms": timings[0],
                "commit_ms": timings[1],
                "wait_ms": timings[2],
                "command_ms": timings[3],
                "gpu_ms": timings[4],
                "logical_gb": (args.buffer_mib * 1024 * 1024) / 1e9,
            }

        # Cold-ish first calls after process/model-free host state.
        cold = [call("cold") for _ in range(8)]
        warmup = [call("warmup") for _ in range(8)]
        rows.extend(cold + warmup)

        t_start = time.monotonic()
        snaps = [{"t_s": 0.0, "snapshot": host_before}]
        next_snap = 5.0
        idx = 0
        while time.monotonic() - t_start < args.duration_s:
            r = call("sustained")
            r["t_s"] = round(time.monotonic() - t_start, 3)
            rows.append(r)
            idx += 1
            elapsed = time.monotonic() - t_start
            if elapsed >= next_snap:
                snaps.append({"t_s": round(elapsed, 3),
                              "snapshot": host_conditions.snapshot()})
                next_snap += 5.0
        host_during = snaps[-1]["snapshot"]
        t_pause0 = time.monotonic()
        time.sleep(args.pause_s)
        pause_actual = time.monotonic() - t_pause0
        post = []
        for _ in range(args.post_pause_calls):
            r = call("post_pause")
            post.append(r)
            rows.append(r)
        host_after = host_conditions.snapshot()

        def stats(items: list[dict], key: str) -> dict:
            vals = sorted(x[key] for x in items)
            if not vals:
                return {}
            return {
                "n": len(vals),
                "min": vals[0],
                "p10": vals[max(0, int(0.10 * (len(vals) - 1)))],
                "median": statistics.median(vals),
                "p90": vals[int(0.90 * (len(vals) - 1))],
                "max": vals[-1],
                "mean": statistics.fmean(vals),
            }

        def bw(items: list[dict]) -> dict:
            if not items:
                return {}
            med = statistics.median(x["gpu_ms"] for x in items)
            return {"gpu_ms_median": med,
                    "logical_gb_per_s_median": (items[0]["logical_gb"] / (med / 1000.0)) if med > 0 else 0.0}

        sustained = [x for x in rows if x["tag"] == "sustained"]
        summary = {
            "method": "synchronous fbm_dispatch of a deterministic 512MiB grid-stride streaming-read kernel; timings from MTLCommandBuffer GPUStart/End and host clocks",
            "note": "Model-independent host/GPU timing variability probe; not a model throughput claim.",
            "params": vars(args),
            "hardware": host_conditions.hardware_info(),
            "host_before": host_before,
            "host_during_last_snapshot": host_during,
            "host_after": host_after,
            "snapshots": snaps,
            "pause_actual_s": pause_actual,
            "groups": {
                "cold": {"stats": {k: stats(cold, k) for k in ("gpu_ms", "wall_ms", "wait_ms", "commit_ms")}, "bw": bw(cold)},
                "warmup": {"stats": {k: stats(warmup, k) for k in ("gpu_ms", "wall_ms", "wait_ms", "commit_ms")}, "bw": bw(warmup)},
                "sustained": {"stats": {k: stats(sustained, k) for k in ("gpu_ms", "wall_ms", "wait_ms", "commit_ms")}, "bw": bw(sustained)},
                "post_pause": {"stats": {k: stats(post, k) for k in ("gpu_ms", "wall_ms", "wait_ms", "commit_ms")}, "bw": bw(post)},
            },
            "rows": rows,
        }
        # Detect possible bimodality in sustained gpu time: compare p10/p50/p90.
        sg = sorted(x["gpu_ms"] for x in sustained)
        summary["bimodality_probe"] = {
            "slow_threshold_ms": (sg[0] + sg[-1]) / 2.0 if sg else 0.0,
            "sustained_gpu_min_ms": sg[0] if sg else 0.0,
            "sustained_gpu_max_ms": sg[-1] if sg else 0.0,
            "max_over_min": (sg[-1] / sg[0]) if sg and sg[0] > 0 else None,
            "gpu_series_first_quartile_median": statistics.median(sg[:max(1, len(sg) // 4)]) if sg else 0.0,
            "gpu_series_last_quartile_median": statistics.median(sg[-max(1, len(sg) // 4):]) if sg else 0.0,
        }
        out_json = EV / f"{args.out_prefix}.json"
        out_log = EV / f"{args.out_prefix}.log"
        summary["raw_rows_csv"] = out_log.name
        summary.pop("rows", None)
        out_json.write_text(json.dumps(summary, indent=2) + "\n")
        lines = ["tag,t_s,gpu_ms,wall_ms,encode_ms,commit_ms,wait_ms,command_ms,logical_gb"]
        for r in rows:
            lines.append(",".join(str(r.get(k, "")) for k in
                                  ("tag", "t_s", "gpu_ms", "wall_ms", "encode_ms", "commit_ms",
                                   "wait_ms", "command_ms", "logical_gb")))
        out_log.write_text("\n".join(lines) + "\n")
        g = summary["groups"]
        print(f"SUSTAINED_PROBE cold_gpu_med={g['cold']['stats']['gpu_ms']['median']:.3f}ms "
              f"cold_bw={g['cold']['bw'].get('logical_gb_per_s_median',0):.1f}GB/s "
              f"sustained_gpu_med={g['sustained']['stats']['gpu_ms']['median']:.3f}ms "
              f"sustained_bw={g['sustained']['bw'].get('logical_gb_per_s_median',0):.1f}GB/s "
              f"sustained_wall_med={g['sustained']['stats']['wall_ms']['median']:.3f}ms "
              f"post_pause_gpu_med={g['post_pause']['stats']['gpu_ms']['median']:.3f}ms "
              f"post_pause_wall_med={g['post_pause']['stats']['wall_ms']['median']:.3f}ms")
        lib.fbm_buffer_release(outbuf)
        lib.fbm_buffer_release(buf)
        lib.fbm_release(pipe)
        lib.fbm_release(library)
        lib.fbm_release(q)
        lib.fbm_release(dev)
        return 0
    finally:
        tracker.cleanup_owned(kill=False)


if __name__ == "__main__":
    raise SystemExit(main())
