#!/usr/bin/env python3
"""Measure exact fallback row counts of bf16_a6_strict_dd_cert_s8 on real 27B weights."""
from __future__ import annotations
import ctypes
import json
import mmap
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
MODEL = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
DYLIB = ROOT / "build/tmp/r003f3b/lib/libforthbrain_metal_r003f3b.dylib"

sys.path.insert(0, str(ROOT / "tests"))
import gguf_ref  # type: ignore

def main() -> int:
    # Load gguf tensor offsets read-only
    gf = gguf_ref.parse_gguf_independent(MODEL)
    tensors = {}
    for t in gf.tensors:
        if t.name in ("blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_q.weight", "output.weight"):
            tensors[t.name] = (int(t.file_offset), int(t.dims[1]), int(t.dims[0]))

    # Patch a counting buffer into bf16-kernels.metal in memory only (no file mutation)
    src = (EXP / "metal/bf16-kernels.metal").read_text()
    marker = "kernel void bf16_a6_strict_dd_cert_s8("
    diag_kernel = """
kernel void bf16_a6_diag_count(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device atomic_uint *fb_count [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint flag = (K == 0u || K > 65536u) ? 1u : 0u;
    float sum_abs = 0.0f;
    DFloat acc = {0.0f, 0.0f};
    if (flag == 0u) {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            acc = df_fma_cert((uint)wrow[k], xrow[k], acc, sum_abs, flag);
        }
    }
    uint out_bits = 0u;
    uint need_fb = df_certify_and_finish_s8(acc, sum_abs, flag, wrow, xrow, K, single_row, lane8, simd_lane, out_bits);
    if (lane8 == 0u && need_fb != 0u) {
        atomic_fetch_add_explicit(fb_count, 1u, memory_order_relaxed);
    }
}
"""
    lib = ctypes.CDLL(str(DYLIB))
    lib.fbm_device_create.argtypes = [ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_device_create.restype = ctypes.c_void_p
    lib.fbm_queue_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_queue_create.restype = ctypes.c_void_p
    lib.fbm_buffer_create.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_buffer_create.restype = ctypes.c_void_p
    lib.fbm_buffer_wrap_nocopy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_buffer_wrap_nocopy.restype = ctypes.c_void_p
    lib.fbm_buffer_contents.argtypes = [ctypes.c_void_p]; lib.fbm_buffer_contents.restype = ctypes.c_void_p
    lib.fbm_buffer_release.argtypes = [ctypes.c_void_p]
    lib.fbm_library_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_library_create.restype = ctypes.c_void_p
    lib.fbm_pipeline_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]; lib.fbm_pipeline_create.restype = ctypes.c_void_p
    lib.fbm_release.argtypes = [ctypes.c_void_p]
    lib.fbm_dispatch_offsets.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_uint64,
    ]
    lib.fbm_dispatch_offsets.restype = ctypes.c_int

    err = ctypes.create_string_buffer(4096)
    dev = lib.fbm_device_create(err, 4096)
    q = lib.fbm_queue_create(dev, err, 4096)
    mlib = lib.fbm_library_create(dev, (src + diag_kernel).encode(), 0, err, 4096)
    assert mlib, err.value.decode()
    pipe = lib.fbm_pipeline_create(dev, mlib, b"bf16_a6_diag_count", err, 4096)
    assert pipe, err.value.decode()

    # Deterministic realistic activation matching bf16-research-bench.fs
    K_MAX = 5120
    s = 2463534242
    xs = []
    for _ in range(K_MAX):
        s = (s * 1103515245 + 12345) & 0xffffffff
        v = ((s >> 24) & 255) - 127.5
        v /= 64.0
        s = (s * 1103515245 + 12345) & 0xffffffff
        if (s & 127) == 0:
            v *= 3.5
        xs.append(v)

    xb = lib.fbm_buffer_create(dev, K_MAX * 4, err, 4096)
    cb = lib.fbm_buffer_create(dev, 4096, err, 4096)
    (ctypes.c_float * K_MAX).from_address(lib.fbm_buffer_contents(xb))[:] = xs

    results = {}
    class Py_buffer(ctypes.Structure):
        _fields_ = [
            ("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t),
            ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
            ("format", ctypes.c_char_p), ("shape", ctypes.c_void_p), ("strides", ctypes.c_void_p),
            ("suboffsets", ctypes.c_void_p), ("internal", ctypes.c_void_p),
        ]
    with open(MODEL, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        buf = Py_buffer()
        ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mm), ctypes.byref(buf), 0)
        try:
            wb = lib.fbm_buffer_wrap_nocopy(dev, ctypes.c_void_p(buf.buf), len(mm), err, 4096)
            assert wb, err.value.decode()
            try:
                for name in ("blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_q.weight", "output.weight"):
                    off, M, K = tensors[name]
                    (ctypes.c_uint32 * 1).from_address(lib.fbm_buffer_contents(cb))[0] = 0
                    par = (ctypes.c_uint32 * 4)(1, M, K, M)
                    bufs = (ctypes.c_void_p * 3)(wb, xb, cb)
                    offs = (ctypes.c_uint64 * 3)(off, 0, 0)
                    tm = (ctypes.c_double * 5)()
                    gx = ((M + 15) // 16) * 128
                    rc = lib.fbm_dispatch_offsets(q, pipe, bufs, offs, 3, par, 16, gx, 1, 1, 128, 1, 1, tm, err, 4096)
                    assert rc == 0, err.value.decode()
                    fb = int((ctypes.c_uint32 * 1).from_address(lib.fbm_buffer_contents(cb))[0])
                    results[name] = {
                        "M": M, "K": K, "fallback_rows": fb,
                        "fallback_pct": round(100.0 * fb / M, 4),
                        "diag_gpu_ms": round(tm[4], 3),
                    }
                    print(f"{name:22s} M={M:6d} fallback={fb:6d} ({100.0*fb/M:.4f}%)")
            finally:
                lib.fbm_buffer_release(wb)
        finally:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(buf))
            mm.close()

    lib.fbm_buffer_release(cb)
    lib.fbm_buffer_release(xb)
    lib.fbm_release(pipe)
    lib.fbm_release(mlib)
    lib.fbm_release(q)
    lib.fbm_release(dev)

    out_path = EVIDENCE / "a6-fallback-stats.json"
    out_path.write_text(json.dumps({
        "model": str(MODEL),
        "activation": "deterministic LCG RMSNorm-like F32 (outliers ~1/128 x3.5)",
        "tensors": results,
    }, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
