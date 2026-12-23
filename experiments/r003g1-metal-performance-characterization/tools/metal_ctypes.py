#!/usr/bin/env python3
"""R003.G.1 — Small ctypes harness for isolated Metal kernel timing/numerics.

Uses the production thin Metal bridge (build/libforthbrain_metal.dylib) only
for device/buffer/pipeline/dispatch interop. Shader sources and dispatch
geometries are chosen explicitly by callers; nothing here changes production
inference.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import statistics
import struct
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIBDIR = ROOT / "build"


class MetalError(RuntimeError):
    pass


class MetalBuffer:
    def __init__(self, ctx: "MetalContext", handle: int, length: int, kind: str,
                 mmap_handle: int | None = None, fd: int | None = None, file_size: int = 0):
        self.ctx = ctx
        self.handle = handle
        self.length = length
        self.kind = kind
        self.mmap_handle = mmap_handle
        self.fd = fd
        self.file_size = file_size
        self.ptr = None
        if kind == "owned":
            self.ptr = ctx.lib.fbm_buffer_contents(ctypes.c_void_p(handle))

    def write(self, data: bytes, offset: int = 0) -> None:
        if self.kind == "owned":
            if offset + len(data) > self.length:
                raise ValueError("write beyond buffer")
            ctypes.memmove(self.ptr + offset, data, len(data))
        else:
            raise TypeError("mmap buffers are read-only")

    def read(self, nbytes: int, offset: int = 0) -> bytes:
        if self.kind != "owned":
            raise TypeError("read only supported for owned shared buffers")
        if offset + nbytes > self.length:
            raise ValueError("read beyond buffer")
        return ctypes.string_at(self.ptr + offset, nbytes)

    def fill(self, byte: int, offset: int = 0, nbytes: int | None = None) -> None:
        if self.kind != "owned":
            raise TypeError("fill only for owned buffers")
        if nbytes is None:
            nbytes = self.length - offset
        ctypes.memset(self.ptr + offset, byte, nbytes)


class MetalContext:
    def __init__(self, libdir: Path | str = DEFAULT_LIBDIR):
        self.libdir = Path(libdir)
        libpath = self.libdir / "libforthbrain_metal.dylib"
        self.lib = ctypes.CDLL(str(libpath))
        L = self.lib
        L.fbm_device_create.restype = ctypes.c_void_p
        L.fbm_device_create.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_queue_create.restype = ctypes.c_void_p
        L.fbm_queue_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_release.argtypes = [ctypes.c_void_p]
        L.fbm_buffer_create.restype = ctypes.c_void_p
        L.fbm_buffer_create.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_buffer_wrap_nocopy.restype = ctypes.c_void_p
        L.fbm_buffer_wrap_nocopy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                                             ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_buffer_release.argtypes = [ctypes.c_void_p]
        L.fbm_buffer_contents.restype = ctypes.c_void_p
        L.fbm_buffer_contents.argtypes = [ctypes.c_void_p]
        L.fbm_buffer_length.restype = ctypes.c_uint64
        L.fbm_buffer_length.argtypes = [ctypes.c_void_p]
        L.fbm_library_create.restype = ctypes.c_void_p
        L.fbm_library_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64,
                                         ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_pipeline_create.restype = ctypes.c_void_p
        L.fbm_pipeline_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p,
                                          ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_pipeline_max_threads.restype = ctypes.c_uint64
        L.fbm_pipeline_max_threads.argtypes = [ctypes.c_void_p]
        L.fbm_dispatch.restype = ctypes.c_int
        L.fbm_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint64,
                                   ctypes.c_void_p, ctypes.c_uint64,
                                   ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                   ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                   ctypes.POINTER(ctypes.c_double), ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_dispatch_offsets.restype = ctypes.c_int
        L.fbm_dispatch_offsets.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.POINTER(ctypes.c_void_p),
                                           ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                                           ctypes.c_void_p, ctypes.c_uint64,
                                           ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                           ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                           ctypes.POINTER(ctypes.c_double), ctypes.c_char_p,
                                           ctypes.c_uint64]
        L.fbm_group_begin.restype = ctypes.c_void_p
        L.fbm_group_begin.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_group_memory_barrier.restype = ctypes.c_int
        L.fbm_group_memory_barrier.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_group_encode.restype = ctypes.c_int
        L.fbm_group_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.POINTER(ctypes.c_void_p),
                                       ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
                                       ctypes.c_void_p, ctypes.c_uint64,
                                       ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                       ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                                       ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_group_commit.restype = ctypes.c_int
        L.fbm_group_commit.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_group_wait.restype = ctypes.c_int
        L.fbm_group_wait.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
                                     ctypes.c_char_p, ctypes.c_uint64]
        L.fbm_group_release.argtypes = [ctypes.c_void_p]
        self.err = ctypes.create_string_buffer(4096)
        self.dev = L.fbm_device_create(self.err, 4096)
        if not self.dev:
            raise MetalError(f"device create: {self.err.value.decode(errors='replace')}")
        self.queue = L.fbm_queue_create(ctypes.c_void_p(self.dev), self.err, 4096)
        if not self.queue:
            raise MetalError(f"queue create: {self.err.value.decode(errors='replace')}")
        self._libc = ctypes.CDLL(None)
        self._libc.mmap.restype = ctypes.c_void_p
        self._libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self._libc.munmap.restype = ctypes.c_int
        self._libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self._buffers: list[MetalBuffer] = []
        self._libs: list[int] = []
        self._pipes: dict[tuple[int, str], int] = {}
        self._pipeline_handles: list[int] = []
        self._closed = False

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise MetalError(f"{what}: rc={rc} {self.err.value.decode(errors='replace')}")

    def buffer(self, nbytes: int, data: bytes | None = None) -> MetalBuffer:
        if nbytes <= 0:
            nbytes = 1
        h = self.lib.fbm_buffer_create(ctypes.c_void_p(self.dev), nbytes, self.err, 4096)
        if not h:
            raise MetalError(f"buffer create: {self.err.value.decode(errors='replace')}")
        b = MetalBuffer(self, h, nbytes, "owned")
        self._buffers.append(b)
        if data is not None:
            b.write(data[:nbytes])
        return b

    def wrap_file(self, path: Path | str) -> MetalBuffer:
        path = Path(path)
        fd = os.open(path, os.O_RDONLY)
        size = path.stat().st_size
        addr = self._libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_PRIVATE, fd, 0)
        if addr in (None, ctypes.c_void_p(-1).value):
            os.close(fd)
            raise MetalError(f"mmap failed for {path}")
        h = self.lib.fbm_buffer_wrap_nocopy(ctypes.c_void_p(self.dev),
                                            ctypes.c_void_p(addr), size, self.err, 4096)
        if not h:
            self._libc.munmap(ctypes.c_void_p(addr), size)
            os.close(fd)
            raise MetalError(f"wrap nocopy: {self.err.value.decode(errors='replace')}")
        b = MetalBuffer(self, h, size, "mmap", mmap_handle=addr, fd=fd, file_size=size)
        self._buffers.append(b)
        return b

    def library(self, source: str) -> int:
        sb = source.encode()
        h = self.lib.fbm_library_create(ctypes.c_void_p(self.dev), sb, 0, self.err, 4096)
        if not h:
            raise MetalError(f"library compile: {self.err.value.decode(errors='replace')}")
        self._libs.append(h)
        return h

    def library_from_file(self, path: Path | str) -> int:
        return self.library(Path(path).read_text())

    def pipeline(self, lib: int, entry: str) -> int:
        key = (lib, entry)
        if key in self._pipes:
            return self._pipes[key]
        h = self.lib.fbm_pipeline_create(ctypes.c_void_p(self.dev), ctypes.c_void_p(lib),
                                          entry.encode(), self.err, 4096)
        if not h:
            raise MetalError(f"pipeline {entry}: {self.err.value.decode(errors='replace')}")
        self._pipes[key] = h
        self._pipeline_handles.append(h)
        return h

    @staticmethod
    def _prep_buffers(bufs: Sequence[tuple[int, int]]):
        arr = (ctypes.c_void_p * max(1, len(bufs)))()
        off = (ctypes.c_uint64 * max(1, len(bufs)))()
        for i, (h, o) in enumerate(bufs):
            arr[i] = ctypes.c_void_p(h)
            off[i] = o
        return arr, off

    def dispatch(self, pipe: int, buffers: Sequence[tuple[int, int]], params: bytes,
                 grid: tuple[int, int, int], threads: tuple[int, int, int]) -> dict:
        arr, off = self._prep_buffers(buffers)
        pbuf = ctypes.create_string_buffer(params, len(params)) if params else None
        pptr = ctypes.cast(pbuf, ctypes.c_void_p) if pbuf is not None else None
        timings = (ctypes.c_double * 5)()
        rc = self.lib.fbm_dispatch_offsets(
            ctypes.c_void_p(self.queue), ctypes.c_void_p(pipe), arr, off, len(buffers),
            pptr, len(params), grid[0], grid[1], grid[2], threads[0], threads[1], threads[2],
            timings, self.err, 4096)
        self._check(rc, "dispatch")
        return {"encode_ms": timings[0], "commit_ms": timings[1], "wait_ms": timings[2],
                "command_ms": timings[3], "gpu_ms": timings[4]}

    def bench(self, pipe: int, buffers: Sequence[tuple[int, int]], params: bytes,
              grid: tuple[int, int, int], threads: tuple[int, int, int],
              warmup: int = 2, reps: int = 9) -> dict:
        for _ in range(warmup):
            self.dispatch(pipe, buffers, params, grid, threads)
        rows = [self.dispatch(pipe, buffers, params, grid, threads) for _ in range(reps)]
        g = sorted(r["gpu_ms"] for r in rows)
        w = sorted(r["wait_ms"] for r in rows)
        return {
            "reps": reps,
            "gpu_ms_median": statistics.median(g),
            "gpu_ms_min": g[0],
            "gpu_ms_max": g[-1],
            "gpu_ms_mean": statistics.fmean(g),
            "wait_ms_median": statistics.median(w),
            "samples_gpu_ms": g,
        }

    def group_bench(self, ops: Sequence[dict], repeats: int = 1, barrier_between: bool = True,
                    warmup: int = 1) -> dict:
        """Encode `ops` into one command buffer, optionally repeated N times.

        Each op dict: pipe, buffers [(handle,offset)], params bytes, grid, threads.
        Returns GPU execution time of the whole command buffer.
        """
        def once(first: bool) -> dict:
            grp = self.lib.fbm_group_begin(ctypes.c_void_p(self.queue), self.err, 4096)
            if not grp:
                raise MetalError(f"group begin: {self.err.value.decode(errors='replace')}")
            try:
                encoded = 0
                for rep in range(repeats):
                    for op in ops:
                        if encoded > 0 and barrier_between:
                            self._check(self.lib.fbm_group_memory_barrier(
                                ctypes.c_void_p(grp), self.err, 4096), "group barrier")
                        arr, off = self._prep_buffers(op["buffers"])
                        params = op.get("params", b"")
                        pbuf = ctypes.create_string_buffer(params, len(params)) if params else None
                        pptr = ctypes.cast(pbuf, ctypes.c_void_p) if pbuf is not None else None
                        g = op["grid"]
                        t = op["threads"]
                        self._check(self.lib.fbm_group_encode(
                            ctypes.c_void_p(grp), ctypes.c_void_p(op["pipe"]), arr, off,
                            len(op["buffers"]), pptr, len(params),
                            g[0], g[1], g[2], t[0], t[1], t[2], self.err, 4096), "group encode")
                        encoded += 1
                self._check(self.lib.fbm_group_commit(ctypes.c_void_p(grp), self.err, 4096),
                            "group commit")
                timings = (ctypes.c_double * 5)()
                self._check(self.lib.fbm_group_wait(ctypes.c_void_p(grp), timings,
                                                    self.err, 4096), "group wait")
                return {"encode_ms": timings[0], "commit_ms": timings[1], "wait_ms": timings[2],
                        "command_ms": timings[3], "gpu_ms": timings[4]}
            finally:
                self.lib.fbm_group_release(ctypes.c_void_p(grp))

        for _ in range(warmup):
            once(False)
        rows = [once(False) for _ in range(5)]
        g = sorted(r["gpu_ms"] for r in rows)
        return {"reps": 5, "repeats_per_cmd": repeats,
                "gpu_ms_median": statistics.median(g),
                "gpu_ms_per_repeat": statistics.median(g) / max(1, repeats),
                "gpu_ms_min": g[0], "gpu_ms_max": g[-1]}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for p in self._pipeline_handles:
            self.lib.fbm_release(ctypes.c_void_p(p))
        for l in self._libs:
            self.lib.fbm_release(ctypes.c_void_p(l))
        for b in self._buffers:
            if b.kind == "owned":
                self.lib.fbm_buffer_release(ctypes.c_void_p(b.handle))
            elif b.kind == "mmap":
                self.lib.fbm_buffer_release(ctypes.c_void_p(b.handle))
                if b.mmap_handle is not None:
                    self._libc.munmap(ctypes.c_void_p(b.mmap_handle), b.file_size)
                if b.fd is not None:
                    os.close(b.fd)
        self.lib.fbm_release(ctypes.c_void_p(self.queue))
        self.lib.fbm_release(ctypes.c_void_p(self.dev))
        self._buffers.clear()
        self._pipes.clear()
        self._pipeline_handles.clear()
        self._libs.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def u32(x: int) -> int:
    return x & 0xFFFFFFFF


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def pack_u32s(*vals: int) -> bytes:
    return struct.pack("<" + "I" * len(vals), *[u32(v) for v in vals])


def pack_u64s(*vals: int) -> bytes:
    return struct.pack("<" + "Q" * len(vals), *vals)
