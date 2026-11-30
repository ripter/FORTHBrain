"""Independent pure-Python GGUF v3 parser and synthetic fixture builder.

Implements the GGUF v3 binary specification independently of FORTHBrain's Forth
parser (used for independent verification and generating valid/malformed test files).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# enum gguf_type (gguf.h)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<b",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# enum ggml_type -> (name, blck_size, type_size) verified against pinned ggml.h / ggml.c
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 36),
    10: ("q2_K", 256, 84),
    11: ("q3_K", 256, 110),
    12: ("q4_K", 256, 144),
    13: ("q5_K", 256, 176),
    14: ("q6_K", 256, 210),
    15: ("q8_K", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
    34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66),
    39: ("mxfp4", 32, 17),
    40: ("nvfp4", 64, 36),
    41: ("q1_0", 128, 18),
    42: ("q2_0", 64, 18),
    43: ("f8_e4m3", 1, 1),
}


@dataclass
class GgufTensorInfo:
    name: str
    dims: List[int]
    ggml_type: int
    type_name: str
    rel_offset: int
    file_offset: int
    nelems: int
    nbytes: int


@dataclass
class GgufFileInfo:
    path: str
    file_size: int
    version: int
    alignment: int
    data_offset: int
    n_kv: int
    n_tensors: int
    kv: Dict[str, Tuple[int, Any]]
    kv_order: List[str]
    tensors: List[GgufTensorInfo]


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def parse_gguf_independent(path: Path) -> GgufFileInfo:
    """Pure-Python read-only GGUF v3 header/KV/tensor-directory parser (never loads weight blobs)."""
    fsize = path.stat().st_size
    with path.open("rb") as f:
        def read_exact(n: int) -> bytes:
            b = f.read(n)
            if len(b) != n:
                raise ValueError(f"Unexpected EOF reading {n} bytes")
            return b

        def read_str() -> str:
            (slen,) = struct.unpack("<Q", read_exact(8))
            return read_exact(slen).decode("utf-8", errors="replace")

        def read_val(vt: int) -> Any:
            if vt == GGUF_TYPE_STRING:
                return read_str()
            if vt == GGUF_TYPE_ARRAY:
                (at, alen) = struct.unpack("<IQ", read_exact(12))
                if at == GGUF_TYPE_STRING:
                    # Keep first 4 strings + length to avoid duplicating giant vocab arrays in RAM
                    sample = []
                    for i in range(alen):
                        (slen,) = struct.unpack("<Q", read_exact(8))
                        if i < 4:
                            sample.append(read_exact(slen).decode("utf-8", errors="replace"))
                        else:
                            f.seek(slen, 1)
                    return ("array", at, alen, sample)
                fmt = SCALAR_FMT[at]
                esz = struct.calcsize(fmt)
                if alen <= 16:
                    vals = [struct.unpack(fmt, read_exact(esz))[0] for _ in range(alen)]
                else:
                    vals = [struct.unpack(fmt, read_exact(esz))[0] for _ in range(4)]
                    f.seek((alen - 4) * esz, 1)
                return ("array", at, alen, vals)
            fmt = SCALAR_FMT[vt]
            val = struct.unpack(fmt, read_exact(struct.calcsize(fmt)))[0]
            return bool(val) if vt == GGUF_TYPE_BOOL else val

        magic = read_exact(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        (ver, n_tensors, n_kv) = struct.unpack("<Iqq", read_exact(20))
        if ver != GGUF_VERSION:
            raise ValueError(f"Unsupported version {ver}")

        kv: Dict[str, Tuple[int, Any]] = {}
        kv_order: List[str] = []
        for _ in range(n_kv):
            key = read_str()
            (vt,) = struct.unpack("<I", read_exact(4))
            val = read_val(vt)
            kv[key] = (vt, val)
            kv_order.append(key)

        alignment = GGUF_DEFAULT_ALIGNMENT
        if "general.alignment" in kv:
            alignment = int(kv["general.alignment"][1])

        raw_tensors = []
        for _ in range(n_tensors):
            name = read_str()
            (ndims,) = struct.unpack("<I", read_exact(4))
            dims = list(struct.unpack(f"<{ndims}q", read_exact(8 * ndims)))
            (ttype, roff) = struct.unpack("<iQ", read_exact(12))
            raw_tensors.append((name, dims, ttype, roff))

        pos = f.tell()
        data_offset = align_up(pos, alignment) if n_tensors > 0 else pos

        tensors: List[GgufTensorInfo] = []
        for name, dims, ttype, roff in raw_tensors:
            tname, bs, ts = GGML_TYPES[ttype]
            nelems = 1
            for d in dims:
                nelems *= d
            nbytes = (nelems // bs) * ts
            tensors.append(GgufTensorInfo(
                name=name, dims=dims, ggml_type=ttype, type_name=tname,
                rel_offset=roff, file_offset=data_offset + roff,
                nelems=nelems, nbytes=nbytes,
            ))

    return GgufFileInfo(
        path=str(path), file_size=fsize, version=ver, alignment=alignment,
        data_offset=data_offset, n_kv=n_kv, n_tensors=n_tensors,
        kv=kv, kv_order=kv_order, tensors=tensors,
    )


def tensor_bytes_sha256(path: Path, file_offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(file_offset)
        rem = nbytes
        while rem > 0:
            chunk = f.read(min(rem, 1 << 20))
            if not chunk:
                raise ValueError("Unexpected EOF reading tensor bytes")
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


# --- Independent GGUF v3 synthetic fixture writer ---

def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_scalar(key: str, vtype: int, val: Any) -> bytes:
    if vtype == GGUF_TYPE_STRING:
        return pack_str(key) + struct.pack("<I", vtype) + pack_str(val)
    if vtype == GGUF_TYPE_BOOL:
        return pack_str(key) + struct.pack("<Ib", vtype, 1 if val else 0)
    return pack_str(key) + struct.pack("<I", vtype) + struct.pack(SCALAR_FMT[vtype], val)


def pack_kv_array(key: str, elem_type: int, elems: Sequence[Any]) -> bytes:
    out = bytearray(pack_str(key) + struct.pack("<IIQ", GGUF_TYPE_ARRAY, elem_type, len(elems)))
    if elem_type == GGUF_TYPE_STRING:
        for s in elems:
            out += pack_str(s)
    elif elem_type == GGUF_TYPE_BOOL:
        for v in elems:
            out += struct.pack("<b", 1 if v else 0)
    else:
        fmt = SCALAR_FMT[elem_type]
        for v in elems:
            out += struct.pack(fmt, v)
    return bytes(out)


def build_synthetic_gguf(
    kvs: Sequence[bytes],
    tensors: Sequence[Tuple[str, Sequence[int], int, bytes]],
    alignment: int = 32,
    include_align_kv: bool = False,
) -> bytes:
    """Build a valid GGUF v3 byte stream independently."""
    kv_list = list(kvs)
    if include_align_kv:
        kv_list.append(pack_kv_scalar("general.alignment", GGUF_TYPE_UINT32, alignment))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<Iqq", GGUF_VERSION, len(tensors), len(kv_list))
    for k in kv_list:
        buf += k

    # Compute relative offsets within data section
    rel = 0
    tensor_blobs = bytearray()
    for name, dims, ttype, payload in tensors:
        buf += pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<q", d)
        buf += struct.pack("<iQ", ttype, rel)
        tensor_blobs += payload
        padded = align_up(len(payload), alignment)
        if padded > len(payload):
            tensor_blobs += b"\x00" * (padded - len(payload))
        rel += padded

    if len(tensors) > 0:
        data_off = align_up(len(buf), alignment)
        buf += b"\x00" * (data_off - len(buf))
        buf += tensor_blobs

    return bytes(buf)
