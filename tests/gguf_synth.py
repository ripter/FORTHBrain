"""010A — minimal GGUF v3 writer for model-loading diagnostics tests.

Builds small, structurally valid GGUF files with a selected metadata surface
and zero tensors. These are NOT models: they exist so the loader's inspection
and classification paths can be exercised deterministically (unsupported
architecture, unsupported configuration, tokenizer mismatch, missing
metadata) on files with a well-formed GGUF skeleton.

Format written (GGUF v3, little-endian, per the engine's src/gguf.fs):
  magic "GGUF", version u32, n_tensors i64, n_kv i64,
  per key:   u64 len + bytes, value-type u32, value bytes,
  then the tensor directory (none) and the aligned data offset.
"""
from __future__ import annotations

import struct
from pathlib import Path

GGUF_T_STRING = 8
GGUF_T_UINT32 = 4


def kv_string(key: str, value: str) -> bytes:
    kb = key.encode()
    vb = value.encode()
    return (
        struct.pack("<Q", len(kb)) + kb
        + struct.pack("<I", GGUF_T_STRING)
        + struct.pack("<Q", len(vb)) + vb
    )


def kv_u32(key: str, value: int) -> bytes:
    kb = key.encode()
    return (
        struct.pack("<Q", len(kb)) + kb
        + struct.pack("<I", GGUF_T_UINT32)
        + struct.pack("<I", value)
    )


def synth_gguf(path: Path, kvs: list[tuple[str, int, bytes]]) -> None:
    body = b"".join(payload for _, _, payload in kvs)
    header = (
        b"GGUF"
        + struct.pack("<I", 3)              # version
        + struct.pack("<q", 0)              # n_tensors
        + struct.pack("<q", len(kvs))       # n_kv
    )
    path.write_bytes(header + body)


# --- 010A.1: tensor-capable GGUF v3 writer ---------------------------------
# Encodes the format the engine parser expects (src/gguf.fs): a tensor
# directory where every entry is (name, n_dims u32, dims u64[], type i32,
# relative offset u64), followed by payloads at g-align-multiple relative
# offsets. nbytes is derived by the parser from dims + type; the payload
# bytes the writer emits must therefore match the derived extent so the file
# is structurally consistent.

GGML_TYPE_BLOCK = {0: 1, 1: 1, 2: 32, 3: 32, 8: 32, 30: 1}   # F32 F16 Q4_0 Q4_1 Q8_0 BF16
GGML_TYPE_SIZE = {0: 4, 1: 2, 2: 34, 3: 36, 8: 34, 30: 2}


def tensor_nbytes(ggml_type: int, dims: tuple[int, ...]) -> int:
    """Derived byte extent, mirroring the parser's nelems/blk*size rule."""
    nelems = 1
    for d in dims:
        nelems *= d
    return (nelems // GGML_TYPE_BLOCK[ggml_type]) * GGML_TYPE_SIZE[ggml_type]


def kv_i32_array(key: str, values: list[int]) -> bytes:
    kb = key.encode()
    return (
        struct.pack("<Q", len(kb)) + kb
        + struct.pack("<I", 9)                # GGUF_T_ARRAY (engine gguf.fs)
        + struct.pack("<I", 5)                # elem type INT32
        + struct.pack("<Q", len(values))
        + b"".join(struct.pack("<i", v) for v in values))


def kv_str_array(key: str, values: list[str]) -> bytes:
    kb = key.encode()
    elems = b"".join(
        struct.pack("<Q", len(v.encode())) + v.encode() for v in values)
    return (
        struct.pack("<Q", len(kb)) + kb
        + struct.pack("<I", 9)                # GGUF_T_ARRAY (engine gguf.fs)
        + struct.pack("<I", 8)                # elem type STRING
        + struct.pack("<Q", len(values))
        + elems)


def kv_f32(key: str, value: float) -> bytes:
    kb = key.encode()
    return (
        struct.pack("<Q", len(kb)) + kb
        + struct.pack("<I", 6)                # GGUF_T_FLOAT32 (engine gguf.fs)
        + struct.pack("<f", value))


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def synth_gguf_tensors(path: Path, kvs: list[tuple[str, int, bytes]],
                       tensors: list[tuple[str, int, tuple[int, ...]]],
                       align: int = 32) -> None:
    """Write a GGUF v3 file with a tensor directory.

    tensors: (name, ggml_type, dims). Payload offsets are relative to the
    aligned data-section start (the parser's g-data-off), each placed at an
    align-multiple relative offset in directory order.
    """
    kv_body = b"".join(payload for _, _, payload in kvs)
    dir_pos = 24 + len(kv_body)
    # relative offsets, cumulative from the data-section start
    rel_offsets: list[int] = []
    cur = 0
    for _name, ty, dims in tensors:
        cur = align_up(cur, align)
        rel_offsets.append(cur)
        cur += tensor_nbytes(ty, dims)
    entries: list[bytes] = []
    for (name, ty, dims), roff in zip(tensors, rel_offsets):
        entries.append(
            struct.pack("<Q", len(name.encode())) + name.encode()
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<i", ty)
            + struct.pack("<Q", roff)
        )
    dir_body = b"".join(entries)
    data_base = align_up(dir_pos + len(dir_body), align)
    # payload region: inter-tensor alignment padding plus the derived extent
    raw = bytearray()
    for (name, ty, dims), roff in zip(tensors, rel_offsets):
        target = roff - len(raw)
        raw.extend(b"\x00" * target)
        raw.extend(b"\x00" * tensor_nbytes(ty, dims))
    assert len(raw) == cur
    pad = data_base - (dir_pos + len(dir_body))
    assert pad >= 0
    header = (
        b"GGUF"
        + struct.pack("<I", 3)
        + struct.pack("<q", len(tensors))
        + struct.pack("<q", len(kvs))
    )
    path.write_bytes(header + kv_body + dir_body + b"\x00" * pad + raw)


def arch_kv(arch: str, tokenizer_pre: str = "any",
            extra: dict[str, int] | None = None) -> list[tuple[str, int, bytes]]:
    """Metadata list for a minimal file of the given architecture."""
    rows = [
        ("general.architecture", 0, kv_string("general.architecture", arch)),
        ("tokenizer.ggml.pre", 0, kv_string("tokenizer.ggml.pre", tokenizer_pre)),
    ]
    for key, val in (extra or {}).items():
        rows.append((key, 0, kv_u32(key, val)))
    return rows
