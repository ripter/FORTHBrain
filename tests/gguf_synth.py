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
