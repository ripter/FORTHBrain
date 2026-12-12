#!/usr/bin/env python3
"""FORTHBrain 009I.5C.R — GGUF header-only tensor inventory.

Reads only the GGUF header (metadata + tensor descriptors). No tensor data is
read, so this is cheap and does not page in model weights.
Independent validation/orchestration helper (Python permitted for this role).
"""
from __future__ import annotations

import json
import struct
import sys
from collections import Counter, defaultdict

GGML_TYPES = {
    0: ("F32", 4), 1: ("F16", 2), 2: ("Q4_0", 18), 3: ("Q4_1", 20),
    6: ("Q5_0", 22), 7: ("Q5_1", 24), 8: ("Q8_0", 34), 9: ("Q8_1", 36),
    10: ("Q2_K", 84), 11: ("Q3_K", 110), 12: ("Q4_K", 144),
    13: ("Q5_K", 176), 14: ("Q6_K", 210), 15: ("Q8_K", 292),
    16: ("IQ2_XXS", 66), 17: ("IQ2_XS", 74), 18: ("IQ3_XXS", 98),
    19: ("IQ1_S", 50), 20: ("IQ4_NL", 18), 21: ("IQ3_S", 110),
    22: ("IQ2_S", 82), 23: ("IQ4_XS", 136), 24: ("I8", 1), 25: ("I16", 2),
    26: ("I32", 4), 27: ("I64", 8), 28: ("F64", 8), 29: ("IQ1_M", 56),
    30: ("BF16", 2),
}

VT = {
    0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32",
    6: "f32", 7: "bool", 8: "string", 9: "array", 10: "u64", 11: "i64",
    12: "f64",
}


class R:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def i64(self):
        return struct.unpack("<q", self.f.read(8))[0]

    def f32(self):
        return struct.unpack("<f", self.f.read(4))[0]

    def raw(self, n):
        return self.f.read(n)

    def string(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")


def read_value(r, vt):
    if vt == 0:
        return struct.unpack("<B", r.raw(1))[0]
    if vt == 1:
        return struct.unpack("<b", r.raw(1))[0]
    if vt == 2:
        return struct.unpack("<H", r.raw(2))[0]
    if vt == 3:
        return struct.unpack("<h", r.raw(2))[0]
    if vt == 4:
        return r.u32()
    if vt == 5:
        return struct.unpack("<i", r.raw(4))[0]
    if vt == 6:
        return r.f32()
    if vt == 7:
        return struct.unpack("<B", r.raw(1))[0] != 0
    if vt == 8:
        return r.string()
    if vt == 9:
        et = r.u32()
        n = r.u64()
        if et == 8:
            return [r.string() for _ in range(n)]
        return [read_value(r, et) for _ in range(n)]
    if vt == 10:
        return r.u64()
    if vt == 11:
        return r.i64()
    if vt == 12:
        return struct.unpack("<d", r.raw(8))[0]
    raise ValueError(f"unknown vt {vt}")


def main(path):
    out = {"path": path, "meta": {}, "tensors": []}
    with open(path, "rb") as f:
        r = R(f)
        magic = r.raw(4)
        if magic != b"GGUF":
            raise SystemExit(f"not GGUF: {magic!r}")
        out["version"] = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        for _ in range(n_kv):
            k = r.string()
            vt = r.u32()
            out["meta"][k] = read_value(r, vt)
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            typ = r.u32()
            off = r.u64()
            tname, bpe = GGML_TYPES.get(typ, (f"T{typ}", 0))
            n_el = 1
            for d in dims:
                n_el *= d
            # block-quantized types store blocks of 32 elements
            if tname.startswith("Q") or tname.startswith("IQ"):
                blocks = (n_el + 31) // 32
                nbytes = blocks * bpe
            else:
                nbytes = n_el * bpe
            out["tensors"].append({
                "name": name, "dims": dims, "type": tname,
                "offset": off, "elements": n_el, "bytes": nbytes,
            })
    return out


if __name__ == "__main__":
    path = sys.argv[1]
    d = main(path)
    m = d["meta"]
    keep = {k: v for k, v in m.items() if not isinstance(v, list) or len(v) < 20}
    print(json.dumps({
        "path": path,
        "version": d["version"],
        "n_tensors": len(d["tensors"]),
        "meta": keep,
    }, indent=1))
    with open(sys.argv[2], "w") as f:
        json.dump(d, f, indent=1)
    print(f"\nwrote {sys.argv[2]}", file=sys.stderr)
