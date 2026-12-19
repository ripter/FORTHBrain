#!/usr/bin/env python3
"""Independent complete-logit comparison for R003.B/C (Python stdlib only)."""
from __future__ import annotations
import argparse
import array
import hashlib
import json
import math
import re
import sys
from pathlib import Path

MAX_ABS_GATE = 0.25
MAX_SCALED_REL_GATE = 0.05


def floats(path: Path) -> tuple[array.array, str]:
    raw = path.read_bytes()
    if len(raw) % 4:
        raise ValueError(f"{path}: byte count is not divisible by four")
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return values, hashlib.sha256(raw).hexdigest()


def token_streams(path: str | None) -> list[list[int]]:
    if not path:
        return []
    text = Path(path).read_text(errors="replace")
    return [[int(v) for v in match.group(1).split(",") if v]
            for match in re.finditer(r"^ids=([0-9,]*)$", text, re.MULTILINE)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("native", type=Path)
    parser.add_argument("metal", type=Path)
    parser.add_argument("--native-log")
    parser.add_argument("--metal-log")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ref, ref_hash = floats(args.native)
    got, got_hash = floats(args.metal)
    if len(ref) != len(got) or not ref:
        raise ValueError("logit vectors must have the same nonzero length")

    nonfinite_ref = sum(not math.isfinite(v) for v in ref)
    nonfinite_got = sum(not math.isfinite(v) for v in got)
    exact = 0
    max_abs = -1.0
    max_abs_index = -1
    max_scaled = -1.0
    max_scaled_index = -1
    max_relative = 0.0
    for index, (expected, actual) in enumerate(zip(ref, got)):
        if expected == actual:
            exact += 1
        if not math.isfinite(expected) or not math.isfinite(actual):
            continue
        difference = abs(expected - actual)
        scaled = difference / max(1.0, abs(expected))
        if difference > max_abs:
            max_abs, max_abs_index = difference, index
        if scaled > max_scaled:
            max_scaled, max_scaled_index = scaled, index
        if expected != 0.0:
            max_relative = max(max_relative, difference / abs(expected))
    ref_argmax = max(range(len(ref)), key=ref.__getitem__)
    got_argmax = max(range(len(got)), key=got.__getitem__)
    ref_tokens = token_streams(args.native_log)
    got_tokens = token_streams(args.metal_log)
    token_pairs = [{"native": a, "metal": b, "agree": a == b}
                   for a, b in zip(ref_tokens, got_tokens)]
    gates = {
        "same_length": True,
        "native_nonfinite_zero": nonfinite_ref == 0,
        "metal_nonfinite_zero": nonfinite_got == 0,
        "max_abs_le_0_25": max_abs <= MAX_ABS_GATE,
        "max_scaled_relative_le_0_05": max_scaled <= MAX_SCALED_REL_GATE,
    }
    result = {
        "experiment": "R003.B/C",
        "comparison": "fresh single-worker native ARM64 CPU versus experimental Metal hybrid",
        "logit_count": len(ref),
        "native_sha256": ref_hash,
        "metal_sha256": got_hash,
        "native_nonfinite": nonfinite_ref,
        "metal_nonfinite": nonfinite_got,
        "exact_float_values": exact,
        "exact_float_fraction": exact / len(ref),
        "max_abs": max_abs,
        "max_abs_index": max_abs_index,
        "max_abs_native": ref[max_abs_index],
        "max_abs_metal": got[max_abs_index],
        "max_scaled_relative": max_scaled,
        "max_scaled_relative_index": max_scaled_index,
        "max_relative_nonzero": max_relative,
        "native_argmax": ref_argmax,
        "metal_argmax": got_argmax,
        "argmax_agree": ref_argmax == got_argmax,
        "token_pairs": token_pairs,
        "gates": gates,
        "ok": all(gates.values()),
        "note": "Greedy agreement is supplementary, not a numerical correctness gate.",
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
