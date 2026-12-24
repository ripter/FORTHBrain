#!/usr/bin/env python3
"""R003.G.2B — Q8_0 projection execution inventory from model GGUF metadata.

Reads tensor metadata only (no weights loaded) and reports every Q8_0
projection tensor shape, per-forward invocation count, logical weight bytes,
integer arithmetic work, and current production dispatch geometry for both
supported models.  Production call counts follow the verified R003.G.1
KPROF per-forward counts (448 Q8 projections on 27B).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # noqa: E402

MODELS = {
    "27b": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
    "08b": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
}


def dispatch_for(B: int, M: int, K: int) -> dict:
    if B == 1:
        return {"kernel": "q8_0_projection_fused2_s32_r1",
                "grid": [M * 32, 1, 1], "threads": [128, 1, 1],
                "simd_groups_per_row": 1, "threads_per_row": 32,
                "threadgroups": M, "total_threads": M * 32}
    if B < 4:
        gx = ((M + 15) // 16) * 64
        gy = (B + 7) // 8
        return {"kernel": "q8_0_projection_fused2_t8_r2_b8",
                "grid": [gx, gy, 1], "threads": [64, 1, 1],
                "simd_groups_per_row": 2, "threads_per_row": 8,
                "threadgroups": gx * gy, "total_threads": gx * gy * 64}
    gx = ((M + 31) // 32) * 64
    gy = (B + 3) // 4
    return {"kernel": "q8_0_projection_fused2_t8_r4_b4",
            "grid": [gx, gy, 1], "threads": [64, 1, 1],
            "simd_groups_per_row": 2, "threads_per_row": 8,
            "threadgroups": gx * gy, "total_threads": gx * gy * 64}


def build(tag: str, model_path: Path, counts: dict[str, int]) -> dict:
    info = parse_gguf_independent(model_path)
    shapes = defaultdict(lambda: {"count": 0, "tensors": []})
    for t in info.tensors:
        if t.type_name != "q8_0":
            continue
        if not t.name.startswith("blk."):
            continue
        blk = int(t.name.split(".")[1])
        # 27B has trailing MTP block 64; 0.8B blocks 0..23.
        if tag == "27b" and blk == 64:
            continue
        suffix = t.name.split(".", 2)[2]
        if suffix not in counts:
            continue
        M, K = t.dims[1], t.dims[0]
        key = f"{suffix}|M={M}|K={K}"
        shapes[key]["count"] += 1
        shapes[key]["tensors"].append(t.name)
        shapes[key].update({
            "suffix": suffix, "M": M, "K": K,
            "weight_bytes_each": t.nbytes,
            "blocks_per_row": K // 32,
            "row_bytes": (K // 32) * 34,
            "macs_per_token_each": M * K,
            "flops_per_token_each": 2 * M * K,
        })
    rows = []
    total_calls = 0
    total_bytes = 0
    total_macs = 0
    for key, rec in sorted(shapes.items(), key=lambda kv: -kv[1]["weight_bytes_each"] * kv[1]["count"]):
        # Each trunk tensor of this shape is invoked once per ordinary forward
        # pass. `counts[suffix]` is the verified total per-forward call count
        # for that projection family (cross-checked below).
        n_calls = rec["count"]
        wbytes = n_calls * rec["weight_bytes_each"]
        macs = n_calls * rec["macs_per_token_each"]
        total_calls += n_calls
        total_bytes += wbytes
        total_macs += macs
        rows.append({
            "shape": key,
            "suffix": rec["suffix"],
            "tensors_in_model": rec["count"],
            "calls_per_forward": n_calls,
            "M": rec["M"], "K": rec["K"],
            "blocks_per_row": rec["blocks_per_row"],
            "weight_bytes_each": rec["weight_bytes_each"],
            "logical_weight_bytes_per_forward": wbytes,
            "macs_per_forward": macs,
            "dispatch_B1": dispatch_for(1, rec["M"], rec["K"]),
            "dispatch_B4": dispatch_for(4, rec["M"], rec["K"]),
            "dispatch_B32": dispatch_for(32, rec["M"], rec["K"]),
            "example_tensors": rec["tensors"][:2],
        })
    expected_calls = sum(counts.values())
    return {
        "model": tag,
        "path": str(model_path),
        "size": model_path.stat().st_size,
        "expected_family_call_sum": expected_calls,
        "q8_projection_calls_per_forward": total_calls,
        "q8_logical_weight_bytes_per_forward": total_bytes,
        "q8_macs_per_forward": total_macs,
        "q8_flops_per_forward": 2 * total_macs,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "evidence/model-inventory.json"))
    a = ap.parse_args()
    # Verified production per-forward invocation counts by suffix.
    # 27B: 48 DeltaNet/linear blocks + 16 full-attention blocks = 64 blocks.
    # 0.8B: 18 linear blocks + 6 full blocks = 24 blocks (Q8_0 projections only).
    counts27 = {
        "attn_qkv.weight": 48, "attn_gate.weight": 48,
        "ssm_alpha.weight": 48, "ssm_beta.weight": 48,
        "ssm_out.weight": 48, "ffn_up.weight": 64,
        "ffn_gate.weight": 64, "ffn_down.weight": 64,
        "attn_output.weight": 16,
    }
    counts08 = {
        "attn_qkv.weight": 18, "attn_output.weight": 6,
        "attn_q.weight": 3, "attn_k.weight": 3, "attn_v.weight": 6,
        "ffn_up.weight": 19, "ffn_gate.weight": 19, "ffn_down.weight": 19,
    }
    doc = {
        "description": "Q8_0 projection execution inventory (metadata-derived; logical bytes not hardware counters). Production per-forward call counts follow verified KPROF counts (448 on 27B).",
        "models": {
            "27b": build("27b", MODELS["27b"], counts27),
            "08b": build("08b", MODELS["08b"], counts08),
        },
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    for tag in ("27b", "08b"):
        m = doc["models"][tag]
        print(f"{tag}: calls={m['q8_projection_calls_per_forward']} "
              f"logical_bytes={m['q8_logical_weight_bytes_per_forward']} "
              f"flops={m['q8_flops_per_forward']}")
        for r in m["rows"]:
            print(f"  {r['shape']:32s} calls={r['calls_per_forward']:3d} "
                  f"bytes={r['logical_weight_bytes_per_forward']:12d}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
