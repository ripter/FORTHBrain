#!/usr/bin/env python3
"""R003.G.2C Milestone 1 — BF16 projection execution inventory.

Reads GGUF tensor metadata only (no weights loaded) for both supported models
and reports every BF16 projection shape, per-forward invocation count, logical
weight bytes and the current production dispatch policy (graph=2 `auto`,
graph=2 `strict`/`qkv`, graph=4).  Counts are static derivation from model
configuration (16 full-attention blocks on 27B); they are cross-checked
against runtime counters by the whole-engine runs elsewhere in this
assignment.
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


def dispatch_bf16(B: int, M: int, mode: str, graph: int) -> dict:
    """Production selector (`mt-bf16-use-gpu?` / `mt-select-dispatch-bf16`,
    graph=4 `m4-proj`)."""
    if graph == 4:
        off_gpu = True  # graph4 `m4-proj` always dispatches BF16 on GPU
    else:
        if mode == "off":
            off_gpu = False
        elif mode in ("strict", "dd_exp", "f32_exp"):
            off_gpu = True
        elif mode == "output":
            off_gpu = M >= 65536
        elif mode == "qkv":
            off_gpu = M < 65536
        else:  # auto
            off_gpu = (M >= 65536) or (M >= 8192 and B >= 16)
    if not off_gpu:
        return {"device": "cpu_r002", "kernel": "r002_bf16_f2_pw_ldnp (B=1) / gemm-bf16-f32-forth-neon (B>1)",
                "grid": None, "threads": None}
    if B >= 16 and M < 65536:
        return {"device": "gpu", "kernel": "bf16_a6_strict_dd_cert_s8_b4",
                "grid": [((M + 15) // 16) * 128, (B + 3) // 4, 1], "threads": [128, 1, 1],
                "lanes_per_row": 8, "tokens_per_group": 4}
    return {"device": "gpu", "kernel": "bf16_a6_strict_dd_cert_s8",
            "grid": [((M + 15) // 16) * 128, B, 1], "threads": [128, 1, 1],
            "lanes_per_row": 8, "tokens_per_group": 1}


def build(tag: str, path: Path) -> dict:
    info = parse_gguf_independent(path)
    shapes = defaultdict(lambda: {"count": 0, "tensors": []})
    for t in info.tensors:
        if t.type_name != "bf16":
            continue
        if t.name.startswith("blk."):
            blk = int(t.name.split(".")[1])
            # 27B carries an unused MTP block (blk.64) that is never executed.
            if tag == "27b" and blk == 64:
                continue
            suffix = t.name.split(".", 2)[2]
            family = suffix
        else:
            family = t.name
        M, K = t.dims[1], t.dims[0]
        key = f"{family}|M={M}|K={K}"
        shapes[key]["count"] += 1
        shapes[key]["tensors"].append(t.name)
        shapes[key].update({"family": family, "M": M, "K": K,
                            "weight_bytes_each": t.nbytes,
                            "row_bytes": K * 2,
                            "file_offset_each": t.file_offset})
    rows = []
    total_calls = total_bytes = total_macs = 0
    for key, rec in sorted(shapes.items(), key=lambda kv: -kv[1]["weight_bytes_each"] * kv[1]["count"]):
        n = rec["count"]
        wb = n * rec["weight_bytes_each"]
        macs = n * rec["M"] * rec["K"]
        total_calls += n
        total_bytes += wb
        total_macs += macs
        rows.append({
            "shape": key, "family": rec["family"], "M": rec["M"], "K": rec["K"],
            "tensors_in_model": n, "calls_per_forward": n,
            "weight_bytes_each": rec["weight_bytes_each"],
            "logical_weight_bytes_per_forward": wb,
            "macs_per_forward": macs,
            "file_offset_example": rec["file_offset_each"],
            "dispatch": {f"g{g}_{m}_B{B}": dispatch_bf16(B, rec["M"], m, g)
                         for g in (2, 4) for m in ("auto", "strict") for B in (1, 32)},
            "example_tensors": rec["tensors"][:2],
        })
    return {
        "model": tag, "path": str(path), "size": path.stat().st_size,
        "bf16_projection_calls_per_forward": total_calls,
        "bf16_logical_weight_bytes_per_forward": total_bytes,
        "bf16_macs_per_forward": total_macs,
        "bf16_flops_per_forward": 2 * total_macs,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "evidence/bf16-inventory.json"))
    a = ap.parse_args()
    doc = {
        "description": "BF16 projection execution inventory (GGUF metadata; logical bytes, not hardware "
                       "traffic). Per-forward counts are static (executed BF16 projections of one forward "
                       "pass; output.weight once per forward that produces logits).",
        "models": {tag: build(tag, p) for tag, p in MODELS.items()},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    for tag in ("27b", "08b"):
        m = doc["models"][tag]
        print(f"{tag}: calls={m['bf16_projection_calls_per_forward']} "
              f"bytes={m['bf16_logical_weight_bytes_per_forward']} "
              f"macs={m['bf16_macs_per_forward']}")
        for r in m["rows"]:
            print(f"  {r['shape']:40s} n={r['tensors_in_model']:3d} bytes={r['logical_weight_bytes_per_forward']:12d}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
