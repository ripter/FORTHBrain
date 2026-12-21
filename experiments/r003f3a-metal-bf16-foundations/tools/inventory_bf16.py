#!/usr/bin/env python3
"""R003.F.3A — exact BF16 projection inventory for both supported Qwen models.

Reads only GGUF headers/tensor directories (never loads weight payloads) through
tests/gguf_ref.py, and records BF16 projection dimensions, sizes, storage
offsets/alignment, and zero-copy eligibility.
"""
from __future__ import annotations
import json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
sys.path.insert(0, str(ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # type: ignore

MODELS = {
    "qwen38_27b": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
    "qwen35_08b": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
}

def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    out = {"assignment": "R003.F.3A", "source": "tests/gguf_ref.py independent GGUF v3 parser", "models": {}}
    for key, path in MODELS.items():
        g = parse_gguf_independent(path)
        kv = g.kv
        def mval(name, default=None):
            return kv[name][1] if name in kv else default
        meta = {
            "architecture": mval("general.architecture"),
            "block_count": mval("qwen35.block_count"),
            "nextn_predict_layers": mval("qwen35.nextn_predict_layers", 0),
            "embedding_length": mval("qwen35.embedding_length"),
            "feed_forward_length": mval("qwen35.feed_forward_length"),
            "head_count": mval("qwen35.attention.head_count"),
            "head_count_kv": mval("qwen35.attention.head_count_kv"),
            "key_length": mval("qwen35.attention.key_length"),
            "full_attention_interval": mval("qwen35.full_attention_interval"),
            "vocab_size": mval("tokenizer.ggml.tokens"),
        }
        if isinstance(meta["vocab_size"], dict):
            meta["vocab_size"] = meta["vocab_size"].get("array_len")
        n_trunk = int(meta["block_count"] - (meta["nextn_predict_layers"] or 0))
        by_type = defaultdict(lambda: {"count": 0, "bytes": 0})
        bf16 = []
        for t in g.tensors:
            by_type[t.type_name]["count"] += 1
            by_type[t.type_name]["bytes"] += t.nbytes
            if t.type_name == "bf16":
                blk = int(t.name.split(".")[1]) if t.name.startswith("blk.") else -1
                executable = (blk >= 0 and blk < n_trunk) or t.name == "output.weight"
                bf16.append({
                    "name": t.name,
                    "dims_ne0_K": t.dims[0],
                    "dims_ne1_M": t.dims[1] if len(t.dims) > 1 else None,
                    "bytes": t.nbytes,
                    "file_offset": t.file_offset,
                    "file_offset_mod_32": t.file_offset % 32,
                    "file_offset_mod_64": t.file_offset % 64,
                    "file_offset_mod_4": t.file_offset % 4,
                    "in_file_bounds": t.file_offset + t.nbytes <= g.file_size,
                    "executable_trunk_or_head": executable,
                })
        # group trunk/head projections by role
        groups = defaultdict(lambda: {"count": 0, "bytes_each": 0, "bytes_total": 0,
                                     "K": None, "M": None, "offsets": []})
        for t in bf16:
            if not t["executable_trunk_or_head"]:
                continue
            name = t["name"]
            if name == "output.weight":
                role = "output.weight"
            else:
                role = "blk.*." + name.split(".", 2)[2]
            gr = groups[role]
            gr["count"] += 1
            gr["bytes_each"] = t["bytes"]
            gr["bytes_total"] += t["bytes"]
            gr["K"] = t["dims_ne0_K"]
            gr["M"] = t["dims_ne1_M"]
            gr["offsets"].append(t["file_offset"])
        projection_groups = []
        for role in sorted(groups):
            gr = groups[role]
            offs = gr.pop("offsets")
            gr["role"] = role
            gr["M_mod_2"] = gr["M"] % 2 if gr["M"] else None
            gr["K_mod_16"] = gr["K"] % 16 if gr["K"] else None
            gr["K_mod_32"] = gr["K"] % 32 if gr["K"] else None
            gr["all_offsets_mod_64_zero"] = all(o % 64 == 0 for o in offs)
            gr["all_offsets_mod_256"] = sorted(set(o % 256 for o in offs))
            gr["zero_copy_eligible_4byte_offset"] = all(o % 4 == 0 for o in offs) and all(
                t["in_file_bounds"] for t in bf16 if t["executable_trunk_or_head"] and
                (t["name"] == "output.weight" or "blk.*." + t["name"].split(".", 2)[2] == role))
            projection_groups.append(gr)
        trunk_bf = [t for t in bf16 if t["executable_trunk_or_head"]]
        unused_bf = [t for t in bf16 if not t["executable_trunk_or_head"]]
        out["models"][key] = {
            "path": str(path).replace(str(Path.home()), "~"),
            "file_size": g.file_size,
            "gguf_version": g.version,
            "alignment": g.alignment,
            "data_offset": g.data_offset,
            "n_tensors": len(g.tensors),
            "n_kv": g.n_kv,
            "metadata": meta,
            "trunk_layers": n_trunk,
            "full_attention_layers": n_trunk // int(meta["full_attention_interval"]),
            "tensors_by_type": dict(by_type),
            "bf16_total_count": len(bf16),
            "bf16_total_bytes": sum(t["bytes"] for t in bf16),
            "executable_bf16_projection_count": len(trunk_bf),
            "executable_bf16_projection_bytes": sum(t["bytes"] for t in trunk_bf),
            "projection_groups": projection_groups,
            "unused_mtp_bf16_tensors": [
                {k: t[k] for k in ("name", "dims_ne0_K", "dims_ne1_M", "bytes", "file_offset")}
                for t in unused_bf
            ],
            "all_bf16_file_offsets_mod_64_zero": all(t["file_offset_mod_64"] == 0 for t in bf16),
            "all_bf16_in_file_bounds": all(t["in_file_bounds"] for t in bf16),
        }
        print(f"{key}: n_tensors={len(g.tensors)} bf16={len(bf16)} "
              f"executable_bf16={len(trunk_bf)} bytes={sum(t['bytes'] for t in trunk_bf)}")
        if key == "qwen35_08b":
            assert len(bf16) == 0
    (EVID / "bf16-inventory.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE", EVID / "bf16-inventory.json")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
