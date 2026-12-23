#!/usr/bin/env python3
"""R003.G.1 — Record model file identity and read-only GGUF inventory."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # noqa: E402

MODELS = {
    "qwen35_08b": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
    "qwen38_27b": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
}
EXPECTED = {
    "qwen35_08b": ("167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805", 1186443520),
    "qwen38_27b": ("af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377", 31457991680),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out = {"models": {}}
    for tag, path in MODELS.items():
        size = path.stat().st_size
        sha = sha256_file(path)
        exp_sha, exp_size = EXPECTED[tag]
        info = parse_gguf_independent(path)
        bytype: dict[str, list[int]] = {}
        for t in info.tensors:
            bytype.setdefault(t.type_name, [0, 0])
            bytype[t.type_name][0] += 1
            bytype[t.type_name][1] += t.nbytes
        kv_sel = {}
        for k in ("general.architecture", "qwen35.block_count", "qwen35.embedding_length",
                  "qwen35.feed_forward_length", "qwen35.attention.head_count",
                  "qwen35.attention.head_count_kv", "qwen35.attention.key_length",
                  "qwen35.attention.value_length", "qwen35.rope.dimension_count",
                  "qwen35.ssm.inner_size", "qwen35.ssm.group_count",
                  "qwen35.ssm.state_size", "qwen35.ssm.time_step_rank",
                  "qwen35.ssm.conv_kernel"):
            if k in info.kv:
                kv_sel[k] = info.kv[k][1]
        full_layers = [t.name.split(".")[1] for t in info.tensors if t.name.endswith(".attn_q.weight")]
        linear_layers = [t.name.split(".")[1] for t in info.tensors if t.name.endswith(".attn_qkv.weight")]
        out["models"][tag] = {
            "path": str(path),
            "size_bytes": size,
            "size_expected_bytes": exp_size,
            "size_match": size == exp_size,
            "sha256": sha,
            "sha256_expected": exp_sha,
            "sha256_match": sha == exp_sha,
            "gguf_version": info.version,
            "alignment": info.alignment,
            "data_offset": info.data_offset,
            "n_tensors": info.n_tensors,
            "tensor_bytes_by_type": bytype,
            "selected_kv": kv_sel,
            "full_attention_layers": len(full_layers),
            "linear_attention_layers": len(linear_layers),
            "trunk_tensor_summary": {
                "output_weight_type": next(t.type_name for t in info.tensors if t.name == "output.weight") if any(t.name == "output.weight" for t in info.tensors) else None,
                "token_embd_type": next(t.type_name for t in info.tensors if t.name == "token_embd.weight"),
            },
        }
    ok = all(m["size_match"] and m["sha256_match"] for m in out["models"].values())
    out["ok"] = ok
    p = EXP / "evidence/model-identity.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"MODEL_IDENTITY ok={ok} " + " ".join(
        f"{k}:size={v['size_bytes']}:sha={v['sha256'][:12]}" for k, v in out["models"].items()))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
