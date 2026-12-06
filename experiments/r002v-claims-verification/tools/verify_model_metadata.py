#!/usr/bin/env python3
"""Independent verification of the model-architecture claims in README.md.

Parses the GGUF metadata and tensor directory of each reference Brain with the
repository's independent parser (tests/gguf_ref.py, no engine code involved) and
checks the documented architecture facts, including the layer-type split that
the README states as counts (18 Gated DeltaNet recurrent layers and 6
full-attention layers for Qwen3.5-0.8B; the 64-layer text trunk plus excluded
MTP block for Qwen3.8-27B).

The layer-type split is verified from the tensor names actually present in each
block (full-attention blocks carry attn_q/attn_k/attn_v/attn_output; recurrent
blocks carry ssm_* tensors), not inferred from full_attention_interval alone.

Read-only. Exits non-zero if any documented claim fails.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402

SMOLLM2 = ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
QWEN08B = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
QWEN27B = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")

RESULTS: list[tuple[str, bool, str]] = []


def check(claim: str, ok: bool, detail: str) -> None:
    RESULTS.append((claim, bool(ok), detail))


def kv(info, key, default=None):
    entry = info.kv.get(key)
    return default if entry is None else entry[1]


def array_len(value):
    """Declared element count of a GGUF array value.

    parse_gguf_independent stores arrays as (kind, elem_type, count, elements).
    """
    if isinstance(value, tuple) and len(value) == 4 and isinstance(value[2], int):
        return value[2]
    if isinstance(value, list):
        return len(value)
    return None


def output_vocab(info):
    """Vocabulary size read from the output projection tensor shape (ne1 = rows).

    Qwen3.5-0.8B ties the output projection to the embedding, so token_embd.weight
    is used when output.weight is absent. Returns (rows, tensor_name).
    """
    for name in ("output.weight", "token_embd.weight"):
        for tensor in info.tensors:
            if tensor.name == name and len(tensor.dims) >= 2:
                return tensor.dims[1], name
    return None, None


FULL_ATTENTION_TENSORS = frozenset({
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
})


def block_types(info) -> dict[int, set[str]]:
    """Classify each blk.N by the tensor families it actually contains.

    Recurrent (Gated DeltaNet) blocks carry attn_qkv/attn_gate plus ssm_* tensors;
    full-attention blocks carry the four separate projections. A block is only
    classified as full-attention when all four are present.
    """
    suffixes: dict[int, set[str]] = {}
    for tensor in info.tensors:
        match = re.match(r"blk\.(\d+)\.(.+)$", tensor.name)
        if match:
            suffixes.setdefault(int(match.group(1)), set()).add(match.group(2))
    kinds: dict[int, set[str]] = {}
    for index, names in suffixes.items():
        kind: set[str] = set()
        if FULL_ATTENTION_TENSORS <= names:
            kind.add("full-attention")
        if any(name.startswith("ssm_") for name in names):
            kind.add("recurrent")
        if any(name.startswith("nextn.") for name in names):
            kind.add("mtp")
        kinds[index] = kind
    return kinds


def main() -> int:
    # ---- SmolLM2-135M -----------------------------------------------------
    info = parse_gguf_independent(SMOLLM2)
    check("SmolLM2: Llama-style architecture",
          kv(info, "general.architecture") == "llama",
          f"general.architecture={kv(info, 'general.architecture')!r}")
    check("SmolLM2: dense 30-layer transformer",
          kv(info, "llama.block_count") == 30,
          f"llama.block_count={kv(info, 'llama.block_count')}")

    # ---- Qwen3.5-0.8B ----------------------------------------------------
    info = parse_gguf_independent(QWEN08B)
    arch = "qwen35"
    check("Qwen3.5-0.8B: 24 layers",
          kv(info, f"{arch}.block_count") == 24,
          f"block_count={kv(info, f'{arch}.block_count')}")
    check("Qwen3.5-0.8B: width 1024",
          kv(info, f"{arch}.embedding_length") == 1024,
          f"embedding_length={kv(info, f'{arch}.embedding_length')}")
    check("Qwen3.5-0.8B: FFN 3584",
          kv(info, f"{arch}.feed_forward_length") == 3584,
          f"feed_forward_length={kv(info, f'{arch}.feed_forward_length')}")
    check("Qwen3.5-0.8B: 8 query heads / 2 KV heads",
          kv(info, f"{arch}.attention.head_count") == 8
          and kv(info, f"{arch}.attention.head_count_kv") == 2,
          f"head_count={kv(info, f'{arch}.attention.head_count')} "
          f"head_count_kv={kv(info, f'{arch}.attention.head_count_kv')}")
    check("Qwen3.5-0.8B: full-attention interval 4",
          kv(info, f"{arch}.full_attention_interval") == 4,
          f"full_attention_interval={kv(info, f'{arch}.full_attention_interval')}")
    kinds = block_types(info)
    full = sorted(i for i, k in kinds.items() if "full-attention" in k)
    rec = sorted(i for i, k in kinds.items() if "recurrent" in k)
    check("Qwen3.5-0.8B: 6 full-attention layers (from tensor names)",
          len(full) == 6, f"full-attention blocks={full}")
    check("Qwen3.5-0.8B: 18 Gated DeltaNet recurrent layers (from tensor names)",
          len(rec) == 18, f"recurrent block count={len(rec)}")
    check("Qwen3.5-0.8B: every block is exactly one of the two kinds",
          len(full) + len(rec) == 24
          and not (set(full) & set(rec))
          and all(len(k & {"full-attention", "recurrent"}) == 1 for k in kinds.values()),
          f"classified={len(kinds)} blocks")
    rows, rows_tensor = output_vocab(info)
    check("Qwen3.5-0.8B: 248,320-way vocabulary",
          array_len(kv(info, "tokenizer.ggml.token_type")) == 248320 and rows == 248320,
          f"token_type array={array_len(kv(info, 'tokenizer.ggml.token_type'))} "
          f"{rows_tensor} rows={rows}")

    # ---- Qwen3.8-27B -----------------------------------------------------
    info = parse_gguf_independent(QWEN27B)
    blocks = kv(info, f"{arch}.block_count")
    kinds = block_types(info)
    mtp_blocks = sorted(i for i, k in kinds.items() if "mtp" in k)
    trunk = sorted(i for i in kinds if i not in mtp_blocks)
    full = sorted(i for i in trunk if "full-attention" in kinds[i])
    rec = sorted(i for i in trunk if "recurrent" in kinds[i])
    check("Qwen3.8-27B: GGUF block_count is 65 (64 trunk + 1 MTP)",
          blocks == 65, f"block_count={blocks}")
    check("Qwen3.8-27B: 64-layer text trunk after excluding the MTP block",
          len(trunk) == 64 and trunk[0] == 0 and trunk[-1] == 63,
          f"trunk blocks=0..{trunk[-1]} ({len(trunk)} layers)")
    check("Qwen3.8-27B: trailing MTP block identified by nextn.* tensors",
          mtp_blocks == [64], f"mtp blocks={mtp_blocks}")
    check("Qwen3.8-27B: 16 full-attention layers in the trunk (from tensor names)",
          len(full) == 16, f"full-attention blocks={full}")
    check("Qwen3.8-27B: 48 recurrent layers in the trunk (from tensor names)",
          len(rec) == 48, f"recurrent block count={len(rec)}")
    check("Qwen3.8-27B: width 5120 / FFN 17408 / 24 heads / 4 KV heads",
          kv(info, f"{arch}.embedding_length") == 5120
          and kv(info, f"{arch}.feed_forward_length") == 17408
          and kv(info, f"{arch}.attention.head_count") == 24
          and kv(info, f"{arch}.attention.head_count_kv") == 4,
          f"width={kv(info, f'{arch}.embedding_length')} "
          f"ffn={kv(info, f'{arch}.feed_forward_length')} "
          f"heads={kv(info, f'{arch}.attention.head_count')}/"
          f"{kv(info, f'{arch}.attention.head_count_kv')}")
    vision = [t.name for t in info.tensors
              if any(s in t.name.lower() for s in ("vision", "visual", "mmproj", "image"))]
    check("Qwen3.8-27B: no vision tensors in the executed GGUF",
          not vision, f"vision-like tensors={vision[:3]}")
    rows, rows_tensor = output_vocab(info)
    check("Qwen3.8-27B: 248,320-way vocabulary",
          array_len(kv(info, "tokenizer.ggml.token_type")) == 248320 and rows == 248320,
          f"token_type array={array_len(kv(info, 'tokenizer.ggml.token_type'))} "
          f"{rows_tensor} rows={rows}")

    width = max(len(c) for c, _, _ in RESULTS)
    failures = 0
    for claim, ok, detail in RESULTS:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"[{status}] {claim:<{width}}  {detail}")
    print(f"\n{len(RESULTS) - failures}/{len(RESULTS)} documented architecture claims verified")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
