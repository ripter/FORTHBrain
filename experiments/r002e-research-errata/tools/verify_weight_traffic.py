#!/usr/bin/env python3
"""R002.E — verify the per-token weight traffic used by the R002.S headroom math.

R002.S reports 29,526,829,056 bytes (~29.53 GB) of decode weight traffic per
generated token for Qwen3.8-27B ("trunk + LM head"), and derives a theoretical
CPU DRAM floor of 234.6 ms/token at 127.15 GB/s. This tool recomputes that
traffic from the GGUF tensor directory with the repository's independent parser
(no engine code), so the headroom arithmetic can be re-derived from corrected
evidence.

Excluded, with reasons:
  * blk.64.*  — the MTP block, not executed by the text trunk configuration.
  * token_embd.weight — one row is read per token, not the whole matrix.

Read-only; prints JSON.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.gguf_ref import parse_gguf_independent  # noqa: E402

MODEL = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
R002S_TRAFFIC = 29_526_829_056
R002S_CEILING_GBS = 127.15


def main() -> int:
    info = parse_gguf_independent(MODEL)
    # A block is an MTP block if it carries any nextn.* tensor; the whole block
    # is then excluded, not only its nextn.* tensors.
    mtp_blocks = {
        int(re.match(r"blk\.(\d+)\.", t.name).group(1))
        for t in info.tensors
        if t.name.startswith("blk.") and t.name.split(".", 2)[2].startswith("nextn.")
    }
    trunk_blocks = set()
    trunk_bytes = 0
    head_bytes = 0
    embed_bytes = 0
    by_type: dict[str, int] = {}

    for tensor in info.tensors:
        match = re.match(r"blk\.(\d+)\.", tensor.name)
        if match:
            index = int(match.group(1))
            if index in mtp_blocks:
                continue
            trunk_blocks.add(index)
            trunk_bytes += tensor.nbytes
            by_type[tensor.type_name] = by_type.get(tensor.type_name, 0) + tensor.nbytes
        elif tensor.name in ("output.weight", "output_norm.weight"):
            head_bytes += tensor.nbytes
            by_type[tensor.type_name] = by_type.get(tensor.type_name, 0) + tensor.nbytes
        elif tensor.name == "token_embd.weight":
            embed_bytes += tensor.nbytes

    total = trunk_bytes + head_bytes
    result = {
        "model": str(MODEL),
        "trunk_blocks": len(trunk_blocks),
        "trunk_block_range": [min(trunk_blocks), max(trunk_blocks)],
        "mtp_blocks_excluded": sorted(mtp_blocks),
        "trunk_weight_bytes": trunk_bytes,
        "lm_head_weight_bytes": head_bytes,
        "embedding_bytes_excluded": embed_bytes,
        "decode_weight_bytes_per_token": total,
        "decode_weight_gb_decimal": round(total / 1e9, 4),
        "by_ggml_type_bytes": by_type,
        "r002s_reported_bytes": R002S_TRAFFIC,
        "delta_bytes_vs_r002s": total - R002S_TRAFFIC,
        "delta_pct_vs_r002s": round((total - R002S_TRAFFIC) / R002S_TRAFFIC * 100, 4),
        "theoretical_floor_ms_per_token_at_r002s_ceiling": round(total / (R002S_CEILING_GBS * 1e9) * 1000, 3),
        "theoretical_tok_per_s_at_r002s_ceiling": round(R002S_CEILING_GBS * 1e9 / total, 4),
        "theoretical_tok_per_s_at_125_4_gbs": round(125.4e9 / total, 4),
        "note": "bytes are tensor payload bytes from the GGUF directory; the engine reads each "
                "trunk tensor once per generated token and the LM head once per token.",
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
