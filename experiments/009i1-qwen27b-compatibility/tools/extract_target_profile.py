#!/usr/bin/env python3
"""Independent Qwen3.8-27B GGUF profile and tensor inventory extractor.

Reads the GGUF v3 header, metadata and tensor directory directly (never loads
weight payloads except targeted embedding rows in the embedding validator).
The output is the machine-readable target compatibility profile used by the
009I.1 contract.

Usage:
  python3 extract_target_profile.py TARGET.gguf OUTDIR
"""
from __future__ import annotations

import collections
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tests.gguf_ref import (  # noqa: E402
    GGML_TYPES,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    parse_gguf_independent,
)

# Expected identity recorded by the assignment and previous experiments.
EXPECTED_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
EXPECTED_BYTES = 31_457_991_680


class RawGGUF:
    """Second independent pass with array-element addressing.

    tests.gguf_ref intentionally samples large arrays to stay cheap. This pass
    records the byte offset of every KV value so selected tokenizer elements can
    be read without materialising the 248,320-entry vocab or 247,587 merges.
    """

    def __init__(self, path: Path):
        self.path = path
        self.file_size = path.stat().st_size
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("bad magic")
            self.version, self.n_tensors, self.n_kv = struct.unpack("<Iqq", f.read(20))
            if self.version != 3:
                raise ValueError(f"unexpected GGUF version {self.version}")
            self.kv = {}
            for _ in range(self.n_kv):
                key = self._read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                entry = {"type": vtype, "value_off": f.tell()}
                if vtype == GGUF_TYPE_STRING:
                    entry["value"] = self._read_str(f)
                elif vtype == GGUF_TYPE_ARRAY:
                    atype, alen = struct.unpack("<IQ", f.read(12))
                    entry.update({"array_type": atype, "length": alen, "data_off": f.tell()})
                    if atype == GGUF_TYPE_STRING:
                        # Walk the string array; data_off was recorded above.
                        for _ in range(alen):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                    else:
                        elem = struct.calcsize(self._fmt(atype))
                        f.seek(alen * elem, 1)
                else:
                    entry["value"] = struct.unpack(self._fmt(vtype), f.read(struct.calcsize(self._fmt(vtype))))[0]
                self.kv[key] = entry
            self.tensor_dir_off = f.tell()

    @staticmethod
    def _fmt(vtype: int) -> str:
        return {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                6: "<f", 7: "<b", 10: "<Q", 11: "<q", 12: "<d"}[vtype]

    @staticmethod
    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def _array_str_offset(self, f, alen: int) -> int:
        start = f.tell()
        for _ in range(alen):
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        return start

    def array_str(self, key: str, index: int) -> str:
        e = self.kv[key]
        if e["array_type"] != GGUF_TYPE_STRING:
            raise ValueError(f"{key} is not a string array")
        if not 0 <= index < e["length"]:
            raise IndexError(index)
        with self.path.open("rb") as f:
            f.seek(e["data_off"])
            for _ in range(index):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, 1)
            return self._read_str(f)

    def array_int(self, key: str, index: int) -> int:
        e = self.kv[key]
        fmt = self._fmt(e["array_type"])
        size = struct.calcsize(fmt)
        with self.path.open("rb") as f:
            f.seek(e["data_off"] + index * size)
            return struct.unpack(fmt, f.read(size))[0]


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def tensor_row_bytes(t) -> int | None:
    """Bytes per contiguous row (ne[0]) for row-addressable tensor types."""
    name, bs, ts = GGML_TYPES[t.ggml_type]
    if t.dims[0] % bs:
        return None
    return (t.dims[0] // bs) * ts


def build(path: Path) -> tuple[dict, dict]:
    sha = hashlib.sha256(path.read_bytes()).hexdigest() if path.stat().st_size < 1 << 26 else None
    m = parse_gguf_independent(path)
    if sha is None:
        # Stream the full 31 GB file; this is the independent identity check.
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        sha = h.hexdigest()

    kv = {k: v[1] for k, v in m.kv.items()}
    raw = RawGGUF(path)

    block_all = int(kv["qwen35.block_count"])
    nextn = int(kv.get("qwen35.nextn_predict_layers", 0))
    trunk = block_all - nextn
    interval = int(kv["qwen35.full_attention_interval"])
    full_layers = [i for i in range(trunk) if (i + 1) % interval == 0]
    recurrent_layers = [i for i in range(trunk) if (i + 1) % interval != 0]

    by_name = {t.name: t for t in m.tensors}
    mtp_names = sorted(n for n in by_name if n.startswith(f"blk.{trunk}."))
    mtp_tensors = [by_name[n] for n in mtp_names]
    trunk_tensors = [t for t in m.tensors if t.name.startswith("blk.")
                     and int(t.name.split(".")[1]) < trunk]
    global_tensors = [t for t in m.tensors if not t.name.startswith("blk.")]

    def desc(name: str) -> dict:
        t = by_name[name]
        return {
            "type": t.type_name,
            "ggml_type": t.ggml_type,
            "dims": t.dims,
            "nbytes": t.nbytes,
            "row_bytes": tensor_row_bytes(t),
            "file_offset": t.file_offset,
        }

    emb = by_name["token_embd.weight"]
    out = by_name["output.weight"]
    outn = by_name["output_norm.weight"]

    tokenizer = {
        "model": kv["tokenizer.ggml.model"],
        "pre": kv["tokenizer.ggml.pre"],
        "tokens": raw.kv["tokenizer.ggml.tokens"]["length"],
        "merges": raw.kv["tokenizer.ggml.merges"]["length"],
        "token_type_entries": raw.kv["tokenizer.ggml.token_type"]["length"],
        "token_type_element_type": raw.kv["tokenizer.ggml.token_type"]["array_type"],
        "special_ids": {
            k: int(kv[k]) for k in (
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.padding_token_id",
            ) if k in kv
        },
        "special_tokens": {},
        "add_bos_token": bool(kv.get("tokenizer.ggml.add_bos_token", False)),
    }
    for key, tid in tokenizer["special_ids"].items():
        tokenizer["special_tokens"][key] = {
            "id": tid,
            "text": raw.array_str("tokenizer.ggml.tokens", tid),
            "token_type": raw.array_int("tokenizer.ggml.token_type", tid),
        }

    template = kv["tokenizer.chat_template"].encode()
    template_path = ROOT / "chat/templates/qwen38-27b.txt"
    chat = {
        "sha256": hashlib.sha256(template).hexdigest(),
        "bytes": len(template),
        "matches_repo_template": template_path.exists() and template == template_path.read_bytes(),
        "repo_template": str(template_path.relative_to(ROOT)) if template_path.exists() else None,
    }

    all_types = collections.Counter(t.type_name for t in m.tensors)
    trunk_types = collections.Counter(t.type_name for t in trunk_tensors)
    global_types = collections.Counter(t.type_name for t in global_tensors)
    mtp_types = collections.Counter(t.type_name for t in mtp_tensors)

    tensor_bytes_total = sum(t.nbytes for t in m.tensors)
    aligned_total = sum(align_up(t.nbytes, m.alignment) for t in m.tensors)
    overhead = m.file_size - tensor_bytes_total

    # Reconcile the inconsistent historical size statements explicitly.
    gib = 1024 ** 3
    gb = 1_000_000_000
    size_reconciliation = {
        "file_bytes": m.file_size,
        "file_gib": round(m.file_size / gib, 9),
        "file_gb_decimal": round(m.file_size / gb, 9),
        "tensor_payload_bytes": tensor_bytes_total,
        "tensor_payload_gib": round(tensor_bytes_total / gib, 9),
        "tensor_payload_gb_decimal": round(tensor_bytes_total / gb, 9),
        "header_and_alignment_bytes": overhead,
        "data_offset": m.data_offset,
        "sum_aligned_tensor_bytes": aligned_total,
        "data_offset_plus_aligned": m.data_offset + aligned_total,
        "byte_units_note": (
            "Historical '26.29 GB' is decimal GB for the 64-layer trunk payload; "
            "'32 GiB' for KV at the advertised context is binary. All values here "
            "are labelled explicitly."
        ),
    }

    profile = {
        "schema": "forthbrain.target-profile.v1",
        "experiment": "009i1-qwen27b-compatibility",
        "identity": {
            "path": str(path),
            "file": path.name,
            "file_bytes": m.file_size,
            "sha256": sha,
            "expected_sha256": EXPECTED_SHA256,
            "expected_file_bytes": EXPECTED_BYTES,
            "sha256_matches": sha == EXPECTED_SHA256,
            "bytes_match": m.file_size == EXPECTED_BYTES,
            "gguf_version": m.version,
            "alignment": m.alignment,
            "data_offset": m.data_offset,
            "n_kv": m.n_kv,
            "n_tensors": m.n_tensors,
        },
        "architecture": {
            "general.architecture": kv["general.architecture"],
            "general.name": kv.get("general.name"),
            "general.type": kv.get("general.type"),
            "general.size_label": kv.get("general.size_label"),
            "general.file_type": kv.get("general.file_type"),
            "quantized_by": kv.get("general.quantized_by"),
        },
        "text_trunk": {
            "block_count_all": block_all,
            "nextn_predict_layers": nextn,
            "trunk_layers": trunk,
            "full_attention_interval": interval,
            "full_attention_layers": full_layers,
            "recurrent_layers": recurrent_layers,
            "full_attention_count": len(full_layers),
            "recurrent_count": len(recurrent_layers),
            "mtp_block_index": trunk if nextn else None,
            "mtp_executed": False,
            "derivation": "trunk = block_count - nextn_predict_layers; full = (i+1) % interval == 0 for i < trunk",
        },
        "dimensions": {
            "hidden_size": int(kv["qwen35.embedding_length"]),
            "feed_forward_size": int(kv["qwen35.feed_forward_length"]),
            "attention_head_count": int(kv["qwen35.attention.head_count"]),
            "attention_head_count_kv": int(kv["qwen35.attention.head_count_kv"]),
            "key_length": int(kv["qwen35.attention.key_length"]),
            "value_length": int(kv["qwen35.attention.value_length"]),
            "query_heads": int(kv["qwen35.attention.head_count"]),
            "kv_heads": int(kv["qwen35.attention.head_count_kv"]),
            "query_head_dim": int(kv["qwen35.attention.key_length"]),
            "kv_head_dim": int(kv["qwen35.attention.value_length"]),
            "attention_scale_denominator": "sqrt(key_length) = sqrt(256) = 16",
            "vocab_size": int(tokenizer["tokens"]),
            "context_length_advertised": int(kv["qwen35.context_length"]),
        },
        "recurrent": {
            "state_size": int(kv["qwen35.ssm.state_size"]),
            "group_count_key_heads": int(kv["qwen35.ssm.group_count"]),
            "time_step_rank_value_heads": int(kv["qwen35.ssm.time_step_rank"]),
            "inner_size": int(kv["qwen35.ssm.inner_size"]),
            "conv_kernel": int(kv["qwen35.ssm.conv_kernel"]),
            "key_dim": int(kv["qwen35.ssm.state_size"]) * int(kv["qwen35.ssm.group_count"]),
            "value_dim": int(kv["qwen35.ssm.state_size"]) * int(kv["qwen35.ssm.time_step_rank"]),
            "conv_dim": 2 * int(kv["qwen35.ssm.state_size"]) * int(kv["qwen35.ssm.group_count"])
                         + int(kv["qwen35.ssm.state_size"]) * int(kv["qwen35.ssm.time_step_rank"]),
            "value_to_key_head_mapping": "key_head = value_head mod group_count (16)",
            "inner_size_relation": "inner_size == state_size * time_step_rank",
        },
        "rope": {
            "dimension_count": int(kv["qwen35.rope.dimension_count"]),
            "dimension_sections": list(kv["qwen35.rope.dimension_sections"][3]),
            "freq_base": float(kv["qwen35.rope.freq_base"]),
            "rms_epsilon": float(kv["qwen35.attention.layer_norm_rms_epsilon"]),
            "text_only_interpretation": "single text axis => NEOX RoPE over first dimension_count dims",
        },
        "tensor_contracts": {
            "token_embd.weight": desc("token_embd.weight"),
            "output.weight": desc("output.weight"),
            "output_norm.weight": desc("output_norm.weight"),
            "tied_embeddings": False,
            "untied_projection": True,
            "embedding_row_addressable": tensor_row_bytes(emb) is not None,
            "output_row_addressable": tensor_row_bytes(out) is not None,
            "block_samples": {
                name: desc(name) for name in (
                    "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight",
                    "blk.0.ssm_conv1d.weight", "blk.0.ssm_a",
                    "blk.3.attn_q.weight", "blk.3.attn_k.weight",
                    "blk.3.attn_v.weight", "blk.3.attn_output.weight",
                    "blk.63.attn_q.weight", "blk.63.ffn_down.weight",
                ) if name in by_name
            },
        },
        "mtp": {
            "block_index": trunk if nextn else None,
            "tensor_count": len(mtp_tensors),
            "types": dict(mtp_types),
            "tensor_bytes": sum(t.nbytes for t in mtp_tensors),
            "tensors": {t.name: {"type": t.type_name, "dims": t.dims,
                                 "nbytes": t.nbytes} for t in mtp_tensors},
            "has_nextn_eh_proj": f"blk.{trunk}.nextn.eh_proj.weight" in by_name,
            "has_nextn_enorm": f"blk.{trunk}.nextn.enorm.weight" in by_name,
            "has_nextn_hnorm": f"blk.{trunk}.nextn.hnorm.weight" in by_name,
            "has_nextn_shared_head_norm": f"blk.{trunk}.nextn.shared_head_norm.weight" in by_name,
            "auxiliary_only": True,
        },
        "tokenizer": tokenizer,
        "chat_template": chat,
        "tensor_summary": {
            "all_types": dict(all_types),
            "trunk_types": dict(trunk_types),
            "global_types": dict(global_types),
            "trunk_tensor_count": len(trunk_tensors),
            "global_tensor_count": len(global_tensors),
            "trunk_tensor_bytes": sum(t.nbytes for t in trunk_tensors),
            "global_tensor_bytes": sum(t.nbytes for t in global_tensors),
            "all_tensor_bytes": tensor_bytes_total,
        },
        "size_reconciliation": size_reconciliation,
    }

    inventory = {
        "schema": "forthbrain.tensor-inventory.v1",
        "file": path.name,
        "sha256": sha,
        "file_bytes": m.file_size,
        "alignment": m.alignment,
        "data_offset": m.data_offset,
        "n_tensors": m.n_tensors,
        "tensors": [
            {
                "name": t.name,
                "dims": t.dims,
                "type": t.type_name,
                "ggml_type": t.ggml_type,
                "nelems": t.nelems,
                "nbytes": t.nbytes,
                "rel_offset": t.rel_offset,
                "file_offset": t.file_offset,
                "row_bytes": tensor_row_bytes(t),
                "section": ("mtp" if nextn and t.name.startswith(f"blk.{trunk}.")
                            else "trunk" if t.name.startswith("blk.") else "global"),
            }
            for t in m.tensors
        ],
    }
    return profile, inventory


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    target, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    profile, inventory = build(target)
    (outdir / "target-model-profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    (outdir / "tensor-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({
        "sha256": profile["identity"]["sha256"],
        "sha256_matches": profile["identity"]["sha256_matches"],
        "file_bytes": profile["identity"]["file_bytes"],
        "trunk_layers": profile["text_trunk"]["trunk_layers"],
        "full_layers": profile["text_trunk"]["full_attention_layers"],
        "recurrent_count": profile["text_trunk"]["recurrent_count"],
        "mtp_tensors": profile["mtp"]["tensor_count"],
        "embedding": profile["tensor_contracts"]["token_embd.weight"],
        "output": profile["tensor_contracts"]["output.weight"],
    }, indent=2))


if __name__ == "__main__":
    main()
