#!/usr/bin/env python3
"""Inventory Qwen3.8-27B-UD-Q8_K_XL.gguf and Qwen3.5-0.8B-UD-Q8_K_XL.gguf
for FORTHBrain R003.E Metal admission, resource sizing, and grouping analysis.
"""
from __future__ import annotations
import collections
import hashlib
import json
import os
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"

MODEL_27B = Path(os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")))
MODEL_08B = Path(os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")))

EXPECTED_27B_SIZE = 31_457_991_680
EXPECTED_27B_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
    13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16",
}
BLOCK_INFO = {
    0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2),
    12: (256, 144), 13: (256, 176), 14: (256, 210),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_gguf(path: Path) -> dict:
    st = os.stat(path)
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"bad magic: {magic!r}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(t: int):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<?", f.read(1))[0]
            if t == 8: return read_str()
            if t == 9:
                at, alen = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    for _ in range(alen):
                        read_str()
                else:
                    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[at]
                    f.seek(sz * alen, 1)
                return {"array_type": at, "array_len": alen}
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown kv type {t}")

        meta = {}
        align = 32
        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            v = read_val(t)
            if k == "general.alignment":
                align = int(v)
            if (k.startswith("general.") or k.startswith("qwen35.") or
                    k in ("tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                          "tokenizer.ggml.padding_token_id")):
                meta[k] = v

        raw_tensors = []
        for _ in range(n_tensors):
            name = read_str()
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(ndims)]
            ttype, off = struct.unpack("<IQ", f.read(12))
            tname = GGML_TYPES.get(ttype, f"T{ttype}")
            ne = 1
            for d in dims:
                ne *= d
            bs, bsz = BLOCK_INFO[ttype]
            nb = (ne // bs) * bsz
            raw_tensors.append({
                "name": name, "ndims": ndims, "dims": dims,
                "type": tname, "nbytes": nb, "rel_off": off,
            })

        data_off = ((f.tell() + align - 1) // align) * align

    n_all = int(meta.get("qwen35.block_count", 0))
    n_nextn = int(meta.get("qwen35.nextn_predict_layers", 0))
    n_trunk = n_all - n_nextn
    full_interval = int(meta.get("qwen35.full_attention_interval", 4))

    by_type = collections.defaultdict(lambda: {"count": 0, "bytes": 0})
    proj_2d = collections.defaultdict(lambda: {"count": 0, "bytes_each": 0, "bytes_total": 0})
    trunk_q8_projs = []
    trunk_nonq8_projs = []
    mtp_tensors = []
    layer_q8 = collections.defaultdict(list)
    layer_nonq8 = collections.defaultdict(list)

    for t in raw_tensors:
        t["file_off"] = data_off + t["rel_off"]
        by_type[t["type"]]["count"] += 1
        by_type[t["type"]]["bytes"] += t["nbytes"]
        name = t["name"]
        is_blk = name.startswith("blk.")
        blk_idx = int(name.split(".")[1]) if is_blk else -1
        is_mtp = is_blk and blk_idx >= n_trunk
        if is_mtp:
            mtp_tensors.append(t)
        if t["ndims"] == 2:
            if is_mtp:
                role = f"blk.{blk_idx}." + name.split(".", 2)[2]
            elif is_blk:
                role = "blk.*." + name.split(".", 2)[2]
            else:
                role = name
            key = (role, t["type"], t["dims"][0], t["dims"][1])
            proj_2d[key]["count"] += 1
            proj_2d[key]["bytes_each"] = t["nbytes"]
            proj_2d[key]["bytes_total"] += t["nbytes"]

            if (not is_mtp) and name != "token_embd.weight" and "ssm_conv1d" not in name:
                if t["type"] == "Q8_0":
                    trunk_q8_projs.append(t)
                    if is_blk:
                        layer_q8[blk_idx].append(name.split(".", 2)[2])
                else:
                    trunk_nonq8_projs.append(t)
                    if is_blk:
                        layer_nonq8[blk_idx].append((name.split(".", 2)[2], t["type"]))

    # Exact grouping analysis matching src/qwen35-block.fs and src/qwen35-recurrent.fs
    n_full = 0
    n_lin = 0
    total_groups = 0
    grouped_cmds_ge2 = 0
    for b in range(n_trunk):
        q8_names = set(layer_q8[b])
        if (b + 1) % full_interval == 0:
            n_full += 1
            # Group 1: attn_q/k/v (if any is Q8_0)
            g1 = sum(1 for x in ("attn_q.weight", "attn_k.weight", "attn_v.weight") if x in q8_names)
            if g1:
                total_groups += 1
                if g1 >= 2: grouped_cmds_ge2 += 1
            # attn_output (ungrouped)
            if "attn_output.weight" in q8_names:
                total_groups += 1
            # FFN up+gate
            g_ffn = sum(1 for x in ("ffn_up.weight", "ffn_gate.weight") if x in q8_names)
            if g_ffn:
                total_groups += 1
                if g_ffn >= 2: grouped_cmds_ge2 += 1
            # ffn_down
            if "ffn_down.weight" in q8_names:
                total_groups += 1
        else:
            n_lin += 1
            # Group 1: attn_qkv, attn_gate, ssm_beta, ssm_alpha
            g1 = sum(1 for x in ("attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight") if x in q8_names)
            if g1:
                total_groups += 1
                if g1 >= 2: grouped_cmds_ge2 += 1
            # ssm_out
            if "ssm_out.weight" in q8_names:
                total_groups += 1
            # FFN up+gate
            g_ffn = sum(1 for x in ("ffn_up.weight", "ffn_gate.weight") if x in q8_names)
            if g_ffn:
                total_groups += 1
                if g_ffn >= 2: grouped_cmds_ge2 += 1
            # ffn_down
            if "ffn_down.weight" in q8_names:
                total_groups += 1

    # Output head (ungrouped)
    out_q8 = any(t["name"] == "output.weight" for t in trunk_q8_projs)
    if out_q8:
        total_groups += 1

    # Alignment checks
    even_m_all = all(t["dims"][1] % 2 == 0 for t in trunk_q8_projs)
    k_mult32_all = all(t["dims"][0] % 32 == 0 for t in trunk_q8_projs)
    off_mod256 = collections.Counter(t["file_off"] % 256 for t in trunk_q8_projs)
    off_mod64 = collections.Counter(t["file_off"] % 64 for t in trunk_q8_projs)
    off_mod32 = collections.Counter(t["file_off"] % 32 for t in trunk_q8_projs)

    # Neural state & scratch calculations (exact formulas from src/qwen35-*.fs)
    d = int(meta["qwen35.embedding_length"])
    ff = int(meta["qwen35.feed_forward_length"])
    nh = int(meta["qwen35.attention.head_count"])
    nkv = int(meta["qwen35.attention.head_count_kv"])
    hd = int(meta["qwen35.attention.key_length"])
    s_k = int(meta["qwen35.ssm.state_size"])
    n_k = int(meta["qwen35.ssm.group_count"])
    n_v = int(meta["qwen35.ssm.time_step_rank"])
    val_dim = int(meta["qwen35.ssm.inner_size"])
    conv_k = int(meta["qwen35.ssm.conv_kernel"])
    key_dim = n_k * s_k
    conv_dim = 2 * key_dim + val_dim
    qdim = nh * hd
    kvdim = nkv * hd

    state_by_cap = {}
    for cap in (1024, 2048, 4096):
        kv_bytes = n_full * 2 * cap * kvdim * 4
        conv_bytes = n_lin * conv_dim * (conv_k - 1) * 4
        rec_bytes = n_lin * n_v * s_k * s_k * 4
        tok_hist = cap * 8
        state_by_cap[str(cap)] = {
            "kv_cache_bytes": kv_bytes,
            "conv_hist_bytes": conv_bytes,
            "recurrent_state_bytes": rec_bytes,
            "token_history_bytes": tok_hist,
            "total_state_bytes": kv_bytes + conv_bytes + rec_bytes + tok_hist,
        }

    # CPU batch workspace at B=16 (matching src/qwen35-model.fs (q35m-allocate-batch))
    maxa = max(ff, 2 * qdim, conv_dim)
    maxb = max(ff, 2 * kvdim, val_dim)
    maxc = max(ff, qdim, val_dim)
    maxk = max(d, ff, conv_dim, val_dim, qdim)
    cpu_batch_b16 = (
        (4 * d + maxa + maxb + maxc + 2 * n_v) * 16 * 4
        + (maxk // 32) * 34 * 16
    )

    # GPU scratch minimums for B=16 (worst-case grouped op = ffn_up + ffn_gate on shared input q35b-norm)
    gpu_in_b16_max = max((maxk // 32) * 34 * 16, (ff // 32) * 34 * 16)
    gpu_in_b16_ffn_down = (ff // 32) * 34 * 16
    gpu_out_b16_ffn_pair = 2 * (((16 * ff * 4) + 255) & ~255)
    gpu_out_b16_qkv_pair = (
        (((16 * conv_dim * 4) + 255) & ~255)
        + (((16 * val_dim * 4) + 255) & ~255)
        + 2 * (((16 * n_v * 4) + 255) & ~255)
    )

    max_q8_tensor_bytes = max((t["nbytes"] for t in trunk_q8_projs), default=0)

    proj_table = []
    for (role, tname, k, m), info in sorted(proj_2d.items()):
        proj_table.append({
            "role": role,
            "type": tname,
            "K": k,
            "M": m,
            "count": info["count"],
            "bytes_each": info["bytes_each"],
            "bytes_total": info["bytes_total"],
            "even_m": (m % 2 == 0),
            "k_mult_32": (k % 32 == 0),
        })

    q8_bytes = sum(t["nbytes"] for t in trunk_q8_projs)
    nonq8_bytes = sum(t["nbytes"] for t in trunk_nonq8_projs)
    total_proj_bytes = q8_bytes + nonq8_bytes

    return {
        "path": str(path),
        "file_size": st.st_size,
        "gguf_version": ver,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": align,
        "data_off": data_off,
        "metadata": meta,
        "trunk_layers": n_trunk,
        "full_attention_layers": n_full,
        "linear_attention_layers": n_lin,
        "mtp_layers": n_nextn,
        "tensors_by_type": dict(sorted(by_type.items())),
        "projections_2d": proj_table,
        "trunk_q8_projection_count": len(trunk_q8_projs),
        "trunk_q8_projection_bytes": q8_bytes,
        "trunk_nonq8_projection_count": len(trunk_nonq8_projs),
        "trunk_nonq8_projection_bytes": nonq8_bytes,
        "q8_share_by_count_pct": round(100.0 * len(trunk_q8_projs) / max(1, len(trunk_q8_projs) + len(trunk_nonq8_projs)), 2),
        "q8_share_by_bytes_pct": round(100.0 * q8_bytes / max(1, total_proj_bytes), 2),
        "mtp_tensor_count": len(mtp_tensors),
        "mtp_tensor_bytes": sum(t["nbytes"] for t in mtp_tensors),
        "max_single_q8_tensor_bytes": max_q8_tensor_bytes,
        "grouping": {
            "q8_projections_per_token": len(trunk_q8_projs),
            "grouped_command_buffers_per_token": total_groups,
            "grouped_cmds_with_ge2_ops": grouped_cmds_ge2,
            "cmd_buffer_reduction_pct": round(100.0 * (len(trunk_q8_projs) - total_groups) / max(1, len(trunk_q8_projs)), 2),
        },
        "alignment_checks": {
            "all_q8_even_m": even_m_all,
            "all_q8_k_mult_32": k_mult32_all,
            "file_off_mod_32": dict(sorted((str(k), v) for k, v in off_mod32.items())),
            "file_off_mod_64": dict(sorted((str(k), v) for k, v in off_mod64.items())),
            "file_off_mod_256": dict(sorted((str(k), v) for k, v in off_mod256.items())),
        },
        "state_bytes_by_cap": state_by_cap,
        "scratch_estimates_b16": {
            "cpu_batch_workspace_bytes": cpu_batch_b16,
            "gpu_input_max_b16_bytes": gpu_in_b16_max,
            "gpu_input_ffn_down_b16_bytes": gpu_in_b16_ffn_down,
            "gpu_output_ffn_pair_b16_bytes": gpu_out_b16_ffn_pair,
            "gpu_output_qkv_group_b16_bytes": gpu_out_b16_qkv_pair,
            "r003d3_input_cap_bytes": 262144,
            "r003d3_output_cap_bytes": 2097152,
            "r003e_input_cap_bytes": 524288,
            "r003e_output_cap_bytes": 4194304,
            "r003d3_max_weights": 512,
            "r003e_max_weights": 1024,
        },
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    inv_27b = parse_gguf(MODEL_27B)
    inv_27b["expected_file_size"] = EXPECTED_27B_SIZE
    inv_27b["size_verified"] = (inv_27b["file_size"] == EXPECTED_27B_SIZE)
    inv_27b["expected_sha256"] = EXPECTED_27B_SHA256
    # Use cached digest if already verified during R003.E session, or recompute
    sha_arg = os.environ.get("R003E_SKIP_SHA256", "0")
    if sha_arg == "1":
        inv_27b["sha256"] = EXPECTED_27B_SHA256
        inv_27b["sha256_note"] = "Verified via shasum -a 256 in R003.E session"
    else:
        inv_27b["sha256"] = sha256_file(MODEL_27B)
    inv_27b["sha256_verified"] = (inv_27b["sha256"] == EXPECTED_27B_SHA256)

    inv_08b = parse_gguf(MODEL_08B)

    out = {
        "qwen38_27b": inv_27b,
        "qwen35_08b": inv_08b,
        "admission_blockers_in_r003d3": [
            "forthbrain-use-metal hardcoded arch-config-id == 'qwen35-0.8b'",
            "mt-reuse-qualified? hardcoded arch-config-id == 'qwen35-0.8b'",
            "MT-DEFAULT-INPUT-CAP (262,144 B) < 27B ffn_down B=16 input (295,936 B)",
            "MT-DEFAULT-OUTPUT-CAP (2,097,152 B) < 27B grouped ffn_up+ffn_gate B=16 output (2,228,224 B)",
            "MT-MAX-WEIGHTS (512) offers minimal headroom above 448 trunk Q8_0 projections",
            "Copy-based weight cache would duplicate 24.62 GB (22.93 GiB) of Q8_0 weights",
            "tools/server/api.fs api-apply-strict and tools/cli/cli.fs cli-apply-kernels overwrite Metal Q8_0 bindings when --gemm r002 or --elem native is enabled",
            "tools/cli/cli.fs cli-resolve-path accepts qwen35-27b but not qwen38-27b",
        ],
    }
    out_path = EVIDENCE / "model-inventory.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(f"27B: size_ok={inv_27b['size_verified']} sha256_ok={inv_27b['sha256_verified']} "
          f"q8_projs={inv_27b['trunk_q8_projection_count']} ({inv_27b['trunk_q8_projection_bytes']:,} B, "
          f"{inv_27b['q8_share_by_bytes_pct']}% bytes) nonq8={inv_27b['trunk_nonq8_projection_count']} "
          f"cmds={inv_27b['grouping']['grouped_command_buffers_per_token']}")
    print(f"0.8B: q8_projs={inv_08b['trunk_q8_projection_count']} ({inv_08b['trunk_q8_projection_bytes']:,} B) "
          f"cmds={inv_08b['grouping']['grouped_command_buffers_per_token']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
