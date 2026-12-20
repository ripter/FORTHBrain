#!/usr/bin/env python3
"""Programmatic Qwen3.5-0.8B projection & synchronization dependency analyzer."""
from __future__ import annotations
import json
import os
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
MODEL = Path(os.environ.get(
    "FORTHBRAIN_QWEN35_08B",
    str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"),
))

TTYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 30: "BF16"}


def parse_gguf_tensors(path: Path) -> list[dict]:
    with path.open("rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"unexpected magic {magic!r}"

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int):
            if t in (0, 1, 7):
                f.read(1)
            elif t in (2, 3):
                f.read(2)
            elif t in (4, 5, 6):
                f.read(4)
            elif t in (10, 11, 12):
                f.read(8)
            elif t == 8:
                rstr()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    rval(et)
            else:
                raise ValueError(f"unsupported GGUF metadata type {t}")

        for _ in range(n_kv):
            rstr()
            rval(struct.unpack("<I", f.read(4))[0])

        tensors = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, _off = struct.unpack("<IQ", f.read(12))
            tensors.append({
                "name": name,
                "dims": dims,
                "type_id": ttype,
                "type": TTYPE_NAMES.get(ttype, str(ttype)),
            })
        return tensors


def analyze(model_path: Path) -> dict:
    tensors = parse_gguf_tensors(model_path)
    layers: dict[int, dict[str, dict]] = {}
    for t in tensors:
        if t["name"].startswith("blk."):
            parts = t["name"].split(".")
            blk = int(parts[1])
            suf = ".".join(parts[2:])
            layers.setdefault(blk, {})[suf] = t

    layer_rows = []
    totals = {
        "q8_projections": 0,
        "gpu_dispatches": 0,
        "sync_cmd_buffers": 0,
        "grouped_cmd_buffers": 0,
        "grouped_commits": 0,
        "grouped_sync_waits": 0,
        "multi_dispatch_groups": 0,
        "async_overlapped_groups": 0,
        "sync_single_barriers": 0,
        "sync_input_uploads": 0,
        "grouped_input_uploads": 0,
        "groups_qkv_3": 0,
        "groups_ffn_2": 0,
    }

    for blk in sorted(layers):
        d = layers[blk]
        kind = "full_attention" if "attn_q.weight" in d else "gated_deltanet"
        groups = []
        if kind == "full_attention":
            pre_names = ["attn_q.weight", "attn_k.weight", "attn_v.weight"]
            pre_q8 = [n for n in pre_names if d[n]["type"] == "Q8_0"]
            pre_cpu = [n for n in pre_names if d[n]["type"] != "Q8_0"]
            if len(pre_q8) >= 2:
                groups.append({
                    "stage": "attn_qkv",
                    "gpu_ops": pre_q8,
                    "cpu_overlap_ops": pre_cpu,
                    "shared_input": "q35-b-xnorm",
                    "classification": "multi_dispatch_group",
                    "wait_before": "per-head Q/K RMSNorm + RoPE + KV write",
                })
                totals["multi_dispatch_groups"] += 1
                totals["grouped_cmd_buffers"] += 1
                totals["grouped_input_uploads"] += 1
                if len(pre_q8) == 3:
                    totals["groups_qkv_3"] += 1
            elif len(pre_q8) == 1:
                groups.append({
                    "stage": "attn_v_async",
                    "gpu_ops": pre_q8,
                    "cpu_overlap_ops": ["attn_q (F16)", "Q/gate split", "Q RMSNorm", "attn_k (F16)", "K RMSNorm", "Q/K RoPE"],
                    "shared_input": "q35-b-xnorm",
                    "classification": "async_cpu_overlap",
                    "wait_before": "q35-write-kv",
                })
                totals["async_overlapped_groups"] += 1
                totals["grouped_cmd_buffers"] += 1
                totals["grouped_input_uploads"] += 1

            if d["attn_output.weight"]["type"] == "Q8_0":
                groups.append({
                    "stage": "attn_output",
                    "gpu_ops": ["attn_output.weight"],
                    "cpu_overlap_ops": [],
                    "shared_input": "q35-b-gated",
                    "classification": "sync_barrier",
                    "wait_before": "residual op-vec-add",
                })
                totals["sync_single_barriers"] += 1
                totals["grouped_cmd_buffers"] += 1
                totals["grouped_input_uploads"] += 1
        else:
            pre_names = ["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight"]
            pre_q8 = [n for n in pre_names if d[n]["type"] == "Q8_0"]
            pre_cpu = [n for n in pre_names if d[n]["type"] != "Q8_0"]
            if pre_q8:
                cpu_overlap = list(pre_cpu)
                if "ssm_beta.weight" in pre_cpu and "ssm_alpha.weight" in pre_cpu:
                    cpu_overlap.extend(["q35r-sigmoid", "q35r-gate"])
                cls = "multi_dispatch_group" if len(pre_q8) >= 2 else "async_cpu_overlap"
                groups.append({
                    "stage": "gdn_pre_proj",
                    "gpu_ops": pre_q8,
                    "cpu_overlap_ops": cpu_overlap,
                    "shared_input": "q35r-b-xnorm",
                    "classification": cls,
                    "wait_before": "q35r-conv-step",
                })
                if len(pre_q8) >= 2:
                    totals["multi_dispatch_groups"] += 1
                else:
                    totals["async_overlapped_groups"] += 1
                totals["grouped_cmd_buffers"] += 1
                totals["grouped_input_uploads"] += 1

            if d["ssm_out.weight"]["type"] == "Q8_0":
                groups.append({
                    "stage": "ssm_out",
                    "gpu_ops": ["ssm_out.weight"],
                    "cpu_overlap_ops": [],
                    "shared_input": "q35r-b-gated",
                    "classification": "sync_barrier",
                    "wait_before": "residual op-vec-add",
                })
                totals["sync_single_barriers"] += 1
                totals["grouped_cmd_buffers"] += 1
                totals["grouped_input_uploads"] += 1

        ffn_pre = [n for n in ("ffn_up.weight", "ffn_gate.weight") if d[n]["type"] == "Q8_0"]
        if len(ffn_pre) >= 2:
            groups.append({
                "stage": "ffn_up_gate",
                "gpu_ops": ffn_pre,
                "cpu_overlap_ops": [],
                "shared_input": "post_attention_norm",
                "classification": "multi_dispatch_group",
                "wait_before": "op-silu-mul",
            })
            totals["multi_dispatch_groups"] += 1
            totals["groups_ffn_2"] += 1
            totals["grouped_cmd_buffers"] += 1
            totals["grouped_input_uploads"] += 1
        elif len(ffn_pre) == 1:
            groups.append({
                "stage": "ffn_single",
                "gpu_ops": ffn_pre,
                "cpu_overlap_ops": [],
                "shared_input": "post_attention_norm",
                "classification": "sync_barrier",
                "wait_before": "op-silu-mul",
            })
            totals["sync_single_barriers"] += 1
            totals["grouped_cmd_buffers"] += 1
            totals["grouped_input_uploads"] += 1

        if d["ffn_down.weight"]["type"] == "Q8_0":
            groups.append({
                "stage": "ffn_down",
                "gpu_ops": ["ffn_down.weight"],
                "cpu_overlap_ops": [],
                "shared_input": "swiglu",
                "classification": "sync_barrier",
                "wait_before": "residual op-vec-add",
            })
            totals["sync_single_barriers"] += 1
            totals["grouped_cmd_buffers"] += 1
            totals["grouped_input_uploads"] += 1

        q8_in_layer = sum(len(g["gpu_ops"]) for g in groups)
        totals["q8_projections"] += q8_in_layer
        totals["gpu_dispatches"] += q8_in_layer
        totals["sync_cmd_buffers"] += q8_in_layer
        totals["sync_input_uploads"] += q8_in_layer

        layer_rows.append({
            "layer": blk,
            "kind": kind,
            "q8_projections": q8_in_layer,
            "grouped_cmd_buffers": len(groups),
            "groups": groups,
        })

    totals["grouped_commits"] = totals["grouped_cmd_buffers"]
    totals["grouped_sync_waits"] = totals["grouped_cmd_buffers"]

    # Archived 17-token prompt + 1 committed decode = 18 forward passes
    fwds_18 = 18
    return {
        "model": str(model_path),
        "total_layers": len(layers),
        "total_tensors": len(tensors),
        "per_forward_pass": totals,
        "savings_per_forward_pass": {
            "cmd_buffers_eliminated": totals["sync_cmd_buffers"] - totals["grouped_cmd_buffers"],
            "cmd_buffer_reduction_pct": round(
                100.0 * (totals["sync_cmd_buffers"] - totals["grouped_cmd_buffers"]) / totals["sync_cmd_buffers"], 2
            ),
            "input_uploads_eliminated": totals["sync_input_uploads"] - totals["grouped_input_uploads"],
        },
        "projected_18_forward_passes": {
            "mathematical_projections": totals["q8_projections"] * fwds_18,
            "gpu_dispatches": totals["gpu_dispatches"] * fwds_18,
            "sync_cmd_buffers": totals["sync_cmd_buffers"] * fwds_18,
            "grouped_cmd_buffers": totals["grouped_cmd_buffers"] * fwds_18,
            "sync_waits_eliminated": (totals["sync_cmd_buffers"] - totals["grouped_cmd_buffers"]) * fwds_18,
            "overlapped_groups": totals["async_overlapped_groups"] * fwds_18,
        },
        "layers": layer_rows,
    }


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    result = analyze(MODEL)
    out_path = EVIDENCE / "dependency-inventory.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    p = result["per_forward_pass"]
    s = result["savings_per_forward_pass"]
    print(f"Model: {result['model']} ({result['total_layers']} layers, {result['total_tensors']} tensors)")
    print(f"Per forward pass: {p['q8_projections']} Q8_0 projections, {p['gpu_dispatches']} dispatches")
    print(f"  Sync baseline : {p['sync_cmd_buffers']} cmd buffers / commits / blocking waits / input uploads")
    print(f"  Grouped       : {p['grouped_cmd_buffers']} cmd buffers / commits / blocking waits / input uploads")
    print(f"  Eliminated    : {s['cmd_buffers_eliminated']} ({s['cmd_buffer_reduction_pct']}%)")
    print(f"  Breakdown     : {p['multi_dispatch_groups']} multi-dispatch ({p['groups_qkv_3']}x QKV-3, {p['groups_ffn_2']}x FFN-2), "
          f"{p['async_overlapped_groups']} async-overlapped, {p['sync_single_barriers']} sync barriers")
    print(f"18 forwards (17-tok prompt + 1 decode): {result['projected_18_forward_passes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
