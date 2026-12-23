#!/usr/bin/env python3
"""R003.G.1 — Practical GPU streaming bandwidth and logical traffic analysis.

Measures practical device streaming read/copy/write throughput with diagnostic
kernels, then computes logical weight/state/KV/activation bytes per token and
per prefill chunk from the GGUF inventory and isolated production-kernel
timings. Logical byte counts are explicitly not hardware-measured DRAM traffic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
sys.path.insert(0, str(EXP / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from metal_ctypes import MetalContext, pack_u32s, pack_u64s  # noqa: E402
from gguf_ref import parse_gguf_independent  # noqa: E402

MODEL_27B = Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
MODEL_08B = Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
STREAM_SHADER = EXP / "metal/r003g1-bandwidth-kernels.metal"


def tensor_stats(model_path: Path, trunk_only=True):
    info = parse_gguf_independent(model_path)
    used = []
    for t in info.tensors:
        if trunk_only:
            if t.name.startswith("blk."):
                # 27B block 64 is trailing MTP; 0.8B has blocks 0..23 only
                if not t.name.startswith("blk.64."):
                    used.append(t)
            elif t.name in ("output.weight", "output_norm.weight", "token_embd.weight"):
                used.append(t)
        else:
            used.append(t)
    q8 = sum(t.nbytes for t in used if t.type_name == "q8_0" and t.name != "token_embd.weight")
    bf16 = sum(t.nbytes for t in used if t.type_name in ("bf16", "f16"))
    f32 = sum(t.nbytes for t in used if t.type_name == "f32")
    # distinguish weight vs f32 vectors
    q8_by_name = {}
    for t in used:
        if t.name.startswith("blk.") and t.name != "token_embd.weight":
            suffix = t.name.split(".", 2)[2]
            q8_by_name.setdefault(t.type_name, {})
            q8_by_name[t.type_name][suffix] = q8_by_name[t.type_name].get(suffix, 0) + t.nbytes
    return {
        "file_size": info.file_size,
        "n_tensors": info.n_tensors,
        "trunk_q8_weight_bytes": q8,
        "trunk_bf16_weight_bytes": bf16,
        "trunk_weight_bytes_total": q8 + bf16,
        "trunk_f32_bytes": f32,
        "trunk_tensors": len(used),
        "by_type_and_suffix": q8_by_name,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EV / "bandwidth-analysis.json"))
    args = ap.parse_args()
    EV.mkdir(parents=True, exist_ok=True)
    ctx = MetalContext()
    lib = ctx.library_from_file(STREAM_SHADER)
    nbytes = 1024 * 1024 * 1024  # 1 GiB
    n4 = nbytes // 16
    b1 = ctx.buffer(nbytes)
    b2 = ctx.buffer(nbytes)
    out = ctx.buffer(64)
    devices = {}
    # read
    p_read = ctx.pipeline(lib, "diag_stream_read")
    for reps in (1, 4):
        params = pack_u32s(n4, reps)
        r = ctx.bench(p_read, [(b1.handle, 0), (out.handle, 0)], params,
                      (4096 * 128, 1, 1), (128, 1, 1), warmup=1, reps=7)
        devices[f"read_reps{reps}"] = {
            "gpu_ms_median": r["gpu_ms_median"],
            "bytes_per_dispatch": nbytes * reps,
            "logical_gb_s": (nbytes * reps / 1e9) / (r["gpu_ms_median"] / 1000.0),
            "note": "logical read bytes (no writes except discarded guard); not hardware DRAM counters",
        }
    # copy
    p_copy = ctx.pipeline(lib, "diag_stream_copy")
    r = ctx.bench(p_copy, [(b1.handle, 0), (b2.handle, 0)], pack_u32s(n4),
                  (4096 * 128, 1, 1), (128, 1, 1), warmup=1, reps=7)
    devices["copy_1GiB"] = {
        "gpu_ms_median": r["gpu_ms_median"],
        "bytes_per_dispatch": 2 * nbytes,
        "logical_gb_s": (2 * nbytes / 1e9) / (r["gpu_ms_median"] / 1000.0),
        "note": "logical read+write bytes; not hardware DRAM counters",
    }
    # write
    p_write = ctx.pipeline(lib, "diag_stream_write")
    r = ctx.bench(p_write, [(b2.handle, 0)], pack_u32s(n4),
                  (4096 * 128, 1, 1), (128, 1, 1), warmup=1, reps=7)
    devices["write_1GiB"] = {
        "gpu_ms_median": r["gpu_ms_median"],
        "bytes_per_dispatch": nbytes,
        "logical_gb_s": (nbytes / 1e9) / (r["gpu_ms_median"] / 1000.0),
        "note": "logical write bytes; not hardware DRAM counters",
    }
    ctx.close()

    stats27 = tensor_stats(MODEL_27B, trunk_only=True)
    stats08 = tensor_stats(MODEL_08B, trunk_only=True)

    # Logical traffic per 27B decode token at context L.
    # Weights are read once per decode token (except token_embd row lookup ~d*bytes).
    weight_bytes = stats27["trunk_q8_weight_bytes"] + stats27["trunk_bf16_weight_bytes"]
    # Exclude token_embd already excluded for q8; bf16 includes output.weight + q/k/v.
    # Recurrent persistent state traffic per token (48 linear layers):
    rec_state_layer = 48 * 128 * 128 * 4  # n_v*sk*sk*4 = 3 MiB
    conv_hist_layer = 3 * 10240 * 4
    recurrent_state_bytes_per_token = 48 * (2 * rec_state_layer + 2 * conv_hist_layer + conv_hist_layer)  # R/W + commit copy
    # KV traffic per token for 16 full layers at context L;
    # production scores/vsum logical reads are per Q head (6x GQA read amplification).
    def kv_traffic(L: int) -> dict:
        nh, nkv, hd = 24, 4, 256
        kvdim = nkv * hd
        qdim = nh * hd
        per_layer_scores_k = L * nh * hd * 4
        per_layer_vsum_v = L * nh * hd * 4
        per_layer_prob = L * nh * 4 * 2 + L * nh * 8 + L * nh * 8  # scores/probs/exp intermediates
        per_layer_kv_write = 2 * kvdim * 4
        layers = 16
        unique_kv_cache = L * kvdim * 4 * 2
        return {
            "L": L,
            "unique_kv_bytes_all_layers": layers * unique_kv_cache,
            "scores_k_read_logical_bytes": layers * per_layer_scores_k,
            "vsum_v_read_logical_bytes": layers * per_layer_vsum_v,
            "attention_prob_intermediate_logical_bytes": layers * per_layer_prob,
            "kv_write_bytes": layers * per_layer_kv_write,
            "kv_plus_attention_traffic_logical_bytes": layers * (per_layer_scores_k + per_layer_vsum_v + per_layer_prob + per_layer_kv_write),
        }

    # From isolated timings, compute achieved bandwidth for major ops later if available.
    iso_path = EV / "isolated-kernels.json"
    iso_summary = {}
    if iso_path.exists():
        iso = json.loads(iso_path.read_text())
        rows = iso.get("rows", [])
        # Q8 decode weighted bandwidth by tensor family; sum real measured per-family
        def find(cat, name):
            for r in rows:
                if r["category"] == cat and r["name"] == name:
                    return r
            return None
        # Total Q8 decode logical bytes and estimated time from isolated per-shape kernels counts:
        # 48 linear layers: qkv,gate,beta,alpha,out,up,gate,down = counts per layer;
        # 16 full layers: output,up,gate,down; output.weight BF16 separate, q/k/v BF16.
        q8_counts = {
            "linear_attn_qkv": 48, "linear_attn_gate": 48, "linear_ssm_beta": 48,
            "linear_ssm_alpha": 48, "linear_ssm_out": 48, "linear_ffn_up": 48,
            "linear_ffn_gate": 48, "linear_ffn_down": 48,
            "full_attn_output": 16,
        }
        total_q8_bytes = 0
        total_q8_gpu_ms = 0.0
        per_op = {}
        for label, cnt in q8_counts.items():
            r = find("projection_q8_gemv", f"{label}_B1")
            if r:
                total_q8_bytes += r["weight_bytes"] * cnt
                total_q8_gpu_ms += r["gpu_ms_median"] * cnt
                per_op[label] = {"count": cnt, "weight_bytes_each": r["weight_bytes"],
                                 "gpu_ms_each": r["gpu_ms_median"],
                                 "logical_gb_s": r["logical_gb_s"]}
        # full ffns are same shapes as linear ffns; counted above? linear counts 48 includes
        # only linear layers 48; but full layers also have ffn up/gate/down 16 each.
        for label, base in (("linear_ffn_up", "linear_ffn_up"), ("linear_ffn_gate", "linear_ffn_gate"),
                            ("linear_ffn_down", "linear_ffn_down")):
            r = find("projection_q8_gemv", f"{base}_B1")
            if r:
                total_q8_bytes += r["weight_bytes"] * 16
                total_q8_gpu_ms += r["gpu_ms_median"] * 16
        # wait: counts in loop + extra 16 double count for linear up/gate/down? Q8 counts
        # already 48 linear ffn; full layers 16 add same shapes. Correct total = 64 ffn each.
        # total_q8_bytes above used 48*3 + 16*3 =64 per each ffn; yes valid.
        bf16_counts = {"full_attn_q": 16, "full_attn_k": 16, "full_attn_v": 16, "output_logits": 1}
        total_bf16_bytes = 0
        total_bf16_gpu_ms = 0.0
        bf16_per_op = {}
        for label, cnt in bf16_counts.items():
            r = find("projection_bf16_gemv", f"{label}_B1")
            if r:
                total_bf16_bytes += r["weight_bytes"] * cnt
                total_bf16_gpu_ms += r["gpu_ms_median"] * cnt
                bf16_per_op[label] = {"count": cnt, "weight_bytes_each": r["weight_bytes"],
                                      "gpu_ms_each": r["gpu_ms_median"],
                                      "logical_gb_s": r["logical_gb_s"]}
        iso_summary = {
            "q8_decode_logical_weight_bytes": total_q8_bytes,
            "q8_decode_isolated_gpu_ms": total_q8_gpu_ms,
            "q8_decode_logical_gb_s": (total_q8_bytes / 1e9) / (total_q8_gpu_ms / 1000.0) if total_q8_gpu_ms else None,
            "q8_per_family": per_op,
            "bf16_decode_logical_weight_bytes": total_bf16_bytes,
            "bf16_decode_isolated_gpu_ms": total_bf16_gpu_ms,
            "bf16_decode_logical_gb_s": (total_bf16_bytes / 1e9) / (total_bf16_gpu_ms / 1000.0) if total_bf16_gpu_ms else None,
            "bf16_per_family": bf16_per_op,
        }

    # Bandwidth ceilings (explicit assumptions).
    # Decode consumes active Q8+BF16 weights, plus at least logical state/KV traffic.
    ceilings = {}
    for label, bw in (("practical_stream_read_1GiB", devices["read_reps1"]["logical_gb_s"]),
                      ("measured_q8_decode_projection_effective", iso_summary.get("q8_decode_logical_gb_s") or 0.0),
                      ("conservative_300GBs", 300.0)):
        if bw <= 0:
            continue
        weight_ms = (weight_bytes / 1e9) / bw * 1000.0
        ceilings[label] = {
            "assumed_bandwidth_gbs": bw,
            "active_weight_bytes": weight_bytes,
            "weight_only_time_ms": weight_ms,
            "weight_only_ceiling_tok_s": 1000.0 / weight_ms if weight_ms else None,
            "note": "weight-streaming lower-bound estimate only (excludes state/KV/activation traffic, dispatch/barrier overhead, compute-bound kernels); not an achievable benchmark",
        }

    doc = {
        "description": "Practical device streaming throughput and logical tensor traffic analysis",
        "device_stream_measurements": devices,
        "model_inventory": {"27b": stats27, "08b": stats08},
        "decode_27b_logical_traffic": {
            "active_weight_bytes_per_token": weight_bytes,
            "q8_weight_bytes": stats27["trunk_q8_weight_bytes"],
            "bf16_weight_bytes": stats27["trunk_bf16_weight_bytes"],
            "recurrent_state_plus_conv_logical_bytes_per_token": recurrent_state_bytes_per_token,
            "kv_traffic_at_contexts": {str(L): kv_traffic(L) for L in (55, 166, 547, 1352)},
            "note": "All values are logical tensor bytes (bytes named in memory accesses), not hardware-measured DRAM traffic; caches may serve repeated reads.",
        },
        "isolated_projection_effective_bandwidth": iso_summary,
        "bandwidth_ceiling_estimates": ceilings,
    }
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {args.out}")
    print("device read", devices["read_reps1"]["logical_gb_s"], "copy", devices["copy_1GiB"]["logical_gb_s"],
          "write", devices["write_1GiB"]["logical_gb_s"])
    print("27B active weights", weight_bytes, "Q8", stats27["trunk_q8_weight_bytes"],
          "BF16", stats27["trunk_bf16_weight_bytes"], "iso Q8 GB/s", iso_summary.get("q8_decode_logical_gb_s"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
