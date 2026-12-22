#!/usr/bin/env python3
"""R003.F.4B Milestone 1 — Residual, Normalization, and Layer-Connection Inventory.

Reads the GGUF tensor directories of Qwen3.5-0.8B-UD-Q8_K_XL.gguf and
Qwen3.8-27B-UD-Q8_K_XL.gguf read-only (never loads weight payloads) and computes:
  1. Complete per-layer residual and normalization operation inventory.
  2. Exact per-layer projection dtype map (Q8_0, BF16, F16, F32).
  3. Exact before (R003.F.3B graph=0, R003.F.4A graph=1) vs after (R003.F.4B)
     blocking-wait and transfer-traffic predictions for every mode and batch size.

Produces `experiments/r003f4b-metal-residual-rmsnorm/evidence/operation-inventory.json`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
sys.path.insert(0, str(ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # type: ignore

MODELS = {
    "qwen35_08b": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
    "qwen38_27b": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
}


def q8_row_bytes(k: int) -> int:
    return ((k + 31) // 32) * 34


def analyze_model(key: str, path: Path) -> dict[str, Any]:
    g = parse_gguf_independent(path)
    kv = g.kv

    def mval(name: str, default: Any = None) -> Any:
        return kv[name][1] if name in kv else default

    block_count = int(mval("qwen35.block_count"))
    nextn = int(mval("qwen35.nextn_predict_layers", 0))
    n_trunk = block_count - nextn
    full_interval = int(mval("qwen35.full_attention_interval"))
    d_model = int(mval("qwen35.embedding_length"))
    d_ff = int(mval("qwen35.feed_forward_length"))
    n_head = int(mval("qwen35.attention.head_count"))
    n_kv = int(mval("qwen35.attention.head_count_kv"))
    hd = int(mval("qwen35.attention.key_length"))
    n_rot = int(mval("qwen35.rope.dimension_count"))
    eps = float(mval("qwen35.attention.layer_norm_rms_epsilon"))
    s_k = int(mval("qwen35.ssm.state_size"))
    n_k = int(mval("qwen35.ssm.group_count"))
    n_v = int(mval("qwen35.ssm.time_step_rank"))
    conv_k = int(mval("qwen35.ssm.conv_kernel"))
    q_dim = n_head * hd
    kv_dim = n_kv * hd
    key_dim = s_k * n_k
    value_dim = s_k * n_v
    conv_dim = 2 * key_dim + value_dim

    tensors = {t.name: t for t in g.tensors}
    out_name = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    vocab = int(tensors[out_name].dims[1])

    def ttype(name: str) -> str:
        t = tensors.get(name)
        return t.type_name if t else "missing"

    def tdims(name: str) -> list[int]:
        t = tensors.get(name)
        return list(t.dims) if t else []

    layers: list[dict[str, Any]] = []
    for b in range(n_trunk):
        is_full = ((b + 1) % full_interval == 0)
        entry: dict[str, Any] = {
            "blk": b,
            "kind": "full" if is_full else "linear",
            "attn_norm": ttype(f"blk.{b}.attn_norm.weight"),
            "post_attention_norm": ttype(f"blk.{b}.post_attention_norm.weight"),
            "ffn_up": ttype(f"blk.{b}.ffn_up.weight"),
            "ffn_gate": ttype(f"blk.{b}.ffn_gate.weight"),
            "ffn_down": ttype(f"blk.{b}.ffn_down.weight"),
            "ffn_all_q8": (
                ttype(f"blk.{b}.ffn_up.weight") == "q8_0"
                and ttype(f"blk.{b}.ffn_gate.weight") == "q8_0"
                and ttype(f"blk.{b}.ffn_down.weight") == "q8_0"
            ),
        }
        if is_full:
            entry["pre_projs"] = {
                "attn_q": ttype(f"blk.{b}.attn_q.weight"),
                "attn_k": ttype(f"blk.{b}.attn_k.weight"),
                "attn_v": ttype(f"blk.{b}.attn_v.weight"),
            }
            entry["out_proj"] = ttype(f"blk.{b}.attn_output.weight")
            entry["extra_norms"] = {
                "attn_q_norm": ttype(f"blk.{b}.attn_q_norm.weight"),
                "attn_k_norm": ttype(f"blk.{b}.attn_k_norm.weight"),
            }
        else:
            entry["pre_projs"] = {
                "attn_qkv": ttype(f"blk.{b}.attn_qkv.weight"),
                "attn_gate": ttype(f"blk.{b}.attn_gate.weight"),
                "ssm_beta": ttype(f"blk.{b}.ssm_beta.weight"),
                "ssm_alpha": ttype(f"blk.{b}.ssm_alpha.weight"),
            }
            entry["out_proj"] = ttype(f"blk.{b}.ssm_out.weight")
            entry["extra_norms"] = {
                "ssm_norm": ttype(f"blk.{b}.ssm_norm.weight"),
            }
        layers.append(entry)

    def uses_gpu_bf16(bf16_mode: str, M: int, B: int) -> bool:
        if bf16_mode == "off":
            return False
        if bf16_mode == "strict":
            return True
        if bf16_mode == "auto":
            return (M >= 65536) or (M >= 8192 and B >= 16)
        if bf16_mode == "output":
            return M >= 65536
        if bf16_mode == "qkv":
            return M < 65536
        return False

    def simulate_waits(bf16_mode: str, B: int = 1, include_logits: bool = True) -> dict[str, Any]:
        """Exact state-machine wait count for R003.F.3B (g0), R003.F.4A (g1), and R003.F.4B (g2)."""
        # g0 (grouped, no exec graph) and g1 (FFN chain)
        g0_waits = 0
        g1_waits = 0
        # g2 (R003.F.4B): track whether a command buffer is currently open at the end of a layer's FFN
        # with GPU-resident residual stream x_{l+1}.
        g2_waits = 0
        g2_open_from_prev_ffn = False  # True if cmd buffer is still open carrying GPU-resident x_l!
        g2_intra_merged = 0   # out_proj + res1 + post_norm + FFN fused (saves 1 wait)
        g2_inter_merged = 0   # prev FFN + res2 + next attn_norm + next pre_proj fused (saves 1 wait)
        g2_final_merged = 0   # last FFN + res2 + output_norm + output.weight fused (saves 1 wait)
        g2_ffn_res2_only = 0  # FFN + res2 fused without subsequent GPU pre-proj (no extra wait saved, avoids download/upload)

        for b, L in enumerate(layers):
            is_full = (L["kind"] == "full")
            pre = L["pre_projs"]
            # Count GPU pre-projections in this layer
            if is_full:
                q_gpu = (pre["attn_q"] == "q8_0") or (pre["attn_q"] == "bf16" and uses_gpu_bf16(bf16_mode, 2 * q_dim, B))
                k_gpu = (pre["attn_k"] == "q8_0") or (pre["attn_k"] == "bf16" and uses_gpu_bf16(bf16_mode, kv_dim, B))
                v_gpu = (pre["attn_v"] == "q8_0") or (pre["attn_v"] == "bf16" and uses_gpu_bf16(bf16_mode, kv_dim, B))
                pre_gpu_cnt = int(q_gpu) + int(k_gpu) + int(v_gpu)
                # In g0/g1, full-block QKV grouping depends on qt/kt being Q8 or (BF16 and strict/qkv)
                grp_cond = (
                    pre["attn_q"] == "q8_0" or (pre["attn_q"] == "bf16" and bf16_mode in ("strict", "qkv"))
                    or pre["attn_k"] == "q8_0" or (pre["attn_k"] == "bf16" and bf16_mode in ("strict", "qkv"))
                )
                if pre_gpu_cnt == 0:
                    pre_waits_g0 = 0
                elif grp_cond:
                    pre_waits_g0 = 1
                else:
                    # e.g. 0.8B blk 3/15/23 (V is Q8_0, Q/K are F16) or 27B auto B>=16 (Q is BF16 GPU, K/V CPU)
                    pre_waits_g0 = pre_gpu_cnt
                # In R003.F.4B: can ANY GPU pre-proj of this layer fuse directly onto open cmd buf?
                # Yes! If pre_gpu_cnt > 0, all GPU pre-projs (whether Q8_0 or BF16) can be encoded
                # directly after GPU attn_norm in the SAME open command buffer!
                # Even if some pre-projs are CPU (e.g. 0.8B Q/K F16 + V Q8_0, or 27B auto B>=16 Q BF16 + K/V CPU),
                # we also download xnorm for the CPU projs at the single wait!
                pre_can_fuse_gpu = (pre_gpu_cnt > 0)
            else:
                q8_pre_cnt = sum(1 for dt in pre.values() if dt == "q8_0")
                pre_waits_g0 = 1 if q8_pre_cnt > 0 else 0
                pre_can_fuse_gpu = (q8_pre_cnt > 0)

            out_is_q8 = (L["out_proj"] == "q8_0")
            ffn_is_q8 = L["ffn_all_q8"]
            ug_q8_cnt = int(L["ffn_up"] == "q8_0") + int(L["ffn_gate"] == "q8_0")
            dn_q8 = (L["ffn_down"] == "q8_0")

            # --- g0 / g1 accounting ---
            g0_waits += pre_waits_g0
            g1_waits += pre_waits_g0
            if out_is_q8:
                g0_waits += 1
                g1_waits += 1
            if ffn_is_q8:
                g0_waits += 2
                g1_waits += 1
            else:
                if ug_q8_cnt > 0:
                    g0_waits += 1
                    g1_waits += 1
                if dn_q8:
                    g0_waits += 1
                    g1_waits += 1

            # --- g2 (R003.F.4B) accounting ---
            # Step 1: Layer entry (attn_norm + pre-projections)
            if g2_open_from_prev_ffn:
                if pre_can_fuse_gpu:
                    # Prev FFN + res2 + this attn_norm + this pre_proj -> ONE wait!
                    g2_waits += 1
                    g2_inter_merged += 1
                else:
                    # No GPU pre-proj in this layer (e.g. 27B full block in auto B=1):
                    # Prev FFN + res2 + this attn_norm -> ONE wait (download xnorm for CPU QKV, keep x GPU-resident!)
                    g2_waits += 1
                    g2_ffn_res2_only += 1
                g2_open_from_prev_ffn = False
            else:
                # Fresh command buffer at blk 0 (or after an F16 FFN layer on 0.8B)
                if pre_can_fuse_gpu:
                    # Upload x -> GPU attn_norm -> GPU pre_proj -> ONE wait!
                    g2_waits += 1
                else:
                    # Entire pre-attn is CPU (0 GPU waits)
                    pass

            # Step 2: CPU attention / DeltaNet executes here!
            # Step 3: Post-attention projection + res1 + post_norm + FFN + res2
            if out_is_q8 and ffn_is_q8:
                # Fused intra-block chain:
                #   quant(gated) -> out_proj -> res1 -> post_norm -> quant(post) -> (up,gate) -> silu -> quant -> down -> res2
                # Leave command buffer OPEN for next layer's attn_norm + pre_proj (or final output_norm + output.weight)!
                g2_intra_merged += 1
                g2_open_from_prev_ffn = True
            elif ffn_is_q8:
                # out_proj ran on CPU (e.g. F16 on 0.8B): upload res -> post_norm -> FFN -> res2, leave OPEN!
                g2_open_from_prev_ffn = True
            else:
                # FFN is F16 (CPU) on 0.8B (blocks 1,2,3,15,23):
                if out_is_q8:
                    # out_proj on GPU (+ optional res1 + post_norm on GPU) -> wait for CPU F16 FFN
                    g2_waits += 1
                if ug_q8_cnt > 0:
                    g2_waits += 1
                if dn_q8:
                    g2_waits += 1
                g2_open_from_prev_ffn = False

        # Final head: output_norm + output.weight (when logits requested)
        out_dt = ttype(out_name)
        out_head_gpu = (
            (out_dt == "q8_0")
            or (out_dt == "bf16" and uses_gpu_bf16(bf16_mode, vocab, 1))
        )
        if include_logits:
            if out_head_gpu:
                g0_waits += 1
                g1_waits += 1
            if g2_open_from_prev_ffn:
                if out_head_gpu:
                    # Last FFN + res2 + output_norm + output.weight -> ONE wait!
                    g2_waits += 1
                    g2_final_merged += 1
                else:
                    # Last FFN + res2 + output_norm -> ONE wait (download x_norm for CPU output.weight)
                    g2_waits += 1
                    g2_ffn_res2_only += 1
                g2_open_from_prev_ffn = False
            else:
                if out_head_gpu:
                    g2_waits += 1
        else:
            # Non-final prefill chunk (no logits): must close open cmd buffer at end of chunk!
            if g2_open_from_prev_ffn:
                g2_waits += 1
                g2_open_from_prev_ffn = False

        return {
            "bf16_mode": bf16_mode,
            "B": B,
            "include_logits": include_logits,
            "g0_waits": g0_waits,
            "g1_waits": g1_waits,
            "g2_waits": g2_waits,
            "saved_vs_g1": g1_waits - g2_waits,
            "saved_vs_g0": g0_waits - g2_waits,
            "pct_reduction_vs_g1": round(100.0 * (g1_waits - g2_waits) / g1_waits, 2) if g1_waits else 0.0,
            "pct_reduction_vs_g0": round(100.0 * (g0_waits - g2_waits) / g0_waits, 2) if g0_waits else 0.0,
            "g2_intra_merged": g2_intra_merged,
            "g2_inter_merged": g2_inter_merged,
            "g2_final_merged": g2_final_merged,
            "g2_ffn_res2_only": g2_ffn_res2_only,
        }

    # Summarize all residual & norm operations
    n_full = sum(1 for L in layers if L["kind"] == "full")
    n_lin = sum(1 for L in layers if L["kind"] == "linear")

    residual_and_norm_ops = [
        {
            "category": "initial_input_norm",
            "name": "blk.<l>.attn_norm",
            "weight_tensor": "blk.<l>.attn_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[B, {d_model}]",
            "cpu_binding": "op-rmsnorm (rms-norm-f32 / rms-norm-f32-forth-neon)",
            "contract": "binary64 left-to-right sum(x^2), inv_rms=1/sqrt(sum/n+eps), y[i]=(float)((x[i]*inv_rms)*w[i])",
            "eps": eps,
            "in_place": False,
            "aliasing": "inp must remain intact for post-attention residual add",
            "freq_per_token": n_trunk,
            "gpu_resident_r003f4b": True,
            "note": "Chains onto previous block's res2 and feeds block's GPU pre-projections (or downloads xnorm for CPU QKV).",
        },
        {
            "category": "attention_q_norm",
            "name": "blk.<l>.attn_q_norm",
            "weight_tensor": "blk.<l>.attn_q_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[{n_head} heads x {hd}] per token",
            "cpu_binding": "op-rmsnorm (per-head loop)",
            "contract": "binary64 left-to-right RMSNorm",
            "eps": eps,
            "in_place": True,
            "aliasing": "in-place on q35-b-q[h]",
            "freq_per_token": n_full * n_head,
            "gpu_resident_r003f4b": False,
            "note": "Surrounded by CPU Q/gate split and CPU NEOX RoPE + KV/GQA; offloading saves 0 waits.",
        },
        {
            "category": "attention_k_norm",
            "name": "blk.<l>.attn_k_norm",
            "weight_tensor": "blk.<l>.attn_k_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[{n_kv} heads x {hd}] per token",
            "cpu_binding": "op-rmsnorm (per-head loop)",
            "contract": "binary64 left-to-right RMSNorm",
            "eps": eps,
            "in_place": True,
            "aliasing": "in-place on q35-b-k[h]",
            "freq_per_token": n_full * n_kv,
            "gpu_resident_r003f4b": False,
            "note": "Surrounded by CPU K unpack and CPU NEOX RoPE + KV/GQA; offloading saves 0 waits.",
        },
        {
            "category": "arch_variant_deltanet_l2",
            "name": "q35r-l2 (Q/K L2 normalization)",
            "weight_tensor": None,
            "weight_format": "none",
            "dimensions": f"[2 x {n_k} heads x {s_k}] per token",
            "cpu_binding": "op-ssm-l2 (ssm-l2-f32 / ssm-l2-f32-forth-neon)",
            "contract": "binary64 x / sqrt(sum(x^2) + eps) (no /n, no weight)",
            "eps": eps,
            "in_place": True,
            "aliasing": "in-place on q35r-b-q[h] and q35r-b-k[h]",
            "freq_per_token": n_lin * n_k * 2,
            "gpu_resident_r003f4b": False,
            "note": "Surrounded by CPU conv1d and CPU DeltaNet recurrence; out of scope for R003.F.4B.",
        },
        {
            "category": "arch_variant_deltanet_ssm_norm",
            "name": "blk.<l>.ssm_norm",
            "weight_tensor": "blk.<l>.ssm_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[{n_v} heads x {s_k}] per token",
            "cpu_binding": "op-rmsnorm (per-head loop in q35r-gate-out)",
            "contract": "binary64 left-to-right RMSNorm",
            "eps": eps,
            "in_place": False,
            "aliasing": "reads q35r-b-attn[h], writes q35r-b-swiglu[h] (staging for op-silu-mul)",
            "freq_per_token": n_lin * n_v,
            "gpu_resident_r003f4b": False,
            "note": "Immediately follows CPU DeltaNet; offloading saves 0 sync waits (retained with CPU DeltaNet for R003.F.4C).",
        },
        {
            "category": "residual_post_attn",
            "name": "residual_add_1 (inp + attn_output / ssm_out)",
            "weight_tensor": None,
            "weight_format": "none",
            "dimensions": f"[B, {d_model}]",
            "cpu_binding": "op-vec-add (vec-add-f32 / vec-add-f32-forth-neon / pool-vec-add)",
            "contract": "dst[i] = (float)((double)a[i] + (double)b[i])",
            "eps": None,
            "in_place": False,
            "aliasing": "out-of-place to res (or in-place into GPU x slot once attn_norm is complete, saving res for res2)",
            "freq_per_token": n_trunk,
            "gpu_resident_r003f4b": True,
            "note": "Directly follows GPU attn_output/ssm_out and feeds post_attention_norm -> FFN chain.",
        },
        {
            "category": "ffn_input_norm",
            "name": "blk.<l>.post_attention_norm",
            "weight_tensor": "blk.<l>.post_attention_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[B, {d_model}]",
            "cpu_binding": "op-rmsnorm (rms-norm-f32 / rms-norm-f32-forth-neon)",
            "contract": "binary64 left-to-right RMSNorm",
            "eps": eps,
            "in_place": False,
            "aliasing": "reads res (must stay intact for res2), writes post",
            "freq_per_token": n_trunk,
            "gpu_resident_r003f4b": True,
            "note": "Directly feeds quant_q8(post) -> (ffn_up, ffn_gate) inside the extended chain.",
        },
        {
            "category": "residual_post_ffn",
            "name": "residual_add_2 (res + ffn_down)",
            "weight_tensor": None,
            "weight_format": "none",
            "dimensions": f"[B, {d_model}]",
            "cpu_binding": "op-vec-add (vec-add-f32 / vec-add-f32-forth-neon / pool-vec-add)",
            "contract": "dst[i] = (float)((double)a[i] + (double)b[i])",
            "eps": None,
            "in_place": True,
            "aliasing": "can write in-place into GX-SLOT-RES (or out-of-place to GX-SLOT-X); res is dead after res2",
            "freq_per_token": n_trunk,
            "gpu_resident_r003f4b": True,
            "note": "Directly follows ffn_down and feeds next block's attn_norm (or final output_norm); respects q35m-layer-hook.",
        },
        {
            "category": "final_output_norm",
            "name": "output_norm (q35m-final-norm)",
            "weight_tensor": "output_norm.weight",
            "weight_format": "F32",
            "dimensions": f"[1, {d_model}] (last token only)",
            "cpu_binding": "op-rmsnorm (in-place q35m-x -> q35m-x)",
            "contract": "binary64 left-to-right RMSNorm",
            "eps": eps,
            "in_place": True,
            "aliasing": "final normalized vector must also populate host q35m-x for q35m-hidden",
            "freq_per_token": 1,
            "gpu_resident_r003f4b": True,
            "note": "Chains blk.(N-1) res2 -> output_norm -> output.weight (BF16 on 27B, Q8_0 on 0.8B).",
        },
    ]

    if key == "qwen38_27b":
        sync_scenarios = {
            "auto_decode_b1": simulate_waits("auto", B=1, include_logits=True),
            "strict_decode_b1": simulate_waits("strict", B=1, include_logits=True),
            "output_decode_b1": simulate_waits("output", B=1, include_logits=True),
            "off_decode_b1": simulate_waits("off", B=1, include_logits=True),
            "auto_prefill_b32_mid": simulate_waits("auto", B=32, include_logits=False),
            "auto_prefill_b32_last": simulate_waits("auto", B=32, include_logits=True),
            "strict_prefill_b32_last": simulate_waits("strict", B=32, include_logits=True),
        }
    else:
        sync_scenarios = {
            "auto_decode_b1": simulate_waits("auto", B=1, include_logits=True),
            "auto_prefill_b32_mid": simulate_waits("auto", B=32, include_logits=False),
            "auto_prefill_b32_last": simulate_waits("auto", B=32, include_logits=True),
        }

    return {
        "model_key": key,
        "file_size_bytes": g.file_size,
        "dimensions": {
            "trunk_layers": n_trunk,
            "full_layers": n_full,
            "linear_layers": n_lin,
            "nextn_mtp_layers": nextn,
            "d_model": d_model,
            "d_ff": d_ff,
            "n_head": n_head,
            "n_kv": n_kv,
            "head_dim": hd,
            "n_rot": n_rot,
            "eps": eps,
            "ssm_state_size": s_k,
            "ssm_group_count": n_k,
            "ssm_dt_rank": n_v,
            "ssm_conv_kernel": conv_k,
            "vocab_size": vocab,
            "output_weight_name": out_name,
            "output_weight_type": ttype(out_name),
        },
        "layers": layers,
        "residual_and_norm_ops": residual_and_norm_ops,
        "sync_scenarios": sync_scenarios,
    }


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "assignment": "R003.F.4B",
        "milestone": 1,
        "parser": "tests/gguf_ref.py (read-only header/directory scan)",
        "models": {},
    }
    for key, path in MODELS.items():
        if not path.exists():
            print(f"ERROR: missing model {path}", file=sys.stderr)
            return 1
        info = analyze_model(key, path)
        result["models"][key] = info
        print(f"=== {key} ===")
        for sc_name, sc in info["sync_scenarios"].items():
            print(
                f"  {sc_name:24s}: g0={sc['g0_waits']:3d}  g1={sc['g1_waits']:3d}  "
                f"g2={sc['g2_waits']:3d}  saved_vs_g1=-{sc['saved_vs_g1']:3d} ({sc['pct_reduction_vs_g1']:5.1f}%)  "
                f"[intra={sc['g2_intra_merged']} inter={sc['g2_inter_merged']} final={sc['g2_final_merged']} res2_only={sc['g2_ffn_res2_only']}]"
            )
        if key == "qwen35_08b":
            print("  0.8B per-layer dtypes:")
            for L in info["layers"]:
                print(
                    f"    blk.{L['blk']:2d} ({L['kind']:6s}): pre={L['pre_projs']} "
                    f"out={L['out_proj']} ffn=({L['ffn_up']},{L['ffn_gate']},{L['ffn_down']})"
                )
    out_path = EVID / "operation-inventory.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
