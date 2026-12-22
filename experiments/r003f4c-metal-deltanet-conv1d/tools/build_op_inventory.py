#!/usr/bin/env python3
"""R003.F.4C Milestone 1 — Linear-Attention (Gated DeltaNet & Conv1D) Inventory.

Scans read-only GGUF headers/tensor directories of Qwen3.5-0.8B-UD-Q8_K_XL.gguf
and Qwen3.8-27B-UD-Q8_K_XL.gguf (never loads weight payloads) and computes:
  1. Complete per-op linear-attention inventory (dimensions, dtypes, arithmetic
     contract, reduction order, parallelism axes, mutable state, aliasing, hooks).
  2. Exact mutable recurrent-state and Conv1D-history byte/MiB/MB storage.
  3. Exact blocking-wait predictions across R003.F.3B (g0), R003.F.4A (g1),
     R003.F.4B (g2), and R003.F.4C (g3 = deltanet-conn).

Writes `experiments/r003f4c-metal-deltanet-conv1d/evidence/operation-inventory.json`.
"""
from __future__ import annotations

import json
import sys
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
    eps = float(mval("qwen35.attention.layer_norm_rms_epsilon"))
    s_k = int(mval("qwen35.ssm.state_size"))
    n_k = int(mval("qwen35.ssm.group_count"))
    n_v = int(mval("qwen35.ssm.time_step_rank"))
    conv_k = int(mval("qwen35.ssm.conv_kernel"))
    nh = conv_k - 1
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
        else:
            entry["pre_projs"] = {
                "attn_qkv": ttype(f"blk.{b}.attn_qkv.weight"),
                "attn_gate": ttype(f"blk.{b}.attn_gate.weight"),
                "ssm_beta": ttype(f"blk.{b}.ssm_beta.weight"),
                "ssm_alpha": ttype(f"blk.{b}.ssm_alpha.weight"),
            }
            entry["ssm_params"] = {
                "ssm_conv1d": ttype(f"blk.{b}.ssm_conv1d.weight"),
                "ssm_dt": ttype(f"blk.{b}.ssm_dt.bias"),
                "ssm_a": ttype(f"blk.{b}.ssm_a"),
                "ssm_norm": ttype(f"blk.{b}.ssm_norm.weight"),
            }
            entry["out_proj"] = ttype(f"blk.{b}.ssm_out.weight")
        layers.append(entry)

    n_full = sum(1 for L in layers if L["kind"] == "full")
    n_lin = sum(1 for L in layers if L["kind"] == "linear")

    conv_layer_bytes = conv_dim * nh * 4
    rec_layer_bytes = n_v * s_k * s_k * 4
    conv_total_bytes = n_lin * conv_layer_bytes
    rec_total_bytes = n_lin * rec_layer_bytes
    state_total_bytes = conv_total_bytes + rec_total_bytes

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
        g0 = g1 = g2 = g3 = 0
        g2_open = False
        g3_open = False
        g3_linear_fused_pre = 0
        g3_linear_fused_post = 0
        g3_linear_cpu_pre_sync = 0
        g3_linear_cpu_out_sync = 0

        for L in layers:
            is_full = (L["kind"] == "full")
            pre = L["pre_projs"]
            if is_full:
                q_gpu = (pre["attn_q"] == "q8_0") or (pre["attn_q"] == "bf16" and uses_gpu_bf16(bf16_mode, 2 * q_dim, B))
                k_gpu = (pre["attn_k"] == "q8_0") or (pre["attn_k"] == "bf16" and uses_gpu_bf16(bf16_mode, kv_dim, B))
                v_gpu = (pre["attn_v"] == "q8_0") or (pre["attn_v"] == "bf16" and uses_gpu_bf16(bf16_mode, kv_dim, B))
                pre_gpu_cnt = int(q_gpu) + int(k_gpu) + int(v_gpu)
                pre_cpu_cnt = 3 - pre_gpu_cnt
                grp_cond = (
                    pre["attn_q"] == "q8_0" or (pre["attn_q"] == "bf16" and bf16_mode in ("strict", "qkv"))
                    or pre["attn_k"] == "q8_0" or (pre["attn_k"] == "bf16" and bf16_mode in ("strict", "qkv"))
                )
                pre_waits_g0 = 0 if pre_gpu_cnt == 0 else (1 if grp_cond else pre_gpu_cnt)
                pre_can_fuse = (pre_gpu_cnt > 0)
            else:
                pre_gpu_cnt = sum(1 for dt in pre.values() if dt == "q8_0")
                pre_cpu_cnt = 4 - pre_gpu_cnt
                pre_waits_g0 = 1 if pre_gpu_cnt > 0 else 0
                pre_can_fuse = (pre_gpu_cnt > 0)

            out_q8 = (L["out_proj"] == "q8_0")
            ffn_q8 = L["ffn_all_q8"]
            ug_q8_cnt = int(L["ffn_up"] == "q8_0") + int(L["ffn_gate"] == "q8_0")
            dn_q8 = (L["ffn_down"] == "q8_0")

            # g0 / g1
            g0 += pre_waits_g0
            g1 += pre_waits_g0
            if out_q8:
                g0 += 1
                g1 += 1
            if ffn_q8:
                g0 += 2
                g1 += 1
            else:
                if ug_q8_cnt > 0:
                    g0 += 1
                    g1 += 1
                if dn_q8:
                    g0 += 1
                    g1 += 1

            # g2 (R003.F.4B)
            if g2_open:
                g2 += 1
                g2_open = False
            elif pre_can_fuse:
                g2 += 1
            if ffn_q8:
                g2_open = True
            else:
                if out_q8:
                    g2 += 1
                if ug_q8_cnt > 0:
                    g2 += 1
                if dn_q8:
                    g2 += 1

            # g3 (R003.F.4C: GPU DeltaNet + Conv1D)
            if not is_full:
                if pre_cpu_cnt == 0:
                    # All 4 pre-projections on GPU: stay OPEN directly into linear-core!
                    g3_linear_fused_pre += 1
                else:
                    # At least one pre-proj is CPU (e.g. 0.8B F16 gate/beta/alpha):
                    # must sync to run CPU pre-projs, then open new cmd buf for linear-core.
                    if g3_open or pre_can_fuse:
                        g3 += 1
                    g3_open = False
                    g3_linear_cpu_pre_sync += 1

                if out_q8 and ffn_q8:
                    # Linear-core stays OPEN into ssm_out + res1 + post_norm + FFN + res2 + next layer!
                    g3_linear_fused_post += 1
                    g3_open = True
                else:
                    # CPU F16 ssm_out (or F16 FFN) forces download of gated -> 1 sync wait!
                    g3 += 1
                    g3_open = False
                    g3_linear_cpu_out_sync += 1
                    if ffn_q8:
                        # Upload res -> post_norm -> FFN -> res2, stay open
                        g3_open = True
                    else:
                        if out_q8:
                            g3 += 1
                        if ug_q8_cnt > 0:
                            g3 += 1
                        if dn_q8:
                            g3 += 1
            else:
                # Full-attention layer (CPU island remains in R003.F.4C)
                if g3_open:
                    g3 += 1
                    g3_open = False
                elif pre_can_fuse:
                    g3 += 1
                if ffn_q8:
                    g3_open = True
                else:
                    if out_q8:
                        g3 += 1
                    if ug_q8_cnt > 0:
                        g3 += 1
                    if dn_q8:
                        g3 += 1

        out_dt = ttype(out_name)
        out_head_gpu = (
            (out_dt == "q8_0")
            or (out_dt == "bf16" and uses_gpu_bf16(bf16_mode, vocab, 1))
        )
        if include_logits:
            if out_head_gpu:
                g0 += 1
                g1 += 1
            if g2_open or out_head_gpu:
                g2 += 1
            if g3_open or out_head_gpu:
                g3 += 1
        else:
            if g2_open:
                g2 += 1
            if g3_open:
                g3 += 1

        return {
            "bf16_mode": bf16_mode,
            "B": B,
            "include_logits": include_logits,
            "g0_waits": g0,
            "g1_waits": g1,
            "g2_waits": g2,
            "g3_waits": g3,
            "delta_g3_vs_g2": g3 - g2,
            "saved_g3_vs_g2": g2 - g3,
            "pct_reduction_vs_g2": round(100.0 * (g2 - g3) / g2, 2) if g2 else 0.0,
            "pct_reduction_vs_g1": round(100.0 * (g1 - g3) / g1, 2) if g1 else 0.0,
            "pct_reduction_vs_g0": round(100.0 * (g0 - g3) / g0, 2) if g0 else 0.0,
            "g3_linear_fused_pre": g3_linear_fused_pre,
            "g3_linear_fused_post": g3_linear_fused_post,
            "g3_linear_cpu_pre_sync": g3_linear_cpu_pre_sync,
            "g3_linear_cpu_out_sync": g3_linear_cpu_out_sync,
        }

    # Detailed linear-attention block operations
    lin_sample = next(L for L in layers if L["kind"] == "linear")
    linear_ops = [
        {
            "order": 1,
            "op": "attn_norm",
            "weight_tensor": "blk.<l>.attn_norm.weight",
            "weight_format": "F32",
            "input_shape": f"[B, {d_model}] F32",
            "output_shape": f"[B, {d_model}] F32",
            "cpu_binding": "op-rmsnorm (rms-norm-f32 / rms-norm-f32-forth-neon)",
            "contract": "binary64 L->R sum(x^2), inv=1/sqrt(sum/n+eps), y=(float)((x*inv)*w)",
            "mutable_state": "none",
            "state_update_scope": "none",
            "parallelism": "independent across (row)",
            "aliasing": "out-of-place (x preserved for residual_add_1)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-ATTN-NORM (6)",
        },
        {
            "order": 2,
            "op": "attn_qkv / attn_gate / ssm_beta / ssm_alpha",
            "weight_tensor": "blk.<l>.{attn_qkv,attn_gate,ssm_beta,ssm_alpha}.weight",
            "weight_format": str(lin_sample["pre_projs"]),
            "input_shape": f"[B, {d_model}] F32 (or Q8_0)",
            "output_shape": f"qkv:[B,{conv_dim}], z:[B,{value_dim}], beta:[B,{n_v}], alpha:[B,{n_v}] F32",
            "cpu_binding": "q35-gemv-shared / q35-gemm-shared",
            "contract": "Q8_0 TIER-METAL-FUSED2-EXP (GPU) or F16 CPU",
            "mutable_state": "none",
            "state_update_scope": "none",
            "parallelism": "all 4 projections independent",
            "aliasing": "disjoint output slots GX-SLOT-PRE0..3",
            "r003f4c_gpu": all(dt == "q8_0" for dt in lin_sample["pre_projs"].values()),
            "tap": "GX-TAP-PRE-CONV (8) on qkv",
        },
        {
            "order": 3,
            "op": "op-ssm-sigmoid",
            "weight_tensor": None,
            "weight_format": "none",
            "input_shape": f"[B, {n_v}] F32",
            "output_shape": f"[B, {n_v}] F32",
            "cpu_binding": "ssm-sigmoid-f32",
            "contract": "beta[i] = (float)(1.0 / (1.0 + exp(-(double)raw[i])))",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "independent across (t, h)",
            "aliasing": "safe in-place or out-of-place (PRE2 -> GX-SLOT-BETA)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-BETA (10)",
        },
        {
            "order": 4,
            "op": "op-ssm-gate + decay=exp(g)",
            "weight_tensor": "blk.<l>.ssm_dt.bias, blk.<l>.ssm_a",
            "weight_format": "F32, F32",
            "input_shape": f"alpha:[B, {n_v}] F32, dtb:[{n_v}] F32, a:[{n_v}] F32",
            "output_shape": f"g:[B, {n_v}] F32, decay:[B, {n_v}] F64",
            "cpu_binding": "ssm-gate-f32 + Gforth fexp",
            "contract": "x=alpha+dtb (f64); sp=(x>20)?x:ln(exp(x)+1); g=(float)(sp*a); decay=exp((double)g)",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "independent across (t, h)",
            "aliasing": "out-of-place (PRE3 -> GX-SLOT-G, GX-SLOT-DECAY)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-G (11)",
        },
        {
            "order": 5,
            "op": "op-ssm-conv (depthwise causal Conv1D + SiLU + rolling history)",
            "weight_tensor": "blk.<l>.ssm_conv1d.weight",
            "weight_format": "F32",
            "input_shape": f"qkv:[B, {conv_dim}] F32, hist:[{conv_dim}, {nh}] F32, w:[{conv_dim}, {conv_k}] F32",
            "output_shape": f"conv:[B, {conv_dim}] F32, newhist:[{conv_dim}, {nh}] F32",
            "cpu_binding": "ssm-conv-f32 / ssm-conv-f32-forth-neon / pool-ssm-conv",
            "contract": "binary64 L->R tap sum (hist[0..nh-1] then x) — note (double)a*(double)b is exact for finite FP32 so fmadd matches mul+add — then SiLU from f64 acc -> single RNE F32; newhist = window[1:]",
            "mutable_state": f"conv_history [{conv_dim}, {nh}] F32 ({conv_layer_bytes} B/layer)",
            "state_update_scope": "per-token logical; batched kernel reads t-nh..t from [hist|qkv] and commits final window[B..B+nh-1] once via ssm_conv1d_commit_hist",
            "parallelism": "independent across (t, ch) because conv reads immutable hist_in and writes disjoint conv_out / newhist_out",
            "aliasing": "staged newhist_out avoids WAR hazard between t and hist_in",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-POST-CONV (9) + legacy q35r-conv-hook",
        },
        {
            "order": 6,
            "op": "q35r-split + op-ssm-l2 (Q/K per-head L2 norm)",
            "weight_tensor": None,
            "weight_format": "none",
            "input_shape": f"conv:[B, {conv_dim}] F32 (Q:[0:{key_dim}), K:[{key_dim}:{2*key_dim}))",
            "output_shape": f"qk:[B, {2*key_dim}] F32",
            "cpu_binding": "ssm-l2-f32",
            "contract": "binary64 L->R sum(x^2), inv=1/sqrt(sum+eps) (NO /n, NO weight), y=(float)(x*inv)",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "independent across (t, q/k head)",
            "aliasing": "out-of-place (GX-SLOT-CONV preserved for V slice)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-QK (12)",
        },
        {
            "order": 7,
            "op": "op-ssm-delta (Gated DeltaNet recurrence)",
            "weight_tensor": None,
            "weight_format": "none",
            "input_shape": f"state:[{n_v},{s_k},{s_k}] F32, qk:[B,{2*key_dim}] F32, v:[B,{value_dim}] (strided in conv), decay:[B,{n_v}] F64, beta:[B,{n_v}] F32",
            "output_shape": f"attn:[B, {value_dim}] F32, state:[{n_v},{s_k},{s_k}] F32 updated in-place",
            "cpu_binding": "ssm-delta-f32 (L->R) / ssm-delta-f32-native (4-lane f64 FMA, ssm_delta_f32_forth_neon) / pool-ssm-delta",
            "contract": "M=(float)((double)M*decay); p=dot_4lane_f64(M,k); delta=(float)((v-p)*beta); M=(float)(M+delta*k); o=(float)(dot_4lane_f64(M,q)*(1/sqrt(s_k))); hk=h mod n_k",
            "mutable_state": f"recurrent_state [{n_v},{s_k},{s_k}] F32 transposed M[j][i]=S[i][j] ({rec_layer_bytes} B/layer)",
            "state_update_scope": "strictly sequential across tokens t=0..B-1; independent across (h, row)",
            "parallelism": "independent across (h, row); SIMD cooperative across col=0..s_k-1; sequential across t",
            "aliasing": "state updated in-place in persistent GPU buffer (regs hold row across t=0..B-1)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-ATTN (13)",
        },
        {
            "order": 8,
            "op": "ssm_norm (per-head gated output RMSNorm)",
            "weight_tensor": "blk.<l>.ssm_norm.weight",
            "weight_format": "F32",
            "input_shape": f"attn:[B*{n_v}, {s_k}] F32, w:[{s_k}] F32",
            "output_shape": f"normed:[B*{n_v}, {s_k}] F32",
            "cpu_binding": "op-rmsnorm (per-head loop)",
            "contract": "binary64 L->R RMSNorm (identical to attn_norm / post_attention_norm)",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "independent across (t, h)",
            "aliasing": "out-of-place (GX-SLOT-SSM-ATTN -> GX-SLOT-SSM-NORM)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-NORM (14)",
        },
        {
            "order": 9,
            "op": "op-silu-mul (gated output silu(z) * normed)",
            "weight_tensor": None,
            "weight_format": "none",
            "input_shape": f"z:[B, {value_dim}] F32, normed:[B, {value_dim}] F32",
            "output_shape": f"gated:[B, {value_dim}] F32",
            "cpu_binding": "op-silu-mul (silu-mul-f32 / silu-mul-f32-forth-neon)",
            "contract": "binary64 (z / (exp(-z) + 1.0)) * normed -> single RNE F32",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "independent across all B*value_dim elements",
            "aliasing": "out-of-place (PRE1, GX-SLOT-SSM-NORM -> GX-SLOT-GATED)",
            "r003f4c_gpu": True,
            "tap": "GX-TAP-SSM-GATED (15)",
        },
        {
            "order": 10,
            "op": "ssm_out + res1 + post_attention_norm + FFN + res2",
            "weight_tensor": "blk.<l>.{ssm_out,post_attention_norm,ffn_up,ffn_gate,ffn_down}.weight",
            "weight_format": f"ssm_out={lin_sample['out_proj']}, ffn=({lin_sample['ffn_up']},{lin_sample['ffn_gate']},{lin_sample['ffn_down']})",
            "input_shape": f"gated:[B, {value_dim}] F32, x:[B, {d_model}] F32",
            "output_shape": f"out:[B, {d_model}] F32",
            "cpu_binding": "op-layer-post (R003.F.4B GPU chain when Q8_0)",
            "contract": "Preserved from R003.F.4B",
            "mutable_state": "none",
            "state_update_scope": "per-token independent",
            "parallelism": "R003.F.4B connected chain",
            "aliasing": "GX-SLOT-GATED consumed in-place without host upload on 27B",
            "r003f4c_gpu": (lin_sample["out_proj"] == "q8_0" and lin_sample["ffn_all_q8"]),
            "tap": "GX-TAP-PRE-RES1..POST-RES2 (1..5)",
        },
    ]

    if key == "qwen38_27b":
        scenarios = {
            "auto_decode_b1": simulate_waits("auto", B=1, include_logits=True),
            "strict_decode_b1": simulate_waits("strict", B=1, include_logits=True),
            "output_decode_b1": simulate_waits("output", B=1, include_logits=True),
            "off_decode_b1": simulate_waits("off", B=1, include_logits=True),
            "auto_prefill_b32_mid": simulate_waits("auto", B=32, include_logits=False),
            "auto_prefill_b32_last": simulate_waits("auto", B=32, include_logits=True),
            "strict_prefill_b32_last": simulate_waits("strict", B=32, include_logits=True),
        }
    else:
        scenarios = {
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
            "eps": eps,
            "ssm_state_size": s_k,
            "ssm_group_count": n_k,
            "ssm_dt_rank": n_v,
            "ssm_conv_kernel": conv_k,
            "ssm_conv_hist_taps": nh,
            "ssm_key_dim": key_dim,
            "ssm_value_dim": value_dim,
            "ssm_conv_dim": conv_dim,
            "vocab_size": vocab,
            "output_weight_type": ttype(out_name),
        },
        "persistent_state_bytes": {
            "conv_layer_bytes": conv_layer_bytes,
            "conv_total_bytes": conv_total_bytes,
            "conv_total_mib": round(conv_total_bytes / (1024 * 1024), 3),
            "conv_total_mb_decimal": round(conv_total_bytes / 1e6, 3),
            "rec_layer_bytes": rec_layer_bytes,
            "rec_total_bytes": rec_total_bytes,
            "rec_total_mib": round(rec_total_bytes / (1024 * 1024), 3),
            "rec_total_mb_decimal": round(rec_total_bytes / 1e6, 3),
            "total_bytes": state_total_bytes,
            "total_mib": round(state_total_bytes / (1024 * 1024), 3),
            "total_mb_decimal": round(state_total_bytes / 1e6, 3),
        },
        "linear_ops": linear_ops,
        "sync_scenarios": scenarios,
        "layers": layers,
    }


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "assignment": "R003.F.4C",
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
        sb = info["persistent_state_bytes"]
        print(f"=== {key} ===")
        print(
            f"  state: conv={sb['conv_total_bytes']} B ({sb['conv_total_mib']} MiB / {sb['conv_total_mb_decimal']} MB)  "
            f"rec={sb['rec_total_bytes']} B ({sb['rec_total_mib']} MiB / {sb['rec_total_mb_decimal']} MB)  "
            f"total={sb['total_bytes']} B ({sb['total_mib']} MiB / {sb['total_mb_decimal']} MB)"
        )
        for sc_name, sc in info["sync_scenarios"].items():
            print(
                f"  {sc_name:24s}: g0={sc['g0_waits']:3d}  g1={sc['g1_waits']:3d}  "
                f"g2={sc['g2_waits']:3d}  g3={sc['g3_waits']:3d}  "
                f"delta_g3_vs_g2={sc['delta_g3_vs_g2']:+3d}  "
                f"[pre_fused={sc['g3_linear_fused_pre']} post_fused={sc['g3_linear_fused_post']} "
                f"cpu_pre={sc['g3_linear_cpu_pre_sync']} cpu_out={sc['g3_linear_cpu_out_sync']}]"
            )
    out_path = EVID / "operation-inventory.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
