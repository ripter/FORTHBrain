#!/usr/bin/env python3
"""FORTHBrain 009I.5C.R — Qwen3.8-27B batched-prefill bottom-up cost model.

Inputs are per-call microsecond medians measured on this host with the real
production dispatch paths (pooled, nw=10, B=8) using synthetic buffers at the
exact Qwen3.8-27B tensor shapes (build/tmp/009i5cr/logs/cost-probe.log,
lmhead.log) plus the GGUF header inventory (build/tmp/009i5cr/data/inv-27b.json).

Nothing here is a measured end-to-end 27B prefill: the 27B model was NOT loaded
(host-resource policy). Totals are a MODEL, clearly labelled as such.
"""
from __future__ import annotations

import json
from collections import OrderedDict

# --- measured per-call costs (us), nw=10, B=8, this host -------------------
Q8 = {
    "ffn_gate_17408x5120": 927,
    "ffn_up_17408x5120": 927,
    "ffn_down_5120x17408": 995,
    "attn_qkv_10240x5120": 547,
    "attn_gate_6144x5120": 330,
    "ssm_out_5120x6144": 324,
    "attn_output_5120x6144": 324,
    "ssm_alpha_48x5120": 23,
    "ssm_beta_48x5120": 23,
}
Q8_GEMV = {  # B=1 reference, used only to test whether prefill is genuinely batched
    "ffn_gate_17408x5120": 629,
    "ffn_up_17408x5120": 629,
    "ffn_down_5120x17408": 654,
    "attn_qkv_10240x5120": 301,
    "ssm_out_5120x6144": 72,
}
BF16_INC = {"attn_q_12288x5120": 4399, "attn_k_1024x5120": 364, "attn_v_1024x5120": 364}
BF16_R002 = {"attn_q_12288x5120": 3925, "attn_k_1024x5120": 256, "attn_v_1024x5120": 256}
QUANT = {"K5120": 6, "K6144": 8, "K17408": 22}
ELEM = {"rmsnorm_d5120": 214, "rmsnorm_d256": 10, "rmsnorm_d128": 5,
        "silu_mul_n17408": 701, "vec_add_d5120": 130}
LMHEAD_B1 = 20001

# --- architecture (GGUF header) --------------------------------------------
N_TRUNK = 64
N_GDN = 48
N_ATTN = 16
B = 8

# --- per-layer composition --------------------------------------------------
GDN_Q8 = ["attn_qkv_10240x5120", "attn_gate_6144x5120", "ssm_out_5120x6144",
          "ssm_alpha_48x5120", "ssm_beta_48x5120",
          "ffn_gate_17408x5120", "ffn_up_17408x5120", "ffn_down_5120x17408"]
ATTN_Q8 = ["attn_output_5120x6144",
           "ffn_gate_17408x5120", "ffn_up_17408x5120", "ffn_down_5120x17408"]
ATTN_BF16 = ["attn_q_12288x5120", "attn_k_1024x5120", "attn_v_1024x5120"]
GDN_QUANT = {"K5120": 6, "K6144": 1, "K17408": 1}   # qkv, gate, alpha, beta, ffn_gate, ffn_up
ATTN_QUANT = {"K5120": 2, "K6144": 1, "K17408": 1}  # ffn_gate, ffn_up


def layer_q8(names):
    return sum(Q8[n] for n in names)


def build(bf16_table):
    q8 = N_GDN * layer_q8(GDN_Q8) + N_ATTN * layer_q8(ATTN_Q8)
    bf16 = N_ATTN * sum(bf16_table[n] for n in ATTN_BF16)
    quant = (N_GDN * sum(QUANT[k] * n for k, n in GDN_QUANT.items())
             + N_ATTN * sum(QUANT[k] * n for k, n in ATTN_QUANT.items()))
    rms = (N_TRUNK * 2 * ELEM["rmsnorm_d5120"]
           + N_ATTN * 2 * ELEM["rmsnorm_d256"]
           + N_GDN * ELEM["rmsnorm_d128"])
    silu = N_TRUNK * ELEM["silu_mul_n17408"]
    vadd = N_TRUNK * 2 * ELEM["vec_add_d5120"]
    return OrderedDict([
        ("q8_0_gemm", q8),
        ("bf16_fp16_gemm", bf16),
        ("activation_quantization", quant),
        ("rms_normalization", rms),
        ("silu_gated_elementwise", silu),
        ("vector_add_residual", vadd),
    ])


inc = build(BF16_INC)
r002 = build(BF16_R002)
measured_inc = sum(inc.values())
measured_r002 = sum(r002.values())

# --- reference totals for the unmeasured residual ---------------------------
# 009I.4D clean-host figure: ~71 ms/token at B=8 -> 568 ms per B=8 batch.
# 009I.5C server Turn 1: 14.3405 s / 169 tokens = 84.9 ms/token (battery+load).
REF_TOTAL_PER_BATCH = {"009I.4D_clean_71ms_per_token": 71_000 * B,
                       "009I.5C_server_84.9ms_per_token": 84_900 * B}

residual = {k: v - measured_inc for k, v in REF_TOTAL_PER_BATCH.items()}

# --- batching efficiency check (is Q8_0 prefill genuinely batched?) ---------
batch_eff = {}
for k, gemm_us in Q8.items():
    if k in Q8_GEMV:
        per_tok_gemm = gemm_us / B
        batch_eff[k] = {
            "batched_gemm_us_per_batch": gemm_us,
            "batched_us_per_token": round(per_tok_gemm, 1),
            "gemv_us_per_token": Q8_GEMV[k],
            "per_token_speedup_vs_gemv": round(Q8_GEMV[k] / per_tok_gemm, 3),
        }

# --- Amdahl projections ------------------------------------------------------
# Shares are computed against the 009I.4D clean reference total.
TOT = REF_TOTAL_PER_BATCH["009I.4D_clean_71ms_per_token"]
shares = {k: v / TOT for k, v in inc.items()}
residual_share = residual["009I.4D_clean_71ms_per_token"] / TOT

CANDIDATES = OrderedDict([
    ("native_q8_0_batched_gemm", "q8_0_gemm"),
    ("native_bf16_fp16_gemm", "bf16_fp16_gemm"),
    ("native_rmsnorm", "rms_normalization"),
    ("native_silu_gated_elementwise", "silu_gated_elementwise"),
    ("native_vector_add", "vector_add_residual"),
    ("activation_quantization", "activation_quantization"),
])
FACTORS = [1.5, 2.0, 4.0]


def amdahl(share, factor):
    return 1.0 / (1.0 - share + share / factor)


def amdahl_elim(share):
    return 1.0 / (1.0 - share)


proj = {}
for cand, comp in CANDIDATES.items():
    s = shares[comp]
    proj[cand] = {
        "component": comp,
        "measured_us_per_batch": inc[comp],
        "share_of_reference_total": round(s, 4),
        "speedup_at_1.5x": round(amdahl(s, 1.5), 4),
        "speedup_at_2x": round(amdahl(s, 2.0), 4),
        "speedup_at_4x": round(amdahl(s, 4.0), 4),
        "speedup_if_eliminated": round(amdahl_elim(s), 4),
    }

# combined scenario: Q8_0 GEMM 2x + rmsnorm 4x + silu 4x + vecadd 4x + bf16 2x
combo = {
    "q8_0_gemm": (shares["q8_0_gemm"], 2.0),
    "bf16_fp16_gemm": (shares["bf16_fp16_gemm"], 2.0),
    "rms_normalization": (shares["rms_normalization"], 4.0),
    "silu_gated_elementwise": (shares["silu_gated_elementwise"], 4.0),
    "vector_add_residual": (shares["vector_add_residual"], 4.0),
}
den = sum(s / f for s, f in combo.values()) + residual_share
combo_speedup = 1.0 / den

# combined scenario with the residual also halved
combo_plus_residual = 1.0 / (den - residual_share / 2.0)

out = {
    "assignment": "009I.5C.R",
    "model": "Qwen3.8-27B-UD-Q8_K_XL",
    "host": "Apple M3 Max, AC power, no concurrent owner compute load during measurement",
    "measurement_config": {"workers": 10, "batch_size": 8, "execution": "native ARM64",
                           "thinking": "disabled", "buffers": "synthetic at exact GGUF shapes"},
    "IMPORTANT": ("The 27B model was NOT loaded. Per-op costs were measured with the real "
                  "production dispatch paths on synthetic buffers at the exact 27B tensor "
                  "shapes. Per-batch totals are a bottom-up MODEL, not a measured prefill."),
    "architecture": {"trunk_layers": N_TRUNK, "gdn_recurrent_layers": N_GDN,
                     "full_attention_layers": N_ATTN, "embedding_length": 5120,
                     "feed_forward_length": 17408, "ssm_inner_size": 6144,
                     "ssm_state_size": 128, "ssm_group_count": 16},
    "measured_per_call_us": {"q8_0_gemm": Q8, "q8_0_gemv": Q8_GEMV,
                             "bf16_gemm_incumbent": BF16_INC, "bf16_gemm_r002": BF16_R002,
                             "activation_quantization": QUANT, "elementwise": ELEM,
                             "lm_head_bf16_248320x5120_b1": LMHEAD_B1},
    "per_batch_model_us": {
        "incumbent": dict(inc),
        "r002_gemm": dict(r002),
        "measured_component_total_incumbent": measured_inc,
        "measured_component_total_r002": measured_r002,
        "r002_vs_incumbent_component_speedup": round(measured_inc / measured_r002, 4),
    },
    "q8_0_batching_efficiency": batch_eff,
    "reference_totals_us_per_batch": REF_TOTAL_PER_BATCH,
    "unmeasured_residual_us_per_batch": residual,
    "unmeasured_residual_share_of_009i4d_total": round(residual_share, 4),
    "unmeasured_residual_contents": [
        "Gated DeltaNet recurrent computation (conv1d, delta-rule state update, gating)",
        "Cached causal GQA attention (16 full-attention layers)",
        "RoPE and position-related computation",
        "sigmoid-mul gating in the GDN path",
        "worker synchronization and dispatch overhead not captured by the isolated GEMM timings",
        "memory copying and temporary buffers",
    ],
    "component_shares_of_reference_total": {k: round(v, 4) for k, v in shares.items()},
    "amdahl_projections": proj,
    "combined_scenarios": {
        "q8_2x_bf16_2x_elementwise_4x": round(combo_speedup, 4),
        "same_plus_residual_halved": round(combo_plus_residual, 4),
        "note": "Illustrative only. Not measured results.",
    },
    "lm_head_note": ("q35m-prefill-batched calls q35m-logits once per prefill, and "
                     "q35m-logits dispatches a B=1 GEMV. The 27B BF16 LM head therefore "
                     f"costs ~{LMHEAD_B1/1000:.1f} ms once per prefill, not per batch; "
                     "for a 169-token prompt that is ~0.14% of prefill."),
}

with open("build/tmp/009i5cr/data/prefill-profile-model.json", "w") as f:
    json.dump(out, f, indent=1)

print(json.dumps({
    "measured_component_total_incumbent_us": measured_inc,
    "measured_component_total_r002_us": measured_r002,
    "r002_component_speedup": round(measured_inc / measured_r002, 4),
    "reference_total_009i4d_us": TOT,
    "residual_us": residual["009I.4D_clean_71ms_per_token"],
    "residual_share": round(residual_share, 4),
    "shares": {k: round(v, 4) for k, v in shares.items()},
    "combo_speedup": round(combo_speedup, 4),
    "combo_plus_residual": round(combo_plus_residual, 4),
}, indent=1))
print()
for k, v in proj.items():
    print(f"{k:34s} share={v['share_of_reference_total']:.4f} "
          f"1.5x={v['speedup_at_1.5x']:.3f} 2x={v['speedup_at_2x']:.3f} "
          f"4x={v['speedup_at_4x']:.3f} elim={v['speedup_if_eliminated']:.3f}")
print()
for k, v in batch_eff.items():
    print(f"{k:28s} batched/token={v['batched_us_per_token']:7.1f}us "
          f"gemv/token={v['gemv_us_per_token']:6.1f}us speedup={v['per_token_speedup_vs_gemv']}")
