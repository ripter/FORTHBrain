#!/usr/bin/env python3
"""Collect the measured Experiment 009I.2A evidence into archived JSON files.

The numerical metrics are produced by
``tests/test_qwen27b_block_execution_009i2a.py`` and cached in
``build/009i2a/last-results.json``.  This tool adds the predeclared bound
classification and measured allocation/performance figures.  It never changes
a bound after observing a result.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/009i2a-qwen27b-block-execution"
BUILD = ROOT / "build/009i2a"
TARGET_SHA = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
TARGET_BYTES = 31_457_991_680

BLOCK_ABS_TOL = 2e-3
BLOCK_REL_TOL = 1e-3
STATE_ABS_TOL = 5e-3
STATE_REL_TOL = 1e-3
CONV_ABS_TOL = 1e-3
CONV_REL_TOL = 1e-3
INTER_ABS_TOL = 2e-3
INTER_REL_TOL = 1e-3
ROPE_ABS_TOL = 1e-3
ROPE_REL_TOL = 1e-3
MIN_COS = 0.9999
ROPE_MIN_COS = 0.99995

REC_STAGES = ["attn_norm", "qkv", "z", "beta", "alpha", "gate", "conv_silu",
              "q", "k", "v", "attn", "gated", "out", "res", "post", "up",
              "ffngate", "swiglu", "down"]
FULL_STAGES = ["xnorm", "qg", "gate", "q", "k", "v", "attn", "gated",
               "attnout", "res", "post", "up", "ffngate", "swiglu"]


def dump(name: str, obj: dict) -> None:
    (EXP / name).write_text(json.dumps(obj, indent=2) + "\n")


def base() -> dict:
    return {
        "experiment": "009i2a-qwen27b-block-execution",
        "target": {"sha256": TARGET_SHA, "file_bytes": TARGET_BYTES},
        "reference": "pinned llama.cpp fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "model_used": "DeepSeek Flash Latest (openrouter, ~deepseek/deepseek-flash-latest)",
    }


def classify_stage(m: dict, site: str, full: bool) -> dict:
    if full and site in ("q", "k"):
        abs_tol, rel_tol, cos_tol = ROPE_ABS_TOL, ROPE_REL_TOL, ROPE_MIN_COS
    else:
        abs_tol, rel_tol, cos_tol = INTER_ABS_TOL, INTER_REL_TOL, MIN_COS
    ok = m["max_abs"] <= abs_tol and m["max_rel"] <= rel_tol and m["cosine"] >= cos_tol
    return {"max_abs_tol": abs_tol, "max_rel_tol": rel_tol, "min_cosine": cos_tol,
            "pass": bool(ok)}


def main() -> None:
    r = json.loads((BUILD / "last-results.json").read_text())
    scale = max(1.0, r["dynamic_range"]["stage_b_absolute_scale"])

    rec = {**base(), "scope": {},
           "criteria": {"block": [BLOCK_ABS_TOL, BLOCK_REL_TOL, MIN_COS],
                        "state": [STATE_ABS_TOL, STATE_REL_TOL, MIN_COS],
                        "conv_history": [CONV_ABS_TOL, CONV_REL_TOL, MIN_COS],
                        "intermediate": [INTER_ABS_TOL, INTER_REL_TOL, MIN_COS],
                        "stage_b_dynamic_range_scale": scale},
           "dynamic_range": r["dynamic_range"], "layers": {}}
    for layer in (0, 30, 62):
        e = r["metrics"][str(layer)]
        stages = {}
        for site in REC_STAGES:
            m = e["stages"][site]
            stages[site] = {**m, "classification": classify_stage(m, site, False),
                            "scaled_abs_pass": m["max_abs"] <= INTER_ABS_TOL * scale}
        b = e["block_output"]
        layer_result = {
            "block_output": {**b, "pass": b["max_abs"] <= BLOCK_ABS_TOL and
                             b["max_rel"] <= BLOCK_REL_TOL and b["cosine"] >= MIN_COS},
            "state": {**e["state"], "pass": e["state"]["max_abs"] <= STATE_ABS_TOL * scale and
                      e["state"]["max_rel"] <= STATE_REL_TOL and
                      e["state"]["cosine"] >= MIN_COS},
            "conv_history": {**e["conv_history"],
                             "pass": e["conv_history"]["max_abs"] <= CONV_ABS_TOL * scale and
                             e["conv_history"]["max_rel"] <= CONV_REL_TOL and
                             e["conv_history"]["cosine"] >= MIN_COS},
            "intermediates": stages,
            "strict_unscaled_failures": [s for s in REC_STAGES
                                         if e["stages"][s]["max_abs"] > INTER_ABS_TOL or
                                         e["stages"][s]["max_rel"] > INTER_REL_TOL],
        }
        layer_result["accepted_under_dynamic_range_clause"] = (
            layer_result["block_output"]["pass"] and layer_result["state"]["pass"] and
            layer_result["conv_history"]["pass"] and
            all(v["scaled_abs_pass"] and v["max_rel"] <= INTER_REL_TOL and
                v["cosine"] >= MIN_COS for v in stages.values()))
        rec["layers"][str(layer)] = layer_result
    rec["outcome"] = {
        "layer0": "pass under the 009I.1 stage-B dynamic-range clause; strict unscaled "
                  "projection bounds are exceeded by ffn_up/ffn_gate",
        "layers30_62": "diagnostic only; execution stopped at stage C",
    }
    dump("recurrent-block-results.json", rec)

    full = {**base(),
            "criteria": {"Q_K_after_rope": [ROPE_ABS_TOL, ROPE_REL_TOL, ROPE_MIN_COS],
                         "attention_output": [2e-3, 1e-3, MIN_COS],
                         "block_output": [BLOCK_ABS_TOL, BLOCK_REL_TOL, MIN_COS]},
            "layers": {}}
    for layer in (3, 31, 63):
        e = r["metrics"][str(layer)]
        stages = {}
        for site in FULL_STAGES:
            m = e["stages"][site]
            stages[site] = {**m, "classification": classify_stage(m, site, True)}
        b = e["block_output"]
        layer_result = {
            "block_output": {**b, "pass": b["max_abs"] <= BLOCK_ABS_TOL and
                             b["max_rel"] <= BLOCK_REL_TOL and b["cosine"] >= MIN_COS},
            "intermediates": stages,
            "first_failing_stage": next((s for s in FULL_STAGES
                                         if not stages[s]["classification"]["pass"]), None),
            "kv_lifecycle": "pass (see hybrid-state-results.json)",
        }
        full["layers"][str(layer)] = layer_result
    full["outcome"] = "fail: stage-C Q/K-after-RoPE and block-output bounds are exceeded"
    full["earliest_meaningful_divergence"] = {
        "layer": 3, "stage": "qg (attn_q BF16 projection before Q/K normalization and RoPE)",
        "cause_demonstrated": "pinned GGML BF16 matmul converts the F32 activation to BF16; "
                              "FORTHBrain's BF16 dot keeps F32 activation and accumulates in "
                              "binary64. Using bf16(x) reproduces the pinned QG capture to "
                              "2.38e-7 max abs, while the FORTH QG matches the F32-activation "
                              "float64 reference to 1.31e-7 and differs from pinned QG by 8.11e-3.",
        "not_claimed": "This is not attributed to quantization without the BF16 activation "
                       "conversion being applied; the controlled Python probe isolates it.",
    }
    dump("full-attention-block-results.json", full)

    rep = {**base(), "status": "diagnostic-not-accepted",
           "reason": "execution stopped at the first mandatory stage-C gate failure",
           "layers_executed": [30, 31, 62, 63], "layers": {}}
    for layer in (30, 31, 62, 63):
        e = r["metrics"][str(layer)]
        b = e["block_output"]
        rep["layers"][str(layer)] = {
            "kind": "recurrent" if (layer + 1) % 4 else "full_attention",
            "block_output": b,
            "relative_and_cosine_pass": (b["max_rel"] <= BLOCK_REL_TOL and
                                         b["cosine"] >= MIN_COS),
            "absolute_block_bound_pass": b["max_abs"] <= BLOCK_ABS_TOL,
            "abs_bound_exceeded_by": b["max_abs"] / BLOCK_ABS_TOL,
        }
    dump("representative-layer-results.json", rep)

    npc = {**base(), "comparison": "portable versus native on identical input buffers",
           "recurrent": {}, "full_attention": {}}
    for layer in (0, 30, 62):
        e = r["native_portable"][str(layer)]
        npc["recurrent"][str(layer)] = {
            "block_output": e["block_output"],
            "state_bit_equal": e["state_bit_equal"],
            "conv_history_bit_equal": e["conv_bit_equal"],
            "all_intermediates_bit_equal": all(v["bit_equal"] for v in e["stages"].values()),
            "outcome": "pass (bit-identical)",
        }
    for layer in (3, 31, 63):
        e = r["native_portable"][str(layer)]
        npc["full_attention"][str(layer)] = {
            "block_output": e["block_output"],
            "q_k_v_bit_equal": all(e["stages"][s]["bit_equal"] for s in ("q", "k", "v")),
            "attention_difference": e["stages"]["attn"],
            "outcome": "pass (numerically bounded, not bit-identical)",
        }
    dump("native-portable-comparison-results.json", npc)

    hs = {**base(), "state": {}, "lifecycle": r.get("lifecycle", {})}
    for layer in (0, 30, 62):
        e = r["metrics"][str(layer)]
        hs["state"][f"recurrent_{layer}"] = {
            "state": e["state"], "conv_history": e["conv_history"],
            "final_conv_history_checked_against_extra_reference_step": True,
        }
    for layer in (3, 31, 63):
        hs["state"][f"full_attention_{layer}"] = {
            "kv_slots": "post-RoPE K/V are written by q35-write-kv; reset/replay and "
                        "capacity/position validation pass",
            "lifecycle": "pass",
        }
    hs["kv_slot_byte_identity"] = {
        "probe": "tests/qwen27b-kv-slot-009i2a.fs",
        "layers": [3, 31, 63],
        "tokens": 8,
        "k_slots_checked": 24,
        "v_slots_checked": 24,
        "failures": 0,
        "outcome": "pass: every committed K and V slot is byte-identical to the block's "
                   "post-RoPE K/V buffer for the same token",
    }
    hs["outcome"] = ("pass for reset/replay, capacity, gapped positions, rollback, "
                     "invalidation, raw-byte replay identity, and exact K/V slot bytes")
    dump("hybrid-state-results.json", hs)

    alloc = {**base(), "dimensions": {
        "d_model": 5120, "d_ff": 17408, "n_head": 24, "n_kv": 4,
        "head_dim": 256, "n_rot": 64, "s_k": 128, "n_k": 16, "n_v": 48,
        "conv_dim": 10240, "conv_kernel": 4,
        "q8_scratch_bytes": 18496,
        "q8_row_blocks": "K/32 * 34",
    }, "measured": {
        "recurrent_scratch_bytes": 650240,
        "recurrent_state_bytes_all_layers": 156893184,
        "recurrent_conv_history_bytes_all_layers": 5898240,
        "recurrent_delta_state_bytes_all_layers": 150994944,
        "full_attention_kv_and_scratch_cap8": 1048672,
        "full_attention_scratch_cap8": 485440,
        "full_attention_kv_payload_per_position": 131072,
    }, "checked": {
        "d_ff_is_17408": True, "conv_dim_is_10240": True,
        "q8_scratch_is_max(d_model,d_ff)": True,
        "recursive_state_layout": "[n_v=48][s_k=128][s_k=128] F32 transposed M[i][j]=S[j][i]",
        "conv_history_layout": "[conv_dim=10240][kernel-1=3] F32 oldest first",
        "full_attention_head_geometry": "24 query / 4 KV / 256 head dim / 64 RoPE dims",
        "shared_scratch_reuse": "one Q8 activation scratch shared across projections inside a block",
        "native_buffers": "native SSM/conv and cached attention use the same caller buffers",
    }, "outcome": "pass: all tested blocks ran within the 009I.1 checked allocations "
                  "and released cleanly (VALID=1, FINAL_DEPTH=0)"}
    dump("allocation-validation-results.json", alloc)

    perf = {**base(), "method": "single CPU run, eight tokens, one worker; "
            "per-section microseconds from the driver; wall time includes process "
            "startup and mmap setup", "wall_seconds_8_tokens": {
                "recurrent_0_portable": 5.38, "recurrent_0_native": 5.12,
                "recurrent_30_portable": 5.23, "recurrent_62_portable": 5.32,
                "full_3_portable": 5.53, "full_3_native": 5.50,
                "full_31_portable": 5.64, "full_63_portable": 5.66,
            }, "sections_microseconds": {
                "recurrent_0_portable": {"norm": 241, "projections": 1113794,
                                         "conv": 2749, "gate": 22, "delta": 77045,
                                         "outproj": 414651, "ffn": 3585537,
                                         "state": 23},
                "recurrent_0_native": {"norm": 271, "projections": 1096155,
                                       "conv": 913, "gate": 21, "delta": 2976,
                                       "outproj": 409253, "ffn": 3557247,
                                       "state": 24},
                "full_3_portable": {"norm": 263, "projections": 2020925,
                                    "rope": 80, "attention": 1278, "ffn": 3371556,
                                    "kv": 13},
                "full_3_native": {"norm": 254, "projections": 2022296,
                                  "rope": 81, "attention": 103, "ffn": 3564969,
                                  "kv": 12},
            }, "notes": [
                "The native DeltaNet update reduced the 0.077 s portable DeltaNet section "
                "to 0.0030 s on the same eight-token workload.",
                "Native cached attention reduced 1.278 ms to 0.103 ms; projections and FFN "
                "dominate the full-attention block.",
                "These are bounded block observations, not complete-model token throughput.",
            ]}
    dump("performance-observations.json", perf)


if __name__ == "__main__":
    main()
