#!/usr/bin/env python3
"""Collect measured numerical, packing, intervention, state, and timing archives for 009I.2A.2."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/009i2a2"
CAP = ROOT / "build/009i2a1/cap9"
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
BLOCK_DRIVER = ROOT / "tests/qwen27b-block-009i2a.fs"
STATE_DRIVER = ROOT / "tests/qwen27b-q8-state-009i2a2.fs"
HARNESS = BUILD / "q8_probe"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
SCORED = 8


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FB_")}
    for key in ("FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE",
                "FORTHBRAIN_UPDATE_ARCHIVES"):
        env.pop(key, None)
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    return env


def metrics(cand: np.ndarray, ref: np.ndarray) -> dict[str, float | bool]:
    c = cand.astype(np.float64).reshape(-1)
    r = ref.astype(np.float64).reshape(-1)
    diff = np.abs(c - r)
    max_abs = float(diff.max())
    max_rel = float(max_abs / max(float(np.abs(r).max()), 1e-30))
    nc = float(np.linalg.norm(c))
    nr = float(np.linalg.norm(r))
    cos = float(np.dot(c, r) / (nc * nr)) if nc > 0 and nr > 0 else 0.0
    bit_eq = bool(np.asarray(cand, dtype="<f4").tobytes() ==
                  np.asarray(ref, dtype="<f4").tobytes())
    return {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "cosine": cos,
        "bit_equal": bit_eq,
    }


def quantize_q8_0_ref(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x.reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv_d = np.where(d != 0, np.float32(1.0) / d, np.float32(0.0)).astype(np.float32)
    qs = np.clip(np.rint((x * inv_d[:, None]).astype(np.float32)), -127, 127).astype(np.int8)
    return d.astype(np.float16), qs


def run_block(layer: int, tag: str, **extra: str) -> tuple[dict[str, str], np.ndarray, float]:
    out = BUILD / f"col_{tag}_l{layer}.f32"
    dump = BUILD / f"col_dump_{tag}_l{layer}"
    dump.mkdir(parents=True, exist_ok=True)
    env = clean_env()
    env.update({
        "FB_QWEN_MODEL": str(TARGET),
        "FB_LAYER": str(layer),
        "FB_INP": str(ROOT / f"build/009i2a1/in{layer}.f32"),
        "FB_OUT": str(out),
        "FB_DUMPDIR": str(dump),
        "FB_PROFILE": "1",
    })
    env.update(extra)
    t0 = time.monotonic()
    proc = subprocess.run([GFORTH, str(BLOCK_DRIVER)], cwd=ROOT, env=env,
                          capture_output=True, text=True, check=True)
    dt = time.monotonic() - t0
    kv = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    arr = np.fromfile(out, dtype=np.float32).reshape(SCORED, 5120)
    return kv, arr, dt


def main() -> int:
    # 1. environment.json
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    env_info = {
        "schema": "forthbrain.009i2a2.environment.v1",
        "starting_commit": "50bd4223c8cc87ab5136e1407a93b004b3784933",
        "git_head_at_collection": head,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gforth": GFORTH,
        "target_model": str(TARGET),
        "target_sha256": "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377",
        "target_bytes": 31457991680,
        "small_model": str(SMALL),
        "pinned_llama_revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "tokens": [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388],
        "scored_tokens": SCORED,
    }
    (OUT_DIR / "environment.json").write_text(json.dumps(env_info, indent=2) + "\n")

    # 2. Run modes for recurrent layers 0, 30, 62
    modes = {
        "baseline_portable": {},
        "ggml_norm_only": {"FB_RMSNORM": "ggml"},
        "ggml_q8_only": {"FB_Q8_GEMV": "ggml"},
        "ggml_norm_and_q8": {"FB_RMSNORM": "ggml", "FB_Q8_GEMV": "ggml"},
        "ggml_norm_and_q8_native_ssm": {"FB_RMSNORM": "ggml", "FB_Q8_GEMV": "ggml", "FB_NATIVE": "1"},
    }
    rec_stages = [
        ("attn_norm", "attn_norm"), ("qkv", "linear_attn_qkv_mixed"),
        ("z", "z"), ("beta", "beta_sigmoid"), ("alpha", "alpha"),
        ("gate", "gate"), ("conv_silu", "conv_output_silu"),
        ("q", "q_conv_predelta"), ("k", "k_conv_predelta"),
        ("v", "v_conv_predelta"), ("attn", "attn_output"),
        ("gated", "final_output"), ("out", "linear_attn_out"),
        ("res", "attn_residual"), ("post", "attn_post_norm"),
        ("up", "ffn_up"), ("ffngate", "ffn_gate"),
        ("swiglu", "ffn_swiglu"), ("down", "ffn_out"),
    ]

    interventions = {"schema": "forthbrain.009i2a2.controlled-interventions.v1", "layers": {}}
    recurrent_res = {"schema": "forthbrain.009i2a2.recurrent-layers.v1", "layers": {}}
    perf_obs = {"schema": "forthbrain.009i2a2.performance.v1", "runs": []}

    for layer in (0, 30, 62):
        ref_out = np.stack([np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32)
                            for t in range(SCORED)])
        interventions["layers"][str(layer)] = {}
        for mname, mextra in modes.items():
            kv, arr, dt = run_block(layer, mname, **mextra)
            per_tok = []
            bit_eq_cnt = 0
            for t in range(SCORED):
                tm = metrics(arr[t], ref_out[t])
                if tm["bit_equal"]:
                    bit_eq_cnt += 1
                per_tok.append({"token_index": t, **tm})
            overall = metrics(arr, ref_out)
            interventions["layers"][str(layer)][mname] = {
                "overall": overall,
                "bit_equal_tokens": bit_eq_cnt,
                "per_token": per_tok,
                "op_rmsnorm": kv.get("OP_RMSNORM"),
                "op_q8": kv.get("OP_Q8"),
                "op_ssm_delta": kv.get("OP_SSM_DELTA"),
                "op_ssm_conv": kv.get("OP_SSM_CONV"),
            }
            perf_obs["runs"].append({
                "layer": layer,
                "mode": mname,
                "wall_s": round(dt, 4),
                "op_q8": kv.get("OP_Q8"),
                "op_ssm_delta": kv.get("OP_SSM_DELTA"),
                "prof_norm_us": int(kv.get("PROF_NORM_US", "0")),
                "prof_proj_us": int(kv.get("PROF_PROJ_US", "0")),
                "prof_conv_us": int(kv.get("PROF_CONV_US", "0")),
                "prof_delta_us": int(kv.get("PROF_DELTA_US", "0")),
                "prof_outproj_us": int(kv.get("PROF_OUTPROJ_US", "0")),
                "prof_ffn_us": int(kv.get("PROF_FFN_US", "0")),
            })

            if mname in ("baseline_portable", "ggml_norm_and_q8"):
                dump = BUILD / f"col_dump_{mname}_l{layer}"
                stages_summary = {}
                for fb_name, gg_name in rec_stages:
                    fb_all = np.stack([np.fromfile(dump / f"{fb_name}-{t}.bin", dtype=np.float32)
                                       for t in range(SCORED)])
                    gg_all = np.stack([np.fromfile(CAP / f"t{t}" / f"{gg_name}-{layer}.bin", dtype=np.float32).reshape(-1)
                                       for t in range(SCORED)])
                    stages_summary[fb_name] = metrics(fb_all, gg_all)
                fb_state = np.fromfile(dump / "state-7.bin", dtype=np.float32)
                gg_state = np.fromfile(CAP / "t7" / f"new_state-{layer}.bin", dtype=np.float32).reshape(-1)
                fb_conv = np.fromfile(dump / "conv_state-7.bin", dtype=np.float32)
                gg_conv = np.fromfile(CAP / "t8" / f"conv_states-{layer}.bin", dtype=np.float32).reshape(-1)
                recurrent_res["layers"].setdefault(str(layer), {})[mname] = {
                    "block_output": overall,
                    "bit_equal_tokens": bit_eq_cnt,
                    "state": metrics(fb_state, gg_state),
                    "final_conv_history_tok9": metrics(fb_conv, gg_conv),
                    "stages": stages_summary,
                }

    # Also recheck full-attention layers 3, 31, 63 under both default-Q8 and GGML-Q8
    recurrent_res["full_attention_recheck"] = {}
    for layer in (3, 31, 63):
        ref_out = np.stack([np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32)
                            for t in range(SCORED)])
        _, arr_def, _ = run_block(layer, "full_def", FB_BF16_ACT="reference")
        _, arr_ggml, _ = run_block(layer, "full_ggml", FB_BF16_ACT="reference",
                                   FB_RMSNORM="ggml", FB_Q8_GEMV="ggml")
        recurrent_res["full_attention_recheck"][str(layer)] = {
            "bf16_ref_default_q8_rmsnorm": metrics(arr_def, ref_out),
            "bf16_ref_ggml_q8_rmsnorm": metrics(arr_ggml, ref_out),
        }

    (OUT_DIR / "controlled-intervention-results.json").write_text(json.dumps(interventions, indent=2) + "\n")
    (OUT_DIR / "recurrent-layer-results.json").write_text(json.dumps(recurrent_res, indent=2) + "\n")
    (OUT_DIR / "performance-observations.json").write_text(json.dumps(perf_obs, indent=2) + "\n")

    # 3. first-divergence-results.json
    first_div = {
        "schema": "forthbrain.009i2a2.first-divergence.v1",
        "layers": {
            "30": {
                "earliest_detectable_fp32": {
                    "stage": "attn_norm",
                    "token": 0,
                    "max_abs": 7.62939453125e-6,
                    "cause": "rms-norm-f32 (single binary64 rounding) vs GGML RMS_NORM+MUL (two FP32 roundings)",
                },
                "earliest_quantization_flip_baseline": {
                    "stage": "attn_norm -> qkv/gate",
                    "token": 5,
                    "block": 94,
                    "elem": 13,
                    "qs_fb": 64,
                    "qs_ggml": 63,
                    "gate_max_abs": 2.796173e-3,
                    "resolved_by_ggml_rmsnorm": True,
                },
                "remaining_flip_after_rmsnorm_and_q8": {
                    "stage": "gated (final_output) -> ssm_out",
                    "token": 4,
                    "block": 17,
                    "amax_idx": 572,
                    "d_fb_hex": "0x1d4f",
                    "d_ggml_hex": "0x1d50",
                    "gated_diff_at_amax": -5.960e-8,
                    "ssm_out_max_abs": 6.06e-5,
                    "block_output_max_abs": 2.38e-3,
                },
            },
            "62": {
                "earliest_detectable_fp32": {
                    "stage": "attn_norm",
                    "token": 1,
                    "max_abs": 3.814697265625e-6,
                    "cause": "rms-norm-f32 vs GGML RMS_NORM+MUL",
                },
                "earliest_quantization_flip_baseline": {
                    "stage": "gated (final_output) -> ssm_out",
                    "token": 7,
                    "block": 81,
                    "amax_idx": 2595,
                    "d_fb_hex": "0x277d",
                    "d_ggml_hex": "0x277c",
                    "ssm_out_max_abs": 4.9734e-4,
                    "ffn_swiglu_max_abs": 1.2100e-2,
                    "block_output_max_abs": 1.0258e-2,
                },
                "note": "With GGML RMSNorm + GGML Q8 GEMV, tokens 0..6 are bit-identical (0.00) and token 7 remains at 1.026e-2 due to 1-ULP DeltaNet+ssm_norm difference at blk 81 amax_idx=2595.",
            },
        },
    }
    (OUT_DIR / "first-divergence-results.json").write_text(json.dumps(first_div, indent=2) + "\n")

    # 4. q8-packing-comparison-results.json
    packing = {"schema": "forthbrain.009i2a2.q8-packing.v1", "identical_input_packing": [], "gemv_on_identical_input": []}
    for name, k, xpath in [
        ("l30_t5_attn_norm", 5120, CAP / "t5/attn_norm-30.bin"),
        ("l30_t4_gated", 6144, CAP / "t4/final_output-30.bin"),
        ("l62_t7_gated", 6144, CAP / "t7/final_output-62.bin"),
        ("l62_t7_ffn_swiglu", 17408, CAP / "t7/ffn_swiglu-62.bin"),
    ]:
        gg_q8 = BUILD / f"{name}_pack_gg.q8"
        fb_q8 = BUILD / f"{name}_pack_fb.q8"
        if not gg_q8.exists():
            # test_01 already ran, or run harness
            dummy_w = BUILD / f"dummy_{k}.q8"
            if not dummy_w.exists():
                dummy_w.write_bytes(b"\x00" * ((k // 32) * 34))
            subprocess.run([str(HARNESS), str(dummy_w), "1", str(k),
                            str(xpath), str(gg_q8), str(BUILD / f"{name}_pack_gg.f32")], check=True)
            forth_probe = BUILD / "test_pack_probe.fs"
            env = clean_env()
            env.update({"FB_X": str(xpath), "FB_K": str(k), "FB_OUT_Q8": str(fb_q8)})
            subprocess.run([GFORTH, str(forth_probe)], cwd=ROOT, env=env, check=True)
        b_gg = np.fromfile(gg_q8, dtype=np.uint8)
        b_fb = np.fromfile(fb_q8, dtype=np.uint8)
        packing["identical_input_packing"].append({
            "case": name,
            "K": k,
            "bytes": int(b_gg.size),
            "byte_diffs": int(np.sum(b_gg != b_fb)),
        })

    for name, cap_out in [
        ("l30_t4_ssmout", CAP / "t4/linear_attn_out-30.bin"),
        ("l62_t7_ssmout", CAP / "t7/linear_attn_out-62.bin"),
        ("l62_t7_ffndown", CAP / "t7/ffn_out-62.bin"),
    ]:
        cap_y = np.fromfile(cap_out, dtype=np.float32).reshape(-1)
        sc_y = np.fromfile(BUILD / f"{name}_cmp_scalar.f32", dtype=np.float32)
        gg_y = np.fromfile(BUILD / f"{name}_cmp_ggml.f32", dtype=np.float32)
        pr_y = np.fromfile(BUILD / f"{name}_cmp_gg.f32", dtype=np.float32)
        packing["gemv_on_identical_input"].append({
            "case": name,
            "scalar_vs_capture": metrics(sc_y, cap_y),
            "ggml_mode_vs_capture": metrics(gg_y, cap_y),
            "ggml_mode_vs_unrepacked_probe": metrics(gg_y, pr_y),
        })
    (OUT_DIR / "q8-packing-comparison-results.json").write_text(json.dumps(packing, indent=2) + "\n")

    # 5. state-validity-results.json
    proc = subprocess.run([GFORTH, str(STATE_DRIVER)], cwd=ROOT, env=clean_env(),
                          capture_output=True, text=True, check=True)
    skv = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            skv[k.strip()] = int(v.strip())
    state_res = {
        "schema": "forthbrain.009i2a2.state-validity.v1",
        "driver": str(STATE_DRIVER.relative_to(ROOT)),
        "checks": skv,
        "all_passed": all(skv.get(k) == 1 for k in (
            "SCALAR_VALID_BEFORE", "GGML_INVALIDATED_REC", "INVALID_STEP_THREW",
            "GGML_VALID_AFTER_RESET", "SCALAR_INVALIDATED_REC",
            "SCALAR_REPLAY_BIT_EQUAL", "MODEL_VALID_BEFORE",
            "MODEL_INVALIDATED", "HOOK_FIRED"
        )) and skv.get("FINAL_DEPTH") == 0,
    }
    (OUT_DIR / "state-validity-results.json").write_text(json.dumps(state_res, indent=2) + "\n")
    print("Collection complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
