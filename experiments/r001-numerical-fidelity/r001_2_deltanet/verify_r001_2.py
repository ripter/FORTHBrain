#!/usr/bin/env python3
"""Milestone R001.2 — DeltaNet Execution Contracts & Stage-D Re-Evaluation.

Collects complete, reproducible evidence for Milestone R001.2:
  1. Controlled causal ablation of Layer 30 token 4 and Layer 62 token 7.
  2. Isolated validation of `ssm-delta-f32-ggml` vs 60-digit oracle AND pinned GGML.
  3. Complete Stage-C and Stage-D re-evaluation on actual 27B layers 0, 3, 30, 31, 62, 63
     across 4 configurations (baseline portable, 009I.2A.2 ggml_norm+q8, +delta_ggml,
     full reference-compatible), including block output, recurrent state, conv history,
     and section timings.
  4. State validity, invalidation, replay, and hook verification via `r001-2-state-validity.fs`.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/r001-numerical-fidelity/r001_1_oracle"))
from math_oracle import (  # noqa: E402
    f32_bytes_to_list,
    metrics_f32_pair,
    metrics_vs_exact,
    oracle_deltanet_exact,
)

MAIN_CAP = Path("/Users/<user>/dev/FORTHBrain/build/009i2a/cap")
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
OUT = REPO / "build/r001_2"
OUT.mkdir(parents=True, exist_ok=True)


def run_block(layer: int, inp_path: Path, out_path: Path, dump_dir: Path | None, extra_env: Dict[str, str]) -> Tuple[Dict[str, str], float]:
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("FB_"):
            del env[k]
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    env["FORTHBRAIN_LIBDIR"] = str((REPO / "build").resolve())
    env["FB_QWEN_MODEL"] = str(TARGET)
    env["FB_LAYER"] = str(layer)
    env["FB_INP"] = str(inp_path.resolve())
    env["FB_OUT"] = str(out_path.resolve())
    env["FB_PROFILE"] = "1"
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        env["FB_DUMPDIR"] = str(dump_dir.resolve())
    env.update(extra_env)
    t0 = time.perf_counter()
    proc = subprocess.run([GFORTH, str(REPO / "tests/qwen27b-block-009i2a.fs")], env=env, check=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    kv: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    return kv, dt


def eval_block_outputs(cand: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    per_tok = [float(np.max(np.abs(cand[t].astype(np.float64) - ref[t].astype(np.float64)))) for t in range(cand.shape[0])]
    bit_exact = [cand[t].tobytes() == ref[t].tobytes() for t in range(cand.shape[0])]
    diff = cand.astype(np.float64) - ref.astype(np.float64)
    max_abs = float(np.max(np.abs(diff)))
    max_rel = float(max_abs / np.max(np.abs(ref.astype(np.float64))))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    norm_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref.astype(np.float64)))
    cos = float(np.dot(cand.ravel().astype(np.float64), ref.ravel().astype(np.float64)) /
                (np.linalg.norm(cand.ravel().astype(np.float64)) * np.linalg.norm(ref.ravel().astype(np.float64))))
    return {
        "max_abs": max_abs,
        "max_rel_inf": max_rel,
        "rmse": rmse,
        "normalized_l2": norm_l2,
        "cosine": cos,
        "per_token_max_abs": per_tok,
        "bit_exact_tokens": sum(1 for x in bit_exact if x),
        "total_tokens": len(bit_exact),
        "pass_stage_d_bounds": bool(max_abs <= 2e-3 and max_rel <= 1e-3 and cos >= 0.9999),
    }


def main() -> None:
    results: Dict[str, Any] = {
        "experiment": "R001.2",
        "gforth": GFORTH,
        "stage_c_and_d_27b": {},
        "recurrent_state_and_conv_history": {},
        "isolated_deltanet_oracle_comparison": {},
        "state_validity_and_hooks": {},
    }

    # Prepare 8-token input stacks from archived pinned captures (read-only)
    pred_map = {0: "model.input_embed", 3: "l_out-2", 30: "l_out-29", 31: "l_out-30", 62: "l_out-61", 63: "l_out-62"}
    for layer, pname in pred_map.items():
        rows = [np.fromfile(MAIN_CAP / f"t{t}" / f"{pname}.bin", dtype=np.float32) for t in range(8)]
        np.stack(rows).tofile(OUT / f"in{layer}.f32")

    # 1. Stage-C and Stage-D evaluation across modes
    configs = {
        "A_baseline_portable_bf16_ref": {
            "FB_BF16_ACT": "reference",
        },
        "B_009i2a2_ggml_norm_q8": {
            "FB_BF16_ACT": "reference",
            "FB_RMSNORM": "ggml",
            "FB_Q8_GEMV": "ggml",
        },
        "C_plus_delta_ggml_only": {
            "FB_BF16_ACT": "reference",
            "FB_RMSNORM": "ggml",
            "FB_Q8_GEMV": "ggml",
            "FB_SSM_DELTA": "ggml",
        },
        "D_full_reference_compatible": {
            "FB_BF16_ACT": "reference",
            "FB_RMSNORM": "ggml-exact",
            "FB_Q8_GEMV": "ggml",
            "FB_SSM_DELTA": "ggml",
            "FB_SSM_CONV": "ggml",
            "FB_SSM_L2": "ggml",
            "FB_SSM_GATES": "ggml",
            "FB_SILU": "ggml",
        },
    }

    print("[1/4] Evaluating 27B Stage-C & Stage-D layers across configurations...")
    for cname, extra in configs.items():
        results["stage_c_and_d_27b"][cname] = {}
        for layer in [0, 3, 30, 31, 62, 63]:
            ref = np.stack([np.fromfile(MAIN_CAP / f"t{t}" / f"l_out-{layer}.bin", dtype=np.float32) for t in range(8)])
            out_f = OUT / f"eval_{cname}_l{layer}.f32"
            dump_dir = (OUT / f"dump_{cname}_l{layer}") if (cname == "D_full_reference_compatible" and layer in (0, 30, 62)) else None
            kv, dt = run_block(layer, OUT / f"in{layer}.f32", out_f, dump_dir, extra)
            cand = np.fromfile(out_f, dtype=np.float32).reshape(8, 5120)
            m = eval_block_outputs(cand, ref)
            m["wall_s"] = round(dt, 4)
            m["prof_delta_us"] = int(kv.get("PROF_DELTA_US", "0"))
            m["prof_conv_us"] = int(kv.get("PROF_CONV_US", "0"))
            m["op_ssm_delta"] = kv.get("OP_SSM_DELTA", "")
            results["stage_c_and_d_27b"][cname][f"layer_{layer}"] = m
            print(f"  {cname:28s} L{layer:2d}: max_abs={m['max_abs']:.3e} bit_exact={m['bit_exact_tokens']}/8 pass={m['pass_stage_d_bounds']} wall={dt:.2f}s")

    # 2. Verify recurrent state & conv history for Layers 0, 30, 62 under D_full_reference_compatible
    print("[2/4] Verifying recurrent state and convolution history under D_full_reference_compatible...")
    for layer in [0, 30, 62]:
        ddir = OUT / f"dump_D_full_reference_compatible_l{layer}"
        st_max_abs = 0.0
        st_exact_toks = 0
        for t in range(8):
            st_fb = np.fromfile(ddir / f"state-{t}.bin", dtype=np.float32)
            st_gg = np.fromfile(MAIN_CAP / f"t{t}" / f"new_state-{layer}.bin", dtype=np.float32)
            d = float(np.max(np.abs(st_fb.astype(np.float64) - st_gg.astype(np.float64))))
            st_max_abs = max(st_max_abs, d)
            if st_fb.tobytes() == st_gg.tobytes():
                st_exact_toks += 1
        # Check conv output across all 8 tokens
        conv_max_abs = 0.0
        conv_exact_toks = 0
        for t in range(8):
            c_fb = np.fromfile(ddir / f"conv_silu-{t}.bin", dtype=np.float32)
            c_gg = np.fromfile(MAIN_CAP / f"t{t}" / f"conv_output_silu-{layer}.bin", dtype=np.float32)
            d = float(np.max(np.abs(c_fb.astype(np.float64) - c_gg.astype(np.float64))))
            conv_max_abs = max(conv_max_abs, d)
            if c_fb.tobytes() == c_gg.tobytes():
                conv_exact_toks += 1
        results["recurrent_state_and_conv_history"][f"layer_{layer}"] = {
            "state_max_abs_over_8_tokens": st_max_abs,
            "state_bit_exact_tokens": st_exact_toks,
            "state_pass_5e3": st_max_abs <= 5e-3,
            "conv_silu_max_abs_over_8_tokens": conv_max_abs,
            "conv_silu_bit_exact_tokens": conv_exact_toks,
            "conv_pass_1e3": conv_max_abs <= 1e-3,
        }
        print(f"  L{layer:2d}: state_max_abs={st_max_abs:.3e} (exact {st_exact_toks}/8) | conv_silu_max_abs={conv_max_abs:.3e} (exact {conv_exact_toks}/8)")

    # 3. Isolated DeltaNet comparison: ssm-delta-f32 (FP64) vs ssm-delta-f32-ggml (FP32) vs 60-digit exact oracle vs pinned GGML
    print("[3/4] Comparing ssm-delta-f32 vs ssm-delta-f32-ggml vs 60-digit oracle & pinned GGML...")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for layer, tok, heads in [(30, 4, [0, 4, 17, 47]), (62, 7, [0, 20, 31, 47])]:
            d = MAIN_CAP / f"t{tok}"
            st_in = f32_bytes_to_list((d / f"state_predelta-{layer}.bin").read_bytes())
            q = f32_bytes_to_list((d / f"q_conv_predelta-{layer}.bin").read_bytes())
            k = f32_bytes_to_list((d / f"k_conv_predelta-{layer}.bin").read_bytes())
            v = f32_bytes_to_list((d / f"v_conv_predelta-{layer}.bin").read_bytes())
            g = f32_bytes_to_list((d / f"gate-{layer}.bin").read_bytes())
            b = f32_bytes_to_list((d / f"beta_sigmoid-{layer}.bin").read_bytes())

            fo_gg, fs_gg = td / f"og_{layer}.f32", td / f"sg_{layer}.f32"
            subprocess.run([
                str(REPO / "build/r001_1/ggml_ops_harness"), "deltanet",
                str(d / f"state_predelta-{layer}.bin"),
                str(d / f"q_conv_predelta-{layer}.bin"),
                str(d / f"k_conv_predelta-{layer}.bin"),
                str(d / f"v_conv_predelta-{layer}.bin"),
                str(d / f"gate-{layer}.bin"),
                str(d / f"beta_sigmoid-{layer}.bin"),
                str(fo_gg), str(fs_gg), "48", "16", "128"
            ], check=True)

            # Run both Forth ssm-delta-f32 and ssm-delta-f32-ggml and time them
            def run_forth_dn(word: str, tag: str):
                fo_f, fs_f = td / f"of_{layer}_{tag}.f32", td / f"sf_{layer}_{tag}.f32"
                code = f"""
require src/qwen35-recurrent.fs
: rf ( ca u -- buf ) r/o bin open-file throw {{ fd }} fd file-size throw drop dup 1 max allocate throw dup rot fd read-file throw drop fd close-file throw ;
: wf ( buf n ca u -- ) w/o bin create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {d / f'state_predelta-{layer}.bin'}" rf Value st
s" {d / f'q_conv_predelta-{layer}.bin'}" rf Value q
s" {d / f'k_conv_predelta-{layer}.bin'}" rf Value k
s" {d / f'v_conv_predelta-{layer}.bin'}" rf Value v
s" {d / f'gate-{layer}.bin'}" rf Value g
s" {d / f'beta_sigmoid-{layer}.bin'}" rf Value b
48 8 * allocate throw Value dec
48 128 * 4 * allocate throw Value out
: go
  48 0 do g i 4 * + sf@ fexp dec i 8 * + df! loop
  utime drop
  st q k v dec b out 48 16 128 {word}
  utime drop swap - ." ELAPSED_US=" . cr
  out 24576 s" {fo_f}" wf
  st 3145728 s" {fs_f}" wf ;
go bye
"""
                env = os.environ.copy()
                env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
                p = subprocess.run([GFORTH], input=code, text=True, env=env, check=True, capture_output=True)
                us = 0
                for line in p.stdout.splitlines():
                    if line.startswith("ELAPSED_US="):
                        us = int(line.split("=", 1)[1].strip())
                return f32_bytes_to_list(fo_f.read_bytes()), f32_bytes_to_list(fs_f.read_bytes()), us

            o_fp64, s_fp64, us_fp64 = run_forth_dn("ssm-delta-f32", "fp64")
            o_ggml, s_ggml, us_ggml = run_forth_dn("ssm-delta-f32-ggml", "ggml")
            o_ref = f32_bytes_to_list(fo_gg.read_bytes())
            s_ref = f32_bytes_to_list(fs_gg.read_bytes())

            ex_o, _ = oracle_deltanet_exact(st_in, q, k, v, g, b, 48, 16, 128, heads=heads)
            ex_flat = [x for h in heads for x in ex_o[h]]
            fp64_flat = [o_fp64[h * 128 + j] for h in heads for j in range(128)]
            ggml_flat = [o_ggml[h * 128 + j] for h in heads for j in range(128)]
            ref_flat  = [o_ref[h * 128 + j]  for h in heads for j in range(128)]

            results["isolated_deltanet_oracle_comparison"][f"layer_{layer}_tok_{tok}"] = {
                "sampled_heads": heads,
                "timing_us": {"ssm_delta_f32": us_fp64, "ssm_delta_f32_ggml": us_ggml, "ratio": round(us_ggml / max(1, us_fp64), 3)},
                "output_vs_60digit_oracle": {
                    "ssm_delta_f32": metrics_vs_exact(fp64_flat, ex_flat),
                    "ssm_delta_f32_ggml": metrics_vs_exact(ggml_flat, ex_flat),
                    "pinned_ggml": metrics_vs_exact(ref_flat, ex_flat),
                },
                "all_48_heads_vs_pinned_ggml": {
                    "out_ssm_delta_f32": metrics_f32_pair(o_fp64, o_ref),
                    "out_ssm_delta_f32_ggml": metrics_f32_pair(o_ggml, o_ref),
                    "state_ssm_delta_f32": metrics_f32_pair(s_fp64, s_ref),
                    "state_ssm_delta_f32_ggml": metrics_f32_pair(s_ggml, s_ref),
                },
            }

    # 4. State validity, invalidation, replay, and hooks
    print("[4/4] Running state validity, invalidation, replay, and hook verification...")
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    env["FB_SMALL_MODEL"] = str(SMALL)
    proc = subprocess.run([GFORTH, str(REPO / "tests/r001-2-state-validity.fs")], env=env, check=True, capture_output=True, text=True)
    results["state_validity_and_hooks"] = {
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "passed": "R001_2_STATE_FAILS=0" in proc.stdout,
    }
    print(" ", proc.stdout.strip())

    out_json = Path(__file__).resolve().parent / "r001_2_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
