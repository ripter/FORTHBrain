#!/usr/bin/env python3
"""Validate captured recurrent inputs, histories, and portable/native equality.

Uses the pinned llama.cpp fe14cad5 capture tool on Qwen3.5-0.8B, feeds the
actual preceding-layer hidden states to the FORTHBrain recurrent driver, and
compares portable FORTHBrain against the pinned reference and native FORTHBrain
against portable FORTHBrain on identical inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from oracle_009hr2 import metrics  # noqa: E402
from tests.gguf_ref import parse_gguf_independent  # noqa: E402

SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
SMALL_SHA = "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"
CAPTURE = ROOT / "build" / "llama-capture-qwen35"
DRIVER = ROOT / "tests" / "qwen35-recurrent-009f.fs"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
BUILD = ROOT / "build"
TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 13, 21251, 1814,
          11, 411, 369, 264, 1228, 314, 279, 1167, 16451, 1558, 13]
EXTRA = 13
LAYERS = [0, 4, 17, 22]

STAGES = [
    # json site, pinned capture prefix, FORTHBrain dump prefix
    ("attn_norm", "attn_norm", "attn_norm"),
    ("qkv", "linear_attn_qkv_mixed", "qkv"),
    ("z", "z", "z"),
    ("beta", "beta_sigmoid", "beta"),
    ("alpha", "alpha", "alpha"),
    ("gate", "gate", "gate"),
    ("conv_output", "conv_output_silu", "conv_silu"),
    ("q", "q_conv_predelta", "q"),
    ("k", "k_conv_predelta", "k"),
    ("v", "v_conv_predelta", "v"),
    ("recurrent_output", "attn_output", "attn"),
    ("gated", "final_output", "gated"),
    ("linear_attn_out", "linear_attn_out", "out"),
]


def gforth_env() -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    e["FORTHBRAIN_LIBDIR"] = str(BUILD)
    return e


def run_driver(layer: int, inp: Path, out: Path, dump: Path, native: bool) -> str:
    e = gforth_env()
    e.update({"FB_QWEN_MODEL": str(SMALL), "FB_LAYER": str(layer),
              "FB_INP": str(inp), "FB_OUT": str(out), "FB_DUMPDIR": str(dump)})
    e.pop("FB_SSM_NATIVE", None)
    if native:
        e["FB_SSM_NATIVE"] = "1"
    p = subprocess.run([GFORTH, str(DRIVER)], cwd=ROOT, env=e,
                       capture_output=True, text=True, timeout=600)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise RuntimeError(f"layer {layer} native={native} failed\n{text[-4000:]}")
    return text


def capture_all(workdir: Path) -> Path:
    cap = workdir / "capture"
    cap.mkdir(parents=True, exist_ok=True)
    e = dict(os.environ)
    e["LLAMA_CAP_STEP"] = "1"
    p = subprocess.run([str(CAPTURE), str(SMALL), str(cap), "0",
                        ",".join(str(v) for v in LAYERS),
                        *[str(t) for t in TOKENS + [EXTRA]]],
                       cwd=ROOT, env=e, capture_output=True, text=True, timeout=1200)
    if p.returncode != 0:
        raise RuntimeError(f"capture failed\n{p.stderr[-4000:]}")
    (workdir / "capture.log").write_text(p.stdout + p.stderr)
    return cap


def slot_of(layer: int) -> int:
    return layer - (layer + 1) // 4


def compare_stack(got: list[np.ndarray], ref: list[np.ndarray]) -> dict:
    return metrics(np.stack(got), np.stack(ref))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=None)
    args = ap.parse_args()
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="009hr2-capture-"))
    workdir.mkdir(parents=True, exist_ok=True)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    digest = hashlib.sha256()
    with open(SMALL, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SMALL_SHA:
        raise SystemExit("reference Brain SHA256 mismatch")

    info = parse_gguf_independent(SMALL)
    kv = {k: v[1] for k, v in info.kv.items()}
    sk = kv["qwen35.ssm.state_size"]
    nk = kv["qwen35.ssm.group_count"]
    nv = kv["qwen35.ssm.time_step_rank"]
    kernel = kv["qwen35.ssm.conv_kernel"]
    conv_dim = 2 * sk * nk + sk * nv
    rec_layer = nv * sk * sk
    conv_layer = conv_dim * (kernel - 1)

    cap = capture_all(workdir)
    layers = {}
    for layer in LAYERS:
        slot = slot_of(layer)
        d = workdir / f"layer{layer}"
        d.mkdir()
        inp_name = "model.input_embed" if layer == 0 else f"l_out-{layer - 1}"
        inp = np.stack([np.fromfile(cap / f"t{t}" / f"{inp_name}.bin", "<f4")
                        for t in range(len(TOKENS))]).astype("<f4")
        inp_path = d / "in.f32"; inp.tofile(inp_path)
        dumps = {}
        for native in (False, True):
            tag = "native" if native else "portable"
            dd = d / tag; dd.mkdir()
            text = run_driver(layer, inp_path, d / f"{tag}.bin", dd, native)
            dumps[tag] = dd
            (d / f"{tag}.log").write_text(text)

        ref = {}
        got_p = {}
        got_n = {}
        for site, prefix, forth_prefix in STAGES:
            ref_files = [cap / f"t{t}" / f"{prefix}-{layer}.bin" for t in range(len(TOKENS))]
            if site == "block_output":
                ref_vecs = [np.fromfile(p, "<f4") for p in ref_files]
            else:
                ref_vecs = [np.fromfile(p, "<f4") for p in ref_files]
            ref[site] = np.stack(ref_vecs).astype("<f4")
            got_p[site] = np.stack([np.fromfile(dumps["portable"] / f"{forth_prefix}-{t}.bin", "<f4")
                                    for t in range(len(TOKENS))]).astype("<f4")
            got_n[site] = np.stack([np.fromfile(dumps["native"] / f"{forth_prefix}-{t}.bin", "<f4")
                                    for t in range(len(TOKENS))]).astype("<f4")

        d_model = kv["qwen35.embedding_length"]
        ref["block_output"] = np.stack([
            np.fromfile(cap / f"t{t}" / f"l_out-{layer}.bin", "<f4")
            for t in range(len(TOKENS))]).astype("<f4")
        got_p["block_output"] = np.fromfile(d / "portable.bin", "<f4").reshape(
            len(TOKENS), d_model)
        got_n["block_output"] = np.fromfile(d / "native.bin", "<f4").reshape(
            len(TOKENS), d_model)

        # Recurrent state after every token (capture new_state-t is post-step t).
        ref_state = [np.fromfile(cap / f"t{t}" / f"new_state-{layer}.bin", "<f4")
                     for t in range(len(TOKENS))]
        got_p_state = []
        got_n_state = []
        for t in range(len(TOKENS)):
            a = np.fromfile(dumps["portable"] / f"state-{t}.bin", "<f4")
            b = np.fromfile(dumps["native"] / f"state-{t}.bin", "<f4")
            got_p_state.append(a[slot * rec_layer:(slot + 1) * rec_layer].copy())
            got_n_state.append(b[slot * rec_layer:(slot + 1) * rec_layer].copy())

        # Complete convolution history: conv_states at t+1 is history after step t.
        ref_conv = []
        got_p_conv = []
        got_n_conv = []
        for t in range(len(TOKENS)):
            ref_conv.append(np.fromfile(cap / f"t{t + 1}" / f"conv_states-{layer}.bin", "<f4"))
            a = np.fromfile(dumps["portable"] / f"conv_state-{t}.bin", "<f4")
            b = np.fromfile(dumps["native"] / f"conv_state-{t}.bin", "<f4")
            got_p_conv.append(a[slot * conv_layer:(slot + 1) * conv_layer].copy())
            got_n_conv.append(b[slot * conv_layer:(slot + 1) * conv_layer].copy())

        layer_rec = {
            "layer": layer,
            "slot": slot,
            "preceding_input": inp_name,
            "tokens": len(TOKENS),
            "conv_dim": conv_dim,
            "kernel": kernel,
            "conv_history_elements_per_layer": conv_layer,
            "recurrent_elements_per_layer": rec_layer,
            "portable_vs_pinned": {},
            "native_vs_portable": {},
            "state": {},
            "conv_history": {},
        }
        for site in [s[0] for s in STAGES] + ["block_output"]:
            layer_rec["portable_vs_pinned"][site] = metrics(got_p[site], ref[site])
            layer_rec["native_vs_portable"][site] = metrics(got_n[site], got_p[site])
            layer_rec["portable_vs_pinned"][site]["per_position_max_abs"] = [
                float(np.max(np.abs(got_p[site][t].astype(np.float64)
                                    - ref[site][t].astype(np.float64))))
                for t in range(len(TOKENS))]
        layer_rec["state"]["vs_pinned"] = metrics(np.stack(got_p_state), np.stack(ref_state))
        layer_rec["state"]["native_vs_portable"] = metrics(np.stack(got_n_state),
                                                           np.stack(got_p_state))
        layer_rec["state"]["vs_pinned_per_token_max_abs"] = [
            float(np.max(np.abs(got_p_state[t].astype(np.float64)
                                - ref_state[t].astype(np.float64))))
            for t in range(len(TOKENS))]
        layer_rec["conv_history"]["vs_pinned"] = metrics(np.stack(got_p_conv),
                                                         np.stack(ref_conv))
        layer_rec["conv_history"]["native_vs_portable"] = metrics(np.stack(got_n_conv),
                                                                  np.stack(got_p_conv))
        layer_rec["conv_history"]["final_committed_vs_pinned"] = metrics(
            got_p_conv[-1], ref_conv[-1])
        layer_rec["conv_history"]["vs_pinned_per_token_max_abs"] = [
            float(np.max(np.abs(got_p_conv[t].astype(np.float64)
                                - ref_conv[t].astype(np.float64))))
            for t in range(len(TOKENS))]
        layers[str(layer)] = layer_rec
        print(f"layer {layer}: block_out_vs_pinned="
              f"{layer_rec['portable_vs_pinned']['block_output']['max_abs']:.3e} "
              f"state_vs_pinned={layer_rec['state']['vs_pinned']['max_abs']:.3e} "
              f"conv_final_vs_pinned="
              f"{layer_rec['conv_history']['final_committed_vs_pinned']['max_abs']:.3e} "
              f"native_state_bytes="
              f"{layer_rec['state']['native_vs_portable']['byte_diff_elements']}")

    common = {
        "experiment": "009HR.2",
        "reference_brain": {"path": str(SMALL), "sha256": SMALL_SHA},
        "pinned_llama_cpp": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "tokens": TOKENS,
        "extra_token_for_final_conv_state": EXTRA,
        "layers": LAYERS,
        "positions": len(TOKENS),
        "capture_mode": "LLAMA_CAP_STEP=1, actual preceding-layer hidden states",
        "layers_data": layers,
    }
    (outdir / "recurrent-state-results.json").write_text(json.dumps({
        **common,
        "comparison": "portable FORTHBrain vs pinned llama.cpp; native vs portable",
        "state_and_outputs": {
            k: {
                "preceding_input": v["preceding_input"],
                "state_vs_pinned": v["state"]["vs_pinned"],
                "state_native_vs_portable": v["state"]["native_vs_portable"],
                "recurrent_output_vs_pinned": v["portable_vs_pinned"]["recurrent_output"],
                "gated_vs_pinned": v["portable_vs_pinned"]["gated"],
                "block_output_vs_pinned": v["portable_vs_pinned"]["block_output"],
                "state_per_token_max_abs_vs_pinned": v["state"]["vs_pinned_per_token_max_abs"],
                "deltanet_inputs_vs_pinned": {
                    name: v["portable_vs_pinned"][name]
                    for name in ("attn_norm", "q", "k", "v", "beta", "alpha", "gate")
                },
                "deltanet_inputs_native_vs_portable": {
                    name: v["native_vs_portable"][name]
                    for name in ("attn_norm", "q", "k", "v", "beta", "alpha", "gate")
                },
            } for k, v in layers.items()
        },
    }, indent=2) + "\n")
    (outdir / "convolution-history-results.json").write_text(json.dumps({
        **common,
        "comparison": "portable FORTHBrain vs pinned llama.cpp; native vs portable",
        "convolution": {
            k: {
                "preceding_input": v["preceding_input"],
                "conv_input_qkv_vs_pinned": v["portable_vs_pinned"]["qkv"],
                "conv_output_vs_pinned": v["portable_vs_pinned"]["conv_output"],
                "complete_history_vs_pinned": v["conv_history"]["vs_pinned"],
                "final_committed_history_vs_pinned": v["conv_history"]["final_committed_vs_pinned"],
                "history_native_vs_portable": v["conv_history"]["native_vs_portable"],
                "history_per_token_max_abs_vs_pinned": v["conv_history"]["vs_pinned_per_token_max_abs"],
            } for k, v in layers.items()
        },
    }, indent=2) + "\n")
    (outdir / "native-equivalence-results.json").write_text(json.dumps({
        **common,
        "comparison": "identical FORTHBrain inputs; native ARM64 boundaries vs portable Forth",
        "layers_data": {
            k: {
                "preceding_input": v["preceding_input"],
                "stages": v["native_vs_portable"],
                "state": v["state"]["native_vs_portable"],
                "conv_history": v["conv_history"]["native_vs_portable"],
            } for k, v in layers.items()
        },
    }, indent=2) + "\n")

    if not args.workdir:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
