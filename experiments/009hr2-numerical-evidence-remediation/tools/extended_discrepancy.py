#!/usr/bin/env python3
"""Bounded re-evaluation of review finding F03 on the 19-position workload."""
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

from oracle_009hr2 import metrics, quantize_q8_0  # noqa: E402

SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
CAP = ROOT / "build" / "scratch-009h" / "discrepancy" / "llama_cap19"
REFERENCE_LOGITS = CAP / "result_output.bin"
DRIVER19 = HERE / "rmsnorm19-009hr2.fs"
DRIVER_BLOCK = ROOT / "tests" / "qwen35-recurrent-009f.fs"
BUILD = ROOT / "build"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
TOKENS = [248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068,
          271, 248069, 271, 9419, 0, 2500, 628, 353, 1438]
COS_TOL = 0.9995
ABS_TOL = 0.5
REL_TOL = 0.03


def base_env(native: bool) -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES",
                      "FORTHBRAIN_PORTABLE_CORE", "FB_RMSNORM", "FB_OUT"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    if native:
        e["FORTHBRAIN_LIBDIR"] = str(BUILD)
    else:
        e["FORTHBRAIN_PORTABLE_CORE"] = "1"
    return e


def mode_metrics(logits, ref):
    per_pos = []
    global_ref_max = float(np.max(np.abs(ref.astype(np.float64))))
    for t in range(len(logits)):
        m = metrics(logits[t], ref[t])
        m["position"] = t
        m["top1"] = int(np.argmax(logits[t]))
        m["ref_top1"] = int(np.argmax(ref[t]))
        m["top5_set_equal"] = set(np.argsort(-logits[t])[:5].tolist()) == set(
            np.argsort(-ref[t])[:5].tolist())
        m["abs_gt_0_5"] = bool(m["max_abs"] > ABS_TOL)
        m["rel_gt_0_03"] = bool(m["max_rel"] > REL_TOL)
        m["cos_lt_0_9995"] = bool(m["cosine"] < COS_TOL)
        per_pos.append(m)
    return {
        "top1": int(sum(m["top1"] == m["ref_top1"] for m in per_pos)),
        "top5_set": int(sum(m["top5_set_equal"] for m in per_pos)),
        "max_abs": max(m["max_abs"] for m in per_pos),
        "max_rel": max(m["max_rel"] for m in per_pos),
        "min_cosine": min(m["cosine"] for m in per_pos),
        "max_rel_global_denominator": (max(m["max_abs"] for m in per_pos) / global_ref_max
                                       if global_ref_max else 0.0),
        "top5_set_failure_positions": [m["position"] for m in per_pos
                                       if not m["top5_set_equal"]],
        "abs_gt_0_5_positions": [m["position"] for m in per_pos if m["abs_gt_0_5"]],
        "rel_gt_0_03_positions": [m["position"] for m in per_pos if m["rel_gt_0_03"]],
        "cos_lt_0_9995_positions": [m["position"] for m in per_pos if m["cos_lt_0_9995"]],
        "per_position": per_pos,
    }


def run_mode(name: str, native: bool, ggml: bool, work: Path) -> np.ndarray:
    out = work / f"logits-{name}.bin"
    e = base_env(native)
    e["FB_RMSNORM"] = "ggml" if ggml else "portable"
    e["FB_OUT"] = str(out)
    p = subprocess.run([GFORTH, str(DRIVER19)], cwd=ROOT, env=e,
                       capture_output=True, text=True, timeout=900)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise RuntimeError(f"mode {name} failed\n{text[-4000:]}")
    (work / f"logits-{name}.log").write_text(text)
    return np.fromfile(out, "<f4").reshape(len(TOKENS), -1)


def trace_layer0(work: Path) -> dict:
    cap19 = work / "cap19step"
    cap19.mkdir()
    e_cap = dict(os.environ)
    e_cap["LLAMA_CAP_STEP"] = "1"
    pc = subprocess.run([str(ROOT / "build" / "llama-capture-qwen35"), str(SMALL),
                         str(cap19), "0", "0", *[str(t) for t in TOKENS]],
                        cwd=ROOT, env=e_cap, capture_output=True, text=True, timeout=900)
    if pc.returncode != 0:
        raise RuntimeError(f"step capture failed\n{pc.stderr[-3000:]}")
    inp = np.stack([np.fromfile(cap19 / f"t{t}" / "model.input_embed.bin", "<f4")
                    for t in range(len(TOKENS))]).astype("<f4")
    ip = work / "embed19.f32"; inp.tofile(ip)
    dump = work / "layer0"; dump.mkdir()
    e = base_env(native=False)
    e.update({"FB_QWEN_MODEL": str(SMALL), "FB_LAYER": "0", "FB_INP": str(ip),
              "FB_OUT": str(work / "layer0-out.bin"), "FB_DUMPDIR": str(dump)})
    p = subprocess.run([GFORTH, str(DRIVER_BLOCK)], cwd=ROOT, env=e,
                       capture_output=True, text=True, timeout=600)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise RuntimeError(f"layer0 trace failed\n{text[-4000:]}")

    def forth_stack(prefix):
        return np.stack([np.fromfile(dump / f"{prefix}-{t}.bin", "<f4")
                         for t in range(len(TOKENS))]).astype("<f4")

    def cap_stack(prefix):
        fname = prefix + (".bin" if prefix in ("model.input_embed", "result_output", "result_norm")
                          else "-0.bin")
        return np.stack([np.fromfile(cap19 / f"t{t}" / fname, "<f4")
                         for t in range(len(TOKENS))]).astype("<f4")

    stages = [
        ("attn_norm", "attn_norm", "attn_norm"),
        ("qkv", "linear_attn_qkv_mixed", "qkv"),
        ("conv_output", "conv_output_silu", "conv_silu"),
        ("q", "q_conv_predelta", "q"),
        ("k", "k_conv_predelta", "k"),
        ("v", "v_conv_predelta", "v"),
        ("recurrent_output", "attn_output", "attn"),
        ("gated", "final_output", "gated"),
        ("linear_attn_out", "linear_attn_out", "out"),
    ]
    table = {}
    table["model.input_embed"] = metrics(inp, cap_stack("model.input_embed"))
    for site, cap_prefix, forth_prefix in stages:
        ref = cap_stack(cap_prefix)
        got = forth_stack(forth_prefix)
        table[site] = metrics(got, ref)
        table[site]["per_token_max_abs"] = [
            float(np.max(np.abs(got[t].astype(np.float64) - ref[t].astype(np.float64))))
            for t in range(len(TOKENS))]
    block_out = np.fromfile(work / "layer0-out.bin", "<f4").reshape(len(TOKENS), -1)
    table["block_output"] = metrics(block_out, cap_stack("l_out"))
    # Batch-vs-step reference agreement on the logits rows.
    batch_logits = np.fromfile(REFERENCE_LOGITS, "<f4").reshape(len(TOKENS), -1)
    step_logits = np.stack([np.fromfile(cap19 / f"t{t}" / "result_output.bin", "<f4")
                            for t in range(len(TOKENS))]).astype("<f4")
    table["llama_batch_vs_step_logits"] = metrics(step_logits, batch_logits)

    # Quantization boundary at token 9, layer 0 attn_norm, block 21.
    xnorm_got = forth_stack("attn_norm")[9]
    xnorm_ref = cap_stack("attn_norm")[9]
    b_ref = xnorm_ref[21 * 32:22 * 32]
    b_got = xnorm_got[21 * 32:22 * 32]
    lane_ref = int(np.argmax(np.abs(b_ref)))
    lane_got = int(np.argmax(np.abs(b_got)))
    d_ref = np.float32(np.max(np.abs(b_ref)) / np.float32(127.0))
    d_got = np.float32(np.max(np.abs(b_got)) / np.float32(127.0))
    def q_with_scale(block, d):
        ident = np.float32(1.0 / d) if d != 0 else np.float32(0.0)
        return np.clip(np.rint(block * ident), -127, 127).astype(np.int8)
    q_ref = q_with_scale(b_ref, d_ref)
    q_got_scale = q_with_scale(b_ref, d_got)
    boundary = {
        "token": 9, "layer": 0, "tensor": "blk.0.attn_norm", "block": 21,
        "lane_of_block_amax_ref": lane_ref,
        "lane_of_block_amax_got": lane_got,
        "global_index_of_block_amax_ref": 21 * 32 + lane_ref,
        "global_index_of_block_amax_got": 21 * 32 + lane_got,
        "ref_amax": float(b_ref[lane_ref]),
        "got_amax": float(b_got[lane_got]),
        "ref_amax_bits": hex(int(b_ref[lane_ref].view(np.uint32))),
        "got_amax_bits": hex(int(b_got[lane_got].view(np.uint32))),
        "f16_scale_ref": int(d_ref.astype(np.float16).view(np.uint16)),
        "f16_scale_got": int(d_got.astype(np.float16).view(np.uint16)),
        "f16_scale_ref_hex": hex(int(d_ref.astype(np.float16).view(np.uint16))),
        "f16_scale_got_hex": hex(int(d_got.astype(np.float16).view(np.uint16))),
        "scale_changed": bool(d_ref.astype(np.float16) != d_got.astype(np.float16)),
        "qs_diffs_using_each_scale_on_reference_block": int(np.count_nonzero(q_ref != q_got_scale)),
        "claimed_element_672": {
            "ref_value": float(b_ref[0]),
            "got_value": float(b_got[0]),
            "ref_bits": hex(int(b_ref[0].view(np.uint32))),
            "got_bits": hex(int(b_got[0].view(np.uint32))),
            "differs": bool(b_ref[0] != b_got[0]),
            "is_block_amax_ref": bool(lane_ref == 0),
            "is_block_amax_got": bool(lane_got == 0),
        },
        "differing_lanes_in_block": sorted((np.where(b_ref != b_got)[0] + 21 * 32).tolist()),
        "differing_lanes_in_row": int(np.count_nonzero(xnorm_ref != xnorm_got)),
        "blocks_with_scale_change": 0,
        "blocks_with_qs_change": 0,
    }
    for blk in range(32):
        br = xnorm_ref[blk * 32:(blk + 1) * 32]
        bg = xnorm_got[blk * 32:(blk + 1) * 32]
        dr = np.float32(np.max(np.abs(br)) / np.float32(127.0))
        dg = np.float32(np.max(np.abs(bg)) / np.float32(127.0))
        sr = dr.astype(np.float16).view(np.uint16)
        sg = dg.astype(np.float16).view(np.uint16)
        if sr != sg:
            boundary["blocks_with_scale_change"] += 1
            if np.count_nonzero(q_with_scale(br, dr) != q_with_scale(br, dg)):
                boundary["blocks_with_qs_change"] += 1
    packed = {}
    for width in (1024, 3584):
        data = {name: np.fromfile(ROOT / "build" / "scratch-009h" / "discrepancy"
                                 / f"ident_k{width}_{name}.q8", "u1").reshape(-1, 34)
                for name in ("port", "neon", "ggml")}
        packed[str(width)] = {
            "blocks": int(len(data["port"])),
            "portable_vs_neon_byte_diffs": int(np.count_nonzero(data["port"] != data["neon"])),
            "portable_vs_ggml_byte_diffs": int(np.count_nonzero(data["port"] != data["ggml"])),
        }
    return {"layer0_trace": table, "quantization_boundary": boundary,
            "archived_packed_rows": packed}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=None)
    args = ap.parse_args()
    work = args.workdir or Path(tempfile.mkdtemp(prefix="009hr2-f03-"))
    work.mkdir(parents=True, exist_ok=True)
    ref = np.fromfile(REFERENCE_LOGITS, "<f4").reshape(len(TOKENS), -1)
    ref_hash = hashlib.sha256(REFERENCE_LOGITS.read_bytes()).hexdigest()
    modes = {}
    raw = {}
    for name, native, ggml in [
            ("fully_portable_default", False, False),
            ("fully_portable_ggml_rmsnorm", False, True),
            ("native_default", True, False),
            ("native_ggml_rmsnorm", True, True)]:
        logits = run_mode(name, native, ggml, work)
        raw[name] = logits
        modes[name] = mode_metrics(logits, ref)

    traces = trace_layer0(work)
    top = modes["fully_portable_default"]["max_abs"]
    pct = lambda before, after: 100.0 * (before - after) / before if before else 0.0
    summary = {
        "portable_default_minus_native": top - modes["native_default"]["max_abs"],
        "portable_default_to_native_percent": pct(top, modes["native_default"]["max_abs"]),
        "portable_default_to_ggml_portable_percent": pct(
            top, modes["fully_portable_ggml_rmsnorm"]["max_abs"]),
        "native_default_to_native_ggml_percent": pct(
            modes["native_default"]["max_abs"], modes["native_ggml_rmsnorm"]["max_abs"]),
    }
    archived = {}
    for mode_name, adir in [
            ("fully_portable_default", "s19_A_portable"),
            ("native_default", "s19_C_q8_f16_native_1w")]:
        a = raw[mode_name]
        b = np.fromfile(ROOT / "build" / "scratch-009h" / "discrepancy" / adir
                        / "logits.bin", "<f4").reshape(len(TOKENS), -1)
        archived[mode_name] = {
            "archive_directory": adir,
            "byte_equal": bool(a.tobytes() == b.tobytes()),
            "max_abs": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
        }
    out = {
        "experiment": "009HR.2",
        "archived_rerun_equivalence": archived,
        "workload": "archived 19-position teacher-forced chat sequence",
        "tokens": TOKENS,
        "pinned_reference": {
            "revision": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
            "result_output_sha256": ref_hash,
            "shape": list(ref.shape),
        },
        "modes": modes,
        "mode_summary": {
            name: {k: v for k, v in m.items() if k != "per_position"}
            for name, m in modes.items()
        },
        "percentages": summary,
        "layer0_first_divergence": traces["layer0_trace"],
        "quantization_boundary": traces["quantization_boundary"],
        "archived_packed_rows": traces["archived_packed_rows"],
        "portable_vs_ggml_native_per_position_max_abs": [
            float(np.max(np.abs(raw["native_default"][t].astype(np.float64)
                                - raw["native_ggml_rmsnorm"][t].astype(np.float64))))
            for t in range(len(TOKENS))
        ],
        "interpretation": {
            "directly_observed": [
                "All four modes match pinned top-1 at 19/19 positions.",
                "Every mode has absolute-error and cosine breaches on this extended workload.",
                "Portable and native default RMSNorm first differ from the capture at layer-0 attn_norm.",
                "The layer-0 token-9 block-21 binary16 scale flips between the captured arithmetic and the portable default.",
            ],
            "demonstrated_causal": [
                "Using the captured arithmetic's scale changes at least one quantized lane in that block.",
                "Replacing only the RMSNorm rounding mode changes downstream logits substantially.",
            ],
            "hypotheses": [
                "Chaotic amplification of discrete Q8_0 and fp16(d) boundaries explains the late-position spread; the bounded layer-0 evidence does not attribute every late-position error quantitatively.",
            ],
            "unresolved": [
                "No full causal attribution from the token-9 scale flip to the position-10 logit spike.",
                "The absolute-error and cosine acceptance failures at extended positions remain.",
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["mode_summary"], indent=2))
    print(json.dumps(summary, indent=2))
    print(json.dumps(out["quantization_boundary"], indent=2))
    if not args.workdir:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
