"""Experiment 009I.2A.1 — BF16 activation-contract compatibility.

Reproduces the reported 009I.2A query/gate divergence, checks the exact pinned
GGML BF16 execution contract, validates the new explicit reference-compatible
mode (rounded F32 activations, BF16 weights), and repeats stage-C/stage-D block
acceptance on the actual Qwen3.8-27B target.

The historical precision-preserving mode remains the default and its 009I.2A
stage-C failure is recorded unchanged.  No acceptance bound is relaxed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config


import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.gguf_ref import parse_gguf_independent  # noqa: E402

TARGET = fb_config.qwen27b_model()
TARGET_SHA256 = "af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377"
TARGET_BYTES = 31_457_991_680
CAPTURE = ROOT / "build/llama-capture-qwen35"
BLOCK_DRIVER = ROOT / "tests/qwen27b-block-009i2a.fs"
PROBE_DRIVER = ROOT / "tests/qwen27b-bf16-probe-009i2a1.fs"
EDGE_DRIVER = ROOT / "tests/bf16-activation-009i2a1.fs"
STATE_DRIVER = ROOT / "tests/qwen27b-bf16-state-009i2a1.fs"
HARNESS_SRC = (ROOT / "experiments/009i2a1-bf16-activation-contract/tools/"
               "ggml_bf16_activation_check.c")
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
BUILD = ROOT / "build/009i2a1"
CAP = BUILD / "cap9"
REF = BUILD / "ref"
TOOLS = BUILD / "tools"
RUNS = BUILD / "runs"
HARNESS = TOOLS / "ggml_bf16_activation_check"

TOKENS = [760, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388]
SCORED = 8
REC_LAYERS = [0, 30, 62]
FULL_LAYERS = [3, 31, 63]
LAYERS = [0, 3, 30, 31, 62, 63]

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

FULL_STAGES = [
    ("xnorm", "attn_norm"), ("qg", "Qcur_full"), ("gate", "gate_reshaped"),
    ("q", "Qcur"), ("k", "Kcur"), ("v", "Vcur"), ("attn", "attn_pregate"),
    ("gated", "attn_gated"), ("attnout", "attn_output"),
    ("res", "attn_residual"), ("post", "attn_post_norm"), ("up", "ffn_up"),
    ("ffngate", "ffn_gate"), ("swiglu", "ffn_swiglu"),
]
REC_STAGES = [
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


def have_reference() -> bool:
    return TARGET.exists() and CAPTURE.exists() and GFORTH is not None


def clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FB_")}
    for key in ("FORTHBRAIN_LIBDIR", "FORTHBRAIN_PORTABLE_CORE",
                "FORTHBRAIN_UPDATE_ARCHIVES"):
        env.pop(key, None)
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    return env


def run_forth(script: Path, **extra: str) -> str:
    env = clean_env()
    env.update({k: str(v) for k, v in extra.items()})
    proc = subprocess.run([GFORTH, str(script)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{script.name} failed rc={proc.returncode}\n{out[-5000:]}")
    return out


def parse_flags(text: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in text.splitlines():
        for part in line.replace("\t", " ").split():
            if "=" in part:
                k, v = part.split("=", 1)
                if k and k.replace("_", "").isalnum() and k.upper() == k:
                    info[k] = v
    return info


def metrics(got, ref) -> dict:
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    diff = np.abs(g - r)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float(diff.max() / max(float(np.abs(r).max()), 1e-30)),
        "cosine": float(np.dot(g, r) /
                        (np.linalg.norm(g) * np.linalg.norm(r) + 1e-300)),
        "bit_equal": bool(np.asarray(got, dtype="<f4").tobytes() ==
                          np.asarray(ref, dtype="<f4").tobytes()),
    }


def rms(a) -> float:
    return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def bf16_round_bits_py(x: np.ndarray) -> np.ndarray:
    b = np.asarray(x, dtype="<f4").view(np.uint32).astype(np.uint64)
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    out = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32)
    out = np.where(nan, ((b >> 16) | 64).astype(np.uint32), out)
    return out.astype(np.uint16)


def bf16_round_py(x: np.ndarray) -> np.ndarray:
    return bf16_expand(bf16_round_bits_py(x))


def bf16_expand(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def ensure_capture() -> None:
    if (CAP / "t8" / "conv_states-0.bin").exists():
        return
    CAP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["LLAMA_CAP_STEP"] = "1"
    subprocess.run([str(CAPTURE), str(TARGET), str(CAP), "0",
                    ",".join(str(l) for l in LAYERS),
                    *[str(t) for t in TOKENS]], check=True,
                   capture_output=True, env=env)


def build_harness() -> None:
    TOOLS.mkdir(parents=True, exist_ok=True)
    inc = ROOT / "build/pinned-ggml-source/ggml/include"
    lib = ROOT / "build/pinned-llama-build/bin"
    proc = subprocess.run(
        ["clang", "-O2", f"-I{inc}", str(HARNESS_SRC),
         f"-L{lib}", "-lggml-cpu", "-lggml-base",
         f"-Wl,-rpath,{lib}", "-o", str(HARNESS)],
        cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise unittest.SkipTest(f"cannot build pinned GGML harness: {proc.stderr[-2000:]}")


def extract_weights() -> dict[str, tuple[int, int, Path]]:
    REF.mkdir(parents=True, exist_ok=True)
    info = parse_gguf_independent(TARGET)
    by_name = {t.name: t for t in info.tensors}
    out: dict[str, tuple[int, int, Path]] = {}
    for name, m in [("blk.3.attn_q.weight", None),
                    ("blk.3.attn_k.weight", None),
                    ("blk.3.attn_v.weight", None),
                    ("output.weight", 4096)]:
        t = by_name[name]
        k = int(t.dims[0])
        rows = int(t.dims[1]) if m is None else m
        path = REF / f"{name}.{rows}rows.bf16"
        with open(TARGET, "rb") as f:
            f.seek(t.file_offset)
            raw = f.read(rows * k * 2)
        path.write_bytes(raw)
        out[name] = (rows, k, path)
    return out


def prepare_inputs() -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for layer in LAYERS:
        src = "model.input_embed" if layer == 0 else f"l_out-{layer - 1}"
        arr = np.stack([np.fromfile(CAP / f"t{t}" / f"{src}.bin", dtype="<f4")
                        for t in range(SCORED)])
        path = BUILD / f"in{layer}.f32"
        arr.tofile(path)
        paths[layer] = path
    return paths


def write_edge_vector() -> Path:
    patterns = [
        0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000,
        0xFFC00000, 0x7F800001, 0xFF800001, 0x00000001, 0x80000001,
        0x00000002, 0x00000003, 0x007FFFFF, 0x00800000, 0x00800001,
        0x3F800000, 0x3F800001, 0x3F800002, 0x3F807FFF, 0x3F808000,
        0x3F80FFFF, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F7F7FFF,
        0x7F7F8000, 0x7F7FFFFE, 0x33800000, 0x33800001, 0xB3800000,
        0x00400000, 0x80400000,
    ]
    rng = np.random.default_rng(1234)
    patterns.extend(int(v) for v in rng.integers(0, 1 << 32, 500, dtype=np.uint64))
    path = BUILD / "edge.f32"
    np.asarray(patterns, dtype=np.uint32).tofile(path)
    return path


def run_harness(*args: str) -> None:
    proc = subprocess.run([str(HARNESS), *args], cwd=ROOT,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"pinned harness failed: {args}\n{proc.stderr[-2000:]}")


def probe(tag: str, tensor: str | None, x: Path, mode: str, *,
          native: int = 0, workers: int = 1, repeat: int = 0,
          wfile: Path | None = None, wm: int = 0, wk: int = 0,
          xk: int = 5120) -> tuple[dict[str, str], Path]:
    d = RUNS / tag
    d.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {
        "FB_QWEN_MODEL": str(TARGET), "FB_X": str(x),
        "FB_Y": str(d / "y.f32"), "FB_PREPARED": str(d / "prepared.f32"),
        "FB_BF16_ACT": mode,
    }
    if tensor:
        env["FB_TENSOR"] = tensor
    if wfile:
        env.update({"FB_WFILE": str(wfile), "FB_WM": str(wm), "FB_WK": str(wk)})
    if native:
        env.update({"FB_NATIVE": "1", "FB_WORKERS": str(workers)})
    if repeat:
        env["FB_REPEAT"] = str(repeat)
    out = run_forth(PROBE_DRIVER, **env)
    info = parse_flags(out)
    if info.get("FINAL_DEPTH") != "0":
        raise AssertionError(f"probe {tag}: {out[-2000:]}")
    if native and info.get("WORKERS") not in (None, str(workers)):
        raise AssertionError(f"probe {tag}: worker mismatch {info.get('WORKERS')}")
    return info, d


@unittest.skipUnless(have_reference(), "target Brain or pinned capture tool missing")
class TestQwen27bBf16Activation009I2A1(unittest.TestCase):
    results: dict[str, object] = {}

    @classmethod
    def setUpClass(cls):
        ensure_capture()
        build_harness()
        cls.weights = extract_weights()
        cls.inputs = prepare_inputs()
        cls.edge = write_edge_vector()
        cls.results = {"identity": {
            "target_sha256": TARGET_SHA256,
            "target_bytes": TARGET.stat().st_size,
            "capture": str(CAP),
            "tokens": TOKENS,
            "layers": LAYERS,
        }}

        # ---- conversion correctness -------------------------------------
        edge_dir = BUILD / "edge"
        edge_dir.mkdir(exist_ok=True)
        run_forth(EDGE_DRIVER, FB_IN=str(cls.edge),
                  FB_OUT=str(edge_dir / "forth.out.f32"),
                  FB_ROUND=str(edge_dir / "forth.round.bf16"))
        run_harness("round", str(cls.edge), str(edge_dir / "ggml.round.bf16"))
        run_harness("round", str(CAP / "t0/attn_norm-3.bin"),
                    str(edge_dir / "ggml.actual.round.bf16"))
        nb = (BUILD / "actual.round.bf16")
        run_forth(EDGE_DRIVER, FB_IN=str(CAP / "t0/attn_norm-3.bin"),
                  FB_OUT=str(BUILD / "actual.out.f32"),
                  FB_ROUND=str(nb))
        cls.results["conversion"] = {
            "edge_count": int(np.fromfile(cls.edge, dtype="<f4").size),
            "edge_forth_round": str(edge_dir / "forth.round.bf16"),
            "edge_ggml_round": str(edge_dir / "ggml.round.bf16"),
            "actual_forth_round": str(nb),
            "actual_ggml_round": str(edge_dir / "ggml.actual.round.bf16"),
        }

        # ---- direct projections -----------------------------------------
        x_t = {t: CAP / f"t{t}/attn_norm-3.bin" for t in range(SCORED)}
        proj: dict[str, object] = {}
        for name, (m, k, wpath) in cls.weights.items():
            if name == "output.weight":
                continue
            short = name.split(".")[-2]
            entry = {"m": m, "k": k, "tokens": {}}
            for t in range(SCORED):
                gpath = RUNS / f"ggml_{short}_t{t}.f32"
                gpath.parent.mkdir(parents=True, exist_ok=True)
                run_harness("mulmat", str(wpath), str(x_t[t]), str(gpath),
                            str(m), str(k), "1")
                _, bdir = probe(f"proj_{short}_t{t}_reference", name,
                                x_t[t], "reference")
                entry["tokens"][str(t)] = {
                    "ggml": str(gpath), "reference": str(bdir / "y.f32")}
            _, adir = probe(f"proj_{short}_t0_preserve", name,
                            x_t[0], "preserve")
            _, n1dir = probe(f"proj_{short}_t0_native1", name,
                             x_t[0], "reference", native=1, workers=1)
            _, n8dir = probe(f"proj_{short}_t0_native8", name,
                             x_t[0], "reference", native=1, workers=8)
            entry["preserve_t0"] = str(adir / "y.f32")
            entry["native1_t0"] = str(n1dir / "y.f32")
            entry["native8_t0"] = str(n8dir / "y.f32")
            proj[name] = entry
        cls.results["projections"] = proj

        # ---- additional BF16 workload (real output.weight rows) ---------
        m, k, wpath = cls.weights["output.weight"]
        gpath = RUNS / "ggml_output4096.f32"
        run_harness("mulmat", str(wpath), str(x_t[0]), str(gpath),
                    str(m), str(k), "1")
        _, bdir = probe("additional_output4096_reference", None, x_t[0],
                        "reference", wfile=wpath, wm=m, wk=k)
        _, adir = probe("additional_output4096_preserve", None, x_t[0],
                        "preserve", wfile=wpath, wm=m, wk=k)
        cls.results["additional"] = {
            "m": m, "k": k, "ggml": str(gpath),
            "reference": str(bdir / "y.f32"),
            "preserve": str(adir / "y.f32"),
        }

        # ---- block execution --------------------------------------------
        runs: dict[str, Path] = {}
        infos: dict[str, dict[str, str]] = {}
        for mode in ("preserve", "reference"):
            for layer in LAYERS:
                tag = f"{mode}{layer}"
                d = RUNS / tag
                (d / "dump").mkdir(parents=True, exist_ok=True)
                env = {"FB_QWEN_MODEL": str(TARGET), "FB_LAYER": str(layer),
                       "FB_INP": str(cls.inputs[layer]),
                       "FB_OUT": str(d / "out.f32"),
                       "FB_DUMPDIR": str(d / "dump"),
                       "FB_BF16_ACT": mode, "FB_PROFILE": "1"}
                text = run_forth(BLOCK_DRIVER, **env)
                info = parse_flags(text)
                if info.get("VALID") != "1" or info.get("FINAL_DEPTH") != "0":
                    raise AssertionError(f"block {tag}: {text[-2000:]}")
                runs[tag] = d
                infos[tag] = info
        d = RUNS / "reference3native"
        (d / "dump").mkdir(parents=True, exist_ok=True)
        text = run_forth(BLOCK_DRIVER, FB_QWEN_MODEL=str(TARGET), FB_LAYER="3",
                         FB_INP=str(cls.inputs[3]), FB_OUT=str(d / "out.f32"),
                         FB_DUMPDIR=str(d / "dump"), FB_BF16_ACT="reference",
                         FB_NATIVE_BF16="1", FB_PROFILE="1")
        info = parse_flags(text)
        if info.get("VALID") != "1":
            raise AssertionError(f"native block: {text[-2000:]}")
        runs["reference3native"] = d
        infos["reference3native"] = info

        def stage_metrics(tag: str, layer: int, full: bool) -> dict:
            d = runs[tag]
            entry: dict[str, object] = {"stages": {}}
            stages = FULL_STAGES if full else REC_STAGES
            for site, stem in stages:
                g = np.stack([np.fromfile(d / "dump" / f"{site}-{t}.bin",
                                          dtype="<f4") for t in range(SCORED)])
                rname = (f"Kcur-{layer}_post" if site == "k" and full
                         else f"{stem}-{layer}")
                r = np.stack([np.fromfile(CAP / f"t{t}" / f"{rname}.bin",
                                          dtype="<f4") for t in range(SCORED)])
                entry["stages"][site] = metrics(g, r)
            out = np.fromfile(d / "out.f32", dtype="<f4").reshape(SCORED, -1)
            ref = np.stack([np.fromfile(CAP / f"t{t}" / f"l_out-{layer}.bin",
                                        dtype="<f4") for t in range(SCORED)])
            entry["block_output"] = metrics(out, ref)
            if not full:
                state_err = conv_err = 0.0
                state_scale = conv_scale = 1.0
                state_cos = conv_cos = 1.0
                for t in range(SCORED):
                    rs = np.fromfile(CAP / f"t{t}" / f"new_state-{layer}.bin",
                                     dtype="<f4")
                    gs = np.fromfile(d / "dump" / f"state-{t}.bin", dtype="<f4")
                    ms = metrics(gs, rs)
                    state_err = max(state_err, ms["max_abs"])
                    state_scale = max(state_scale, float(np.abs(rs).max()))
                    state_cos = min(state_cos, ms["cosine"])
                    if t > 0:
                        rc = np.fromfile(CAP / f"t{t}" / f"conv_states-{layer}.bin",
                                         dtype="<f4")
                        gc = np.fromfile(d / "dump" / f"conv_state-{t - 1}.bin",
                                         dtype="<f4")
                        mc = metrics(gc, rc)
                        conv_err = max(conv_err, mc["max_abs"])
                        conv_scale = max(conv_scale, float(np.abs(rc).max()))
                        conv_cos = min(conv_cos, mc["cosine"])
                rc = np.fromfile(CAP / f"t{SCORED}" / f"conv_states-{layer}.bin",
                                 dtype="<f4")
                gc = np.fromfile(d / "dump" / f"conv_state-{SCORED - 1}.bin",
                                 dtype="<f4")
                mc = metrics(gc, rc)
                conv_err = max(conv_err, mc["max_abs"])
                conv_scale = max(conv_scale, float(np.abs(rc).max()))
                conv_cos = min(conv_cos, mc["cosine"])
                entry["state"] = {"max_abs": state_err,
                                  "max_rel": state_err / max(state_scale, 1e-30),
                                  "cosine": state_cos}
                entry["conv_history"] = {"max_abs": conv_err,
                                         "max_rel": conv_err / max(conv_scale, 1e-30),
                                         "cosine": conv_cos}
            return entry

        cls.results["block_metrics"] = {}
        cls.results["block_info"] = {}
        for layer in LAYERS:
            full = (layer + 1) % 4 == 0
            for mode in ("preserve", "reference"):
                tag = f"{mode}{layer}"
                cls.results["block_metrics"][tag] = stage_metrics(tag, layer, full)
                cls.results["block_info"][tag] = infos[tag]
        cls.results["block_metrics"]["reference3native"] = stage_metrics(
            "reference3native", 3, True)
        cls.results["block_info"]["reference3native"] = infos["reference3native"]

        # Native/portable block agreement (mode B, layer 3).
        p = runs["reference3"]
        n = runs["reference3native"]
        cmp: dict[str, object] = {
            "block_output": metrics(
                np.fromfile(n / "out.f32", dtype="<f4"),
                np.fromfile(p / "out.f32", dtype="<f4")),
            "stages": {},
        }
        for site, _ in FULL_STAGES:
            gp = np.stack([np.fromfile(p / "dump" / f"{site}-{t}.bin",
                                       dtype="<f4") for t in range(SCORED)])
            gn = np.stack([np.fromfile(n / "dump" / f"{site}-{t}.bin",
                                       dtype="<f4") for t in range(SCORED)])
            cmp["stages"][site] = metrics(gn, gp)
        cls.results["native_block"] = cmp

        # Dynamic range ratio for the original stage-B clause (unchanged).
        small = ROOT / "build/scratch-009g3/refstep/t0/l_out-0.bin"
        cls.zero_rms_ratio = None
        if small.exists():
            cls.zero_rms_ratio = (rms(np.fromfile(CAP / "t0/l_out-0.bin", dtype="<f4"))
                                  / rms(np.fromfile(small, dtype="<f4")))
        cls.results["dynamic_range"] = {
            "target_layer0_block_rms": rms(np.fromfile(CAP / "t0/l_out-0.bin",
                                                       dtype="<f4")),
            "reference_0_8b_layer0_block_rms": (
                float(rms(np.fromfile(small, dtype="<f4"))) if small.exists() else None),
            "ratio": cls.zero_rms_ratio,
        }

        # ---- state / intervention drivers --------------------------------
        state: dict[str, str] = {}
        for layer in (3, 0, 30):
            state[f"mode-switch-{layer}"] = run_forth(
                STATE_DRIVER, FB_QWEN_MODEL=str(TARGET), FB_LAYER=str(layer),
                FB_INP=str(cls.inputs[layer]))
        for layer in (3, 30):
            script = (ROOT / "tests/qwen35-kv-009e.fs" if (layer + 1) % 4 == 0
                      else ROOT / "tests/qwen35-recurrent-state-009f.fs")
            state[f"lifecycle-{layer}"] = run_forth(
                script, FB_QWEN_MODEL=str(TARGET), FB_LAYER=str(layer),
                FB_INP=str(cls.inputs[layer]), FB_BF16_ACT="reference")
        state["kv-slots-3"] = run_forth(
            ROOT / "tests/qwen27b-kv-slot-009i2a.fs",
            FB_QWEN_MODEL=str(TARGET), FB_LAYER="3",
            FB_INP=str(cls.inputs[3]), FB_BF16_ACT="reference")
        cls.results["state"] = state

        # ---- performance -------------------------------------------------
        perf: dict[str, object] = {}
        for layer in (3, 0):
            for mode in ("preserve", "reference"):
                info = infos[f"{mode}{layer}"]
                perf[f"block_{layer}_{mode}"] = {
                    k: info.get(k) for k in
                    ("PROF_NORM_US", "PROF_PROJ_US", "PROF_FFN_US",
                     "PROF_ATTN_US", "PROF_ROPE_US", "PROF_KV_US",
                     "OP_BF16", "OP_Q8", "OP_ATTN", "SCRATCH")
                }
        perf["block_3_reference_native_bf16"] = {
            k: infos["reference3native"].get(k) for k in
            ("PROF_NORM_US", "PROF_PROJ_US", "PROF_FFN_US",
             "PROF_ATTN_US", "PROF_ROPE_US", "PROF_KV_US",
             "OP_BF16", "OP_Q8", "OP_ATTN", "SCRATCH")
        }
        for tag, mode, native, workers, repeat in [
                ("bench_preserve_p", "preserve", 0, 1, 5),
                ("bench_reference_p", "reference", 0, 1, 5),
                ("bench_reference_n1", "reference", 1, 1, 10),
                ("bench_reference_n4", "reference", 1, 4, 10),
                ("bench_reference_n8", "reference", 1, 8, 10)]:
            info, _ = probe(tag, "blk.3.attn_q.weight", x_t[0], mode,
                            native=native, workers=workers, repeat=repeat)
            perf[tag] = {"gemv_us_avg": info.get("GEMV_US_AVG"),
                         "backend": info.get("BACKEND"),
                         "workers": info.get("WORKERS"),
                         "native": info.get("GEMV_KERNEL_NATIVE")}
        cls.results["performance"] = perf

        BUILD.mkdir(parents=True, exist_ok=True)
        (BUILD / "last-results.json").write_text(
            json.dumps(cls.results, indent=2, sort_keys=True) + "\n")

    # -- 1. identity and reproduction -------------------------------------
    def test_01_target_identity_and_reproduction_probe(self):
        self.assertEqual(TARGET.stat().st_size, TARGET_BYTES)
        digest = hashlib.sha256()
        with open(TARGET, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                digest.update(chunk)
        self.assertEqual(digest.hexdigest(), TARGET_SHA256)

        entry = self.results["projections"]["blk.3.attn_q.weight"]
        cap = np.fromfile(CAP / "t0/Qcur_full-3.bin", dtype="<f4")
        ggml = np.fromfile(entry["tokens"]["0"]["ggml"], dtype="<f4")
        b = np.fromfile(entry["tokens"]["0"]["reference"], dtype="<f4")
        a = np.fromfile(entry["preserve_t0"], dtype="<f4")
        self.assertTrue(np.array_equal(ggml, cap))
        self.assertTrue(np.array_equal(b, ggml))
        self.assertGreater(np.abs(a.astype(np.float64) - cap).max(), 1e-3)
        # The reported 1.68e-3 first-64-row F32-activation figure.
        x = np.fromfile(CAP / "t0/attn_norm-3.bin", dtype="<f4").astype(np.float64)
        info = parse_gguf_independent(TARGET)
        ti = {t.name: t for t in info.tensors}["blk.3.attn_q.weight"]
        with open(TARGET, "rb") as f:
            f.seek(ti.file_offset)
            raw = f.read(64 * ti.dims[0] * 2)
        w = np.frombuffer(raw, dtype="<u2").reshape(64, -1)
        wf = bf16_expand(w).astype(np.float64)
        f32_dot = wf @ x
        bf_dot = wf @ bf16_round_py(x).astype(np.float64)
        self.assertLess(np.abs(f32_dot - cap[:64]).max(), 3e-3)
        self.assertLess(np.abs(bf_dot - cap[:64]).max(), 1e-6)

    # -- 2. conversion correctness ----------------------------------------
    def test_02_bf16_activation_conversion(self):
        conv = self.results["conversion"]
        x = np.fromfile(self.edge, dtype="<f4")
        fg = np.fromfile(conv["edge_ggml_round"], dtype="<u2")
        ff = np.fromfile(conv["edge_forth_round"], dtype="<u2")
        self.assertTrue(np.array_equal(ff, fg))
        self.assertTrue(np.array_equal(fg, bf16_round_bits_py(x)))
        out = np.fromfile(BUILD / "edge/forth.out.f32", dtype="<f4")
        self.assertEqual(out.tobytes(), bf16_expand(fg).tobytes())
        # Actual captured activation vector.
        xa = np.fromfile(CAP / "t0/attn_norm-3.bin", dtype="<f4")
        ga = np.fromfile(conv["actual_ggml_round"], dtype="<u2")
        fa = np.fromfile(conv["actual_forth_round"], dtype="<u2")
        self.assertTrue(np.array_equal(fa, ga))
        self.assertTrue(np.array_equal(ga, bf16_round_bits_py(xa)))

    # -- 3. direct Q/K/V projections --------------------------------------
    def test_03_direct_qkv_projection_contract(self):
        cap_names = {"blk.3.attn_q.weight": "Qcur_full-3.bin",
                     "blk.3.attn_k.weight": "Kcur-3.bin",
                     "blk.3.attn_v.weight": "Vcur-3.bin"}
        for name, entry in self.results["projections"].items():
            capname = cap_names[name]
            for t in range(SCORED):
                g = np.fromfile(entry["tokens"][str(t)]["ggml"], dtype="<f4")
                b = np.fromfile(entry["tokens"][str(t)]["reference"], dtype="<f4")
                cap = np.fromfile(CAP / f"t{t}" / capname, dtype="<f4")
                self.assertTrue(np.array_equal(b, g), f"{name} t{t}")
                self.assertTrue(np.array_equal(b, cap), f"{name} t{t}")
            a = np.fromfile(entry["preserve_t0"], dtype="<f4")
            cap = np.fromfile(CAP / "t0" / capname, dtype="<f4")
            self.assertGreater(np.abs(a.astype(np.float64) - cap).max(), 1e-3)

    # -- 4. additional real BF16 workload ---------------------------------
    def test_04_additional_bf16_tensor_workload(self):
        e = self.results["additional"]
        g = np.fromfile(e["ggml"], dtype="<f4")
        b = np.fromfile(e["reference"], dtype="<f4")
        a = np.fromfile(e["preserve"], dtype="<f4")
        self.assertEqual(e["m"], 4096)
        self.assertEqual(e["k"], 5120)
        self.assertTrue(np.array_equal(b, g))
        self.assertGreater(np.abs(a.astype(np.float64) - g).max(), 1e-3)

    # -- 5. native acceleration and worker configurations -----------------
    def test_05_native_and_worker_configurations(self):
        for name, entry in self.results["projections"].items():
            p = np.fromfile(entry["tokens"]["0"]["reference"], dtype="<f4")
            for key in ("native1_t0", "native8_t0"):
                n = np.fromfile(entry[key], dtype="<f4")
                self.assertTrue(np.array_equal(n, p), f"{name} {key}")
        nb = self.results["native_block"]
        self.assertTrue(nb["block_output"]["bit_equal"])
        for site, m in nb["stages"].items():
            self.assertTrue(m["bit_equal"], site)
        perf = self.results["performance"]
        self.assertEqual(perf["bench_reference_n8"]["workers"], "8")
        self.assertEqual(perf["bench_reference_n8"]["backend"], "pool-gemv-bf16")
        self.assertIn("fused2", perf["bench_reference_n1"]["backend"])

    # -- 6. historical mode A stage-C failure preserved -------------------
    def test_06_preserve_mode_stage_c_failure_preserved(self):
        e = self.results["block_metrics"]["preserve3"]
        self.assertGreater(e["stages"]["q"]["max_abs"], ROPE_ABS_TOL)
        self.assertGreater(e["stages"]["k"]["max_abs"], ROPE_ABS_TOL)
        self.assertGreater(e["stages"]["attn"]["max_abs"], 2e-3)
        self.assertGreater(e["block_output"]["max_abs"], BLOCK_ABS_TOL)
        self.assertLessEqual(e["block_output"]["max_rel"], BLOCK_REL_TOL)
        self.assertGreaterEqual(e["block_output"]["cosine"], MIN_COS)
        self.assertGreater(e["stages"]["qg"]["max_abs"], INTER_ABS_TOL)
        self.assertEqual(self.results["block_info"]["preserve3"]["SCRATCH"],
                         "485440")

    # -- 7. mode B stage C passes -----------------------------------------
    def test_07_reference_mode_stage_c_passes(self):
        e = self.results["block_metrics"]["reference3"]
        for site in ("xnorm", "qg", "gate", "q", "k", "v", "attn",
                     "gated", "attnout", "res", "post", "up", "ffngate",
                     "swiglu"):
            m = e["stages"][site]
            self.assertLessEqual(m["max_abs"], INTER_ABS_TOL, site)
            self.assertLessEqual(m["max_rel"], INTER_REL_TOL, site)
            self.assertGreaterEqual(m["cosine"], MIN_COS, site)
        for site in ("q", "k"):
            m = e["stages"][site]
            self.assertLessEqual(m["max_abs"], ROPE_ABS_TOL, site)
            self.assertLessEqual(m["max_rel"], ROPE_REL_TOL, site)
            self.assertGreaterEqual(m["cosine"], ROPE_MIN_COS, site)
        b = e["block_output"]
        self.assertLessEqual(b["max_abs"], BLOCK_ABS_TOL)
        self.assertLessEqual(b["max_rel"], BLOCK_REL_TOL)
        self.assertGreaterEqual(b["cosine"], MIN_COS)
        # Q/gate projection is bit-identical to the pinned capture.
        self.assertTrue(e["stages"]["qg"]["bit_equal"])
        self.assertTrue(e["stages"]["v"]["bit_equal"])
        self.assertEqual(self.results["block_info"]["reference3"]["SCRATCH"],
                         "555072")

    # -- 8. stage D full-attention representative layers ------------------
    def test_08_stage_d_full_attention_layers_pass(self):
        for layer in (31, 63):
            e = self.results["block_metrics"][f"reference{layer}"]
            for site, _ in FULL_STAGES:
                m = e["stages"][site]
                self.assertLessEqual(m["max_abs"], INTER_ABS_TOL, f"{layer}:{site}")
                self.assertLessEqual(m["max_rel"], INTER_REL_TOL, f"{layer}:{site}")
                self.assertGreaterEqual(m["cosine"], MIN_COS, f"{layer}:{site}")
            for site in ("q", "k"):
                m = e["stages"][site]
                self.assertLessEqual(m["max_abs"], ROPE_ABS_TOL, f"{layer}:{site}")
                self.assertLessEqual(m["max_rel"], ROPE_REL_TOL, f"{layer}:{site}")
                self.assertGreaterEqual(m["cosine"], ROPE_MIN_COS, f"{layer}:{site}")
            b = e["block_output"]
            self.assertLessEqual(b["max_abs"], BLOCK_ABS_TOL, layer)
            self.assertLessEqual(b["max_rel"], BLOCK_REL_TOL, layer)
            self.assertGreaterEqual(b["cosine"], MIN_COS, layer)
            self.assertTrue(e["stages"]["qg"]["bit_equal"], layer)

    # -- 9. stage D recurrent layers: preserve unscaled misses ------------
    def test_09_stage_d_recurrent_misses_preserved(self):
        for layer in (30, 62):
            a = self.results["block_metrics"][f"preserve{layer}"]
            b = self.results["block_metrics"][f"reference{layer}"]
            pa = np.fromfile(RUNS / f"preserve{layer}/out.f32", dtype="<u1")
            rb = np.fromfile(RUNS / f"reference{layer}/out.f32", dtype="<u1")
            self.assertTrue(np.array_equal(pa, rb), layer)
            for site, _ in REC_STAGES:
                xp = np.fromfile(RUNS / f"preserve{layer}/dump/{site}-0.bin",
                                 dtype="<u1")
                xr = np.fromfile(RUNS / f"reference{layer}/dump/{site}-0.bin",
                                 dtype="<u1")
                self.assertTrue(np.array_equal(xp, xr), f"{layer}:{site}")
            # The BF16 contract does not touch these Q8_0 layers; the fixed
            # absolute stage-B/D bound remains exceeded and is preserved.
            self.assertGreater(b["block_output"]["max_abs"], BLOCK_ABS_TOL, layer)
            self.assertLessEqual(b["block_output"]["max_rel"], BLOCK_REL_TOL, layer)
            self.assertGreaterEqual(b["block_output"]["cosine"], MIN_COS, layer)
            self.assertLessEqual(b["state"]["max_rel"], STATE_REL_TOL, layer)
            self.assertGreaterEqual(b["state"]["cosine"], MIN_COS, layer)
        # Layer 0 remains within the original stage-B dynamic-range rule.
        if self.zero_rms_ratio:
            scale = max(1.0, self.zero_rms_ratio)
            b = self.results["block_metrics"]["reference0"]
            self.assertLessEqual(b["block_output"]["max_abs"], BLOCK_ABS_TOL)
            self.assertLessEqual(b["state"]["max_abs"], STATE_ABS_TOL * scale)
            self.assertLessEqual(b["conv_history"]["max_abs"], CONV_ABS_TOL * scale)

    # -- 10. state validity, replay and interventions ---------------------
    def test_10_state_validity_replay_and_interventions(self):
        state = self.results["state"]
        for key in ("mode-switch-3", "mode-switch-0", "mode-switch-30"):
            out = state[key]
            self.assertIn("ST_FAILS=0", out)
            self.assertIn("PASS reference_mode_invalidates_state", out)
            self.assertIn("PASS reference_invalid_state_rejects_step", out)
            self.assertIn("PASS reference_replay_bit_identical", out)
            self.assertIn("PASS restore_mode_invalidates_state", out)
            self.assertIn("PASS restore_mode_reproduces_original", out)
            self.assertIn("PASS intervention_changes_reference_output", out)
            self.assertIn("PASS intervention_restore_reproduces_reference", out)
            self.assertIn("FINAL_DEPTH=0", out)
        for key in ("lifecycle-3", "lifecycle-30"):
            out = state[key]
            self.assertRegex(out, r"(KV_FAILS|RS_FAILS)=0")
            self.assertNotIn("FAIL ", out)
            self.assertIn("FINAL_DEPTH=0", out)
        out = state["kv-slots-3"]
        self.assertIn("KS_FAILS=0", out)
        for t in range(SCORED):
            self.assertIn(f"PASS k_slot_bytes_match_t{t}", out)
            self.assertIn(f"PASS v_slot_bytes_match_t{t}", out)

    # -- 11. performance observations -------------------------------------
    def test_11_performance_observations_recorded(self):
        perf = self.results["performance"]
        self.assertLess(int(perf["block_3_reference_native_bf16"]["PROF_PROJ_US"]),
                        int(perf["block_3_reference"]["PROF_PROJ_US"]))
        self.assertLess(int(perf["bench_reference_n8"]["gemv_us_avg"]),
                        int(perf["bench_reference_p"]["gemv_us_avg"]))
        self.assertGreater(int(perf["bench_reference_p"]["gemv_us_avg"]), 0)

    # -- 12. scope guard ------------------------------------------------
    def test_12_public_27b_guard_preserved(self):
        catalog = (ROOT / "architectures/catalog.txt").read_text()
        self.assertNotIn("qwen38-27b", catalog.lower())
        self.assertNotIn("27b", catalog.lower())


if __name__ == "__main__":
    unittest.main()
