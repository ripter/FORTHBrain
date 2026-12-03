#!/usr/bin/env python3
"""Run synthetic analytic cases against the portable FORTHBrain kernels."""
from __future__ import annotations

import argparse
import json
import math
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

from oracle_009hr2 import (conv_sequence, delta_sequence, head_map,  # noqa: E402
                           metrics, quantize_q8_0)

GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
DRIVER = HERE / "synthetic-dump-009hr2.fs"


def rng(seed: int):
    return np.random.default_rng(seed)


def farr(gen, shape, scale=1.0):
    return (gen.standard_normal(shape) * scale).astype(np.float32)


def legacy_conv_sequence(hist0, xs, w):
    """The defective 009H.1 oracle: rounds raw to F32 before SiLU."""
    hist = np.array(hist0, dtype=np.float32, copy=True)
    outs = []
    hists = [hist.copy()]
    for x in np.asarray(xs, dtype=np.float32):
        cd, nh = hist.shape
        out = np.empty(cd, dtype=np.float32)
        for ch in range(cd):
            acc = np.float64(0.0)
            for tap in range(nh):
                acc += np.float64(hist[ch, tap]) * np.float64(w[ch, tap])
            acc += np.float64(x[ch]) * np.float64(w[ch, nh])
            raw = np.float32(acc)  # incorrect intermediate rounding
            out[ch] = np.float32(np.float64(raw) / (1.0 + math.exp(-np.float64(raw))))
        new_hist = np.empty_like(hist)
        if nh:
            new_hist[:, :-1] = hist[:, 1:]
            new_hist[:, -1] = x
        outs.append(out)
        hist = new_hist
        hists.append(hist.copy())
    return np.asarray(outs, dtype=np.float32), np.asarray(hists, dtype=np.float32)


def run_driver(kind: str, indir: Path, outdir: Path, dims: dict) -> str:
    env = {k: v for k, v in os.environ.items()
           if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES"}}
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-009")
    env.update({"FB_KIND": kind, "FB_IN": str(indir), "FB_OUT": str(outdir)})
    env.update({k: str(v) for k, v in dims.items()})
    p = subprocess.run([GFORTH, str(DRIVER)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=900)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise RuntimeError(f"driver failed\n{text[-4000:]}")
    return text


def conv_case(spec, base: Path):
    gen = rng(spec["seed"])
    cd, kk, steps = spec["cd"], spec["kk"], spec["steps"]
    hist0 = farr(gen, (cd, kk - 1), 0.2)
    xs = farr(gen, (steps, cd), 0.5)
    w = farr(gen, (cd, kk), 0.7)
    d = base / f"conv-{cd}-{kk}-{steps}"; (d / "in").mkdir(parents=True)
    (d / "out").mkdir()
    hist0.astype("<f4").tofile(d / "in" / "hist0.f32")
    xs.astype("<f4").tofile(d / "in" / "x.f32")
    w.astype("<f4").tofile(d / "in" / "w.f32")
    run_driver("conv", d / "in", d / "out",
               {"FB_CD": cd, "FB_KK": kk, "FB_STEPS": steps})
    got_out = np.fromfile(d / "out" / "conv-out.f32", "<f4").reshape(steps, cd)
    got_hist = np.fromfile(d / "out" / "conv-hist.f32", "<f4").reshape(steps + 1, cd, kk - 1)
    ref_out, ref_hist = conv_sequence(hist0, xs, w)
    legacy_out, _ = legacy_conv_sequence(hist0, xs, w)
    return {
        "kind": "conv", "cd": cd, "kernel": kk, "steps": steps, "seed": spec["seed"],
        "output_vs_oracle": metrics(got_out, ref_out),
        "history_vs_oracle": metrics(got_hist, ref_hist),
        "legacy_oracle_vs_corrected": metrics(legacy_out, ref_out),
        "first_token_output_vs_oracle": metrics(got_out[0], ref_out[0]),
        "final_history_vs_oracle": metrics(got_hist[-1], ref_hist[-1]),
    }


def delta_case(spec, base: Path):
    gen = rng(spec["seed"])
    nv, nk, sk, steps = spec["nv"], spec["nk"], spec["sk"], spec["steps"]
    state0 = farr(gen, (nv, sk, sk), 0.3)
    qs = farr(gen, (steps, nk, sk), 0.7)
    ks = farr(gen, (steps, nk, sk), 0.7)
    vs = farr(gen, (steps, nv, sk), 0.8)
    decays = (0.5 + 0.4 * gen.random((steps, nv), dtype=np.float32)).astype(np.float64)
    betas = gen.random((steps, nv), dtype=np.float32)
    d = base / f"delta-{nv}-{nk}-{sk}-{steps}"; (d / "in").mkdir(parents=True)
    (d / "out").mkdir()
    state0.astype("<f4").tofile(d / "in" / "state0.f32")
    qs.astype("<f4").tofile(d / "in" / "q.f32")
    ks.astype("<f4").tofile(d / "in" / "k.f32")
    vs.astype("<f4").tofile(d / "in" / "v.f32")
    decays.astype("<f8").tofile(d / "in" / "decay.f64")
    betas.astype("<f4").tofile(d / "in" / "beta.f32")
    run_driver("delta", d / "in", d / "out",
               {"FB_NV": nv, "FB_NK": nk, "FB_SK": sk, "FB_STEPS": steps})
    got_out = np.fromfile(d / "out" / "delta-out.f32", "<f4").reshape(steps, nv, sk)
    got_state = np.fromfile(d / "out" / "delta-states.f32", "<f4").reshape(steps + 1, nv, sk, sk)
    ref_out, ref_state = delta_sequence(state0, qs, ks, vs, decays, betas)
    # Explicit analytic one-step check: zero state, v=2, k=3, beta=1 => state=6.
    analytic = {}
    if sk >= 1:
        z = np.zeros((nv, sk, sk), dtype=np.float32)
        q1 = np.ones((nk, sk), dtype=np.float32)
        k1 = np.full((nk, sk), np.float32(3.0))
        v1 = np.full((nv, sk), np.float32(2.0))
        b1 = np.ones(nv, dtype=np.float32)
        d1 = np.ones(nv, dtype=np.float64)
        _, s1 = delta_sequence(z, [q1], [k1], [v1], [d1], [b1])
        analytic = {"expected_entry": 6.0,
                    "max_abs_from_6": float(np.max(np.abs(s1[-1] - np.float32(6.0))))}
    return {
        "kind": "delta", "nv": nv, "nk": nk, "sk": sk, "steps": steps,
        "seed": spec["seed"], "head_map_h_mod_nk": [head_map(h, nk) for h in range(min(nv, 8))],
        "output_vs_oracle": metrics(got_out, ref_out),
        "state_vs_oracle": metrics(got_state, ref_state),
        "initial_state_nonzero": bool(np.count_nonzero(state0)),
        "final_state_vs_oracle": metrics(got_state[-1], ref_state[-1]),
        "analytic_zero_state": analytic,
    }


CONV_CASES = [
    {"cd": 5, "kk": 1, "steps": 1, "seed": 101},
    {"cd": 5, "kk": 1, "steps": 3, "seed": 102},
    {"cd": 7, "kk": 2, "steps": 4, "seed": 103},
    {"cd": 13, "kk": 3, "steps": 5, "seed": 104},
    {"cd": 31, "kk": 4, "steps": 3, "seed": 105},
    {"cd": 33, "kk": 5, "steps": 2, "seed": 106},
    {"cd": 640, "kk": 8, "steps": 2, "seed": 107},
    {"cd": 10240, "kk": 4, "steps": 3, "seed": 108},  # 27B conv_dim
]
DELTA_CASES = [
    {"nv": 3, "nk": 1, "sk": 5, "steps": 3, "seed": 201},
    {"nv": 4, "nk": 2, "sk": 7, "steps": 4, "seed": 202},
    {"nv": 7, "nk": 3, "sk": 9, "steps": 3, "seed": 203},
    {"nv": 16, "nk": 16, "sk": 128, "steps": 4, "seed": 204},
    {"nv": 48, "nk": 16, "sk": 128, "steps": 3, "seed": 205},  # 27B 48:16
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=None)
    args = ap.parse_args()
    base = args.workdir or Path(tempfile.mkdtemp(prefix="009hr2-oracle-"))
    base.mkdir(parents=True, exist_ok=True)
    conv = [conv_case(s, base) for s in CONV_CASES]
    delta = [delta_case(s, base) for s in DELTA_CASES]
    qgen = rng(301)
    qx = farr(qgen, (32,), 1.0)
    qx[3] = np.float32(-24.5)
    deq, scales, quants = quantize_q8_0(qx, ties="even")
    deq_away, scales_away, quants_away = quantize_q8_0(qx, ties="away")
    result = {
        "experiment": "009HR.2",
        "driver": str(DRIVER.relative_to(ROOT)),
        "notes": [
            "Oracle accumulates convolution in binary64 and evaluates SiLU from the binary64 value.",
            "DeltaNet rounds each state/output store to binary32 and uses h mod n_k.",
            "Q8_0 comparison demonstrates half-to-even versus scalar roundf only at a tie.",
        ],
        "conv_cases": conv,
        "delta_cases": delta,
        "q8_tie_probe": {
            "input_value_at_lane_3": float(qx[3]),
            "quants_even": quants.tolist(),
            "quants_away": quants_away.tolist(),
            "dequantized_equal": bool(np.array_equal(deq, deq_away)),
            "scale_bits_even": [hex(int(v)) for v in scales.view(np.uint16)],
            "scale_bits_away": [hex(int(v)) for v in scales_away.view(np.uint16)],
        },
        "summary": {
            "conv_cases": len(conv),
            "delta_cases": len(delta),
            "conv_max_abs": max(c["output_vs_oracle"]["max_abs"] for c in conv),
            "conv_history_max_abs": max(c["history_vs_oracle"]["max_abs"] for c in conv),
            "delta_max_abs": max(c["output_vs_oracle"]["max_abs"] for c in delta),
            "delta_state_max_abs": max(c["state_vs_oracle"]["max_abs"] for c in delta),
            "legacy_conv_oracle_max_abs": max(c["legacy_oracle_vs_corrected"]["max_abs"] for c in conv),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    if not args.workdir:
        shutil.rmtree(base, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
