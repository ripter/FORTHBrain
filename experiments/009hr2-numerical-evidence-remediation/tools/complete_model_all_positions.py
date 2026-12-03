#!/usr/bin/env python3
"""Corrected complete-model comparison across all five selected positions.

Runs the four kernel configurations with unambiguous labels and compares every
position's final hidden state and logits against the pinned llama.cpp batch
capture. Configuration labels follow 009H.1's benchmark:

    A = portable DeltaNet + portable convolution
    B = native DeltaNet   + portable convolution
    C = portable DeltaNet + native convolution
    D = native DeltaNet   + native convolution
"""
from __future__ import annotations

import argparse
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

SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
CAPTURE = ROOT / "build" / "llama-capture-qwen35"
BUILD = ROOT / "build"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
TOKENS_5 = [760, 3841, 13477, 37550, 33075]
COS_TOL = 0.9995
FINAL_ABS_TOL = 0.5
FINAL_REL_TOL = 0.02
LOGIT_ABS_TOL = 0.5
LOGIT_REL_TOL = 0.03


def make_env() -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES",
                      "FORTHBRAIN_PORTABLE_CORE"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    e["FORTHBRAIN_QWEN35_08B"] = str(SMALL)
    e["FORTHBRAIN_LIBDIR"] = str(BUILD)
    e["OPENBLAS_NUM_THREADS"] = "1"
    return e


def topk(x, k=5):
    return np.argsort(-np.asarray(x))[:k].tolist()


def run_config(name: str, delta_portable: bool, conv_portable: bool,
               nw: int, work: Path) -> dict:
    d = work / f"model-{name}"
    d.mkdir(parents=True, exist_ok=True)
    sets = "\n".join(f"{t} ids {i} cells + !" for i, t in enumerate(TOKENS_5))
    port = ""
    if delta_portable:
        port += "s\" FB_SSM_DELTA_PORTABLE\" getenv nip [IF] ' ssm-delta-f32 is op-ssm-delta [THEN]\n"
    if conv_portable:
        port += "s\" FB_SSM_CONV_PORTABLE\" getenv nip [IF] ' ssm-conv-f32 is op-ssm-conv [THEN]\n"
    pool_on = f"{nw} forthbrain-parallel-on\n" if nw > 1 else ""
    pool_off = "forthbrain-parallel-off\n" if nw > 1 else ""
    dumps = []
    for t in range(len(TOKENS_5)):
        dumps.append(
            f'q35m-hidden s" {d / f"hidden-{t}.bin"}" dump-f\n'
            f'lbuf q35m-vocab 4 * s" {d / f"logits-{t}.bin"}" dump-f')
    script = f"""
require {ROOT / 'src/qwen35-model.fs'}
: dump-f ( addr n c-addr u -- ) w/o create-file throw {{ fd }} fd write-file throw fd close-file throw ;
s" {SMALL}" brain-open
q35m-init
16 q35m-alloc
q35m-vocab 4 * allocate throw Constant lbuf
Create ids 5 cells allot
{sets}
{pool_on}{port}q35m-reset
{TOKENS_5[0]} ids 0 cells + @ lbuf q35m-step
{dumps[0]}
{TOKENS_5[1]} ids 1 cells + @ lbuf q35m-step
{dumps[1]}
{TOKENS_5[2]} ids 2 cells + @ lbuf q35m-step
{dumps[2]}
{TOKENS_5[3]} ids 3 cells + @ lbuf q35m-step
{dumps[3]}
{TOKENS_5[4]} ids 4 cells + @ lbuf q35m-step
{dumps[4]}
{pool_off}q35m-free brain-close
." DONE" cr
bye
"""
    e = make_env()
    e["FB_SSM_DELTA_PORTABLE"] = "1" if delta_portable else ""
    e["FB_SSM_CONV_PORTABLE"] = "1" if conv_portable else ""
    p = subprocess.run([GFORTH, "-e", script], cwd=ROOT, env=e,
                       capture_output=True, text=True, timeout=600)
    text = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in text or "Backtrace" in text:
        raise RuntimeError(f"config {name} failed\n{text[-4000:]}")
    hidden = np.stack([np.fromfile(d / f"hidden-{t}.bin", "<f4")
                       for t in range(len(TOKENS_5))])
    logits = np.stack([np.fromfile(d / f"logits-{t}.bin", "<f4")
                       for t in range(len(TOKENS_5))])
    return {"hidden": hidden, "logits": logits, "log": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=None)
    args = ap.parse_args()
    work = args.workdir or Path(tempfile.mkdtemp(prefix="009hr2-complete-"))
    work.mkdir(parents=True, exist_ok=True)

    cap = work / "cap5"; cap.mkdir()
    p = subprocess.run([str(CAPTURE), str(SMALL), str(cap), "0",
                        ",".join(str(i) for i in range(24)),
                        *[str(t) for t in TOKENS_5]],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"capture failed\n{p.stderr[-3000:]}")
    ref_hidden = np.fromfile(cap / "result_norm.bin", "<f4").reshape(len(TOKENS_5), -1)
    ref_logits = np.fromfile(cap / "result_output.bin", "<f4").reshape(len(TOKENS_5), -1)

    configs = [
        ("A", True, True, 1),
        ("B", False, True, 1),
        ("C", True, False, 1),
        ("D", False, False, 1),
        ("D4w", False, False, 4),
    ]
    results = {}
    raw = {}
    for name, dp, cp, nw in configs:
        r = run_config(name, dp, cp, nw, work)
        raw[name] = r
        pos = []
        for t in range(len(TOKENS_5)):
            mh = metrics(r["hidden"][t], ref_hidden[t])
            ml = metrics(r["logits"][t], ref_logits[t])
            passed = (
                mh["max_abs"] <= FINAL_ABS_TOL and mh["max_rel"] <= FINAL_REL_TOL
                and mh["cosine"] >= COS_TOL
                and ml["max_abs"] <= LOGIT_ABS_TOL and ml["max_rel"] <= LOGIT_REL_TOL
                and ml["cosine"] >= COS_TOL
                and int(np.argmax(r["logits"][t])) == int(np.argmax(ref_logits[t]))
                and set(topk(r["logits"][t])) == set(topk(ref_logits[t])))
            pos.append({
                "position": t,
                "hidden": mh,
                "logits": ml,
                "top1": int(np.argmax(r["logits"][t])),
                "ref_top1": int(np.argmax(ref_logits[t])),
                "top5_set_equal": set(topk(r["logits"][t])) == set(topk(ref_logits[t])),
                "passes_unchanged_009g2_bounds": bool(passed),
            })
        final = pos[-1]
        all_logits = all(
            x["logits"]["max_abs"] <= LOGIT_ABS_TOL
            and x["logits"]["max_rel"] <= LOGIT_REL_TOL
            and x["logits"]["cosine"] >= COS_TOL
            and x["top1"] == x["ref_top1"]
            and x["top5_set_equal"] for x in pos)
        final_hidden = (
            final["hidden"]["max_abs"] <= FINAL_ABS_TOL
            and final["hidden"]["max_rel"] <= FINAL_REL_TOL
            and final["hidden"]["cosine"] >= COS_TOL)
        intermediate_hidden_breaches = [
            {"position": x["position"], "max_abs": x["hidden"]["max_abs"],
             "max_rel": x["hidden"]["max_rel"], "cosine": x["hidden"]["cosine"]}
            for x in pos[:-1]
            if (x["hidden"]["max_abs"] > FINAL_ABS_TOL
                or x["hidden"]["max_rel"] > FINAL_REL_TOL
                or x["hidden"]["cosine"] < COS_TOL)]
        results[name] = {
            "labels": {
                "delta": "portable" if dp else "native",
                "convolution": "portable" if cp else "native",
                "workers": nw,
            },
            "positions": pos,
            "all_positions_logits_pass": bool(all_logits),
            "final_hidden_pass": bool(final_hidden),
            "all_positions_pass": bool(all_logits and final_hidden),
            "intermediate_hidden_breaches": intermediate_hidden_breaches,
            "hidden_sha256": __import__("hashlib").sha256(r["hidden"].tobytes()).hexdigest(),
            "logits_sha256": __import__("hashlib").sha256(r["logits"].tobytes()).hexdigest(),
        }
    ref = raw["A"]
    for name, r in raw.items():
        results[name]["identical_to_A_all_positions"] = {
            "hidden_bytes_equal": bool(np.array_equal(r["hidden"].view(np.uint8), ref["hidden"].view(np.uint8))),
            "logits_bytes_equal": bool(np.array_equal(r["logits"].view(np.uint8), ref["logits"].view(np.uint8))),
            "hidden_max_abs": float(np.max(np.abs(r["hidden"].astype(np.float64) - ref["hidden"].astype(np.float64)))),
            "logits_max_abs": float(np.max(np.abs(r["logits"].astype(np.float64) - ref["logits"].astype(np.float64)))),
            "hidden_nonzero_diff_elements": int(np.count_nonzero(r["hidden"] != ref["hidden"])),
            "logits_nonzero_diff_elements": int(np.count_nonzero(r["logits"] != ref["logits"])),
        }
    out = {
        "experiment": "009HR.2",
        "reference_brain": str(SMALL),
        "pinned_llama_cpp": "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3",
        "tokens": TOKENS_5,
        "positions": len(TOKENS_5),
        "labels": {
            "A": "portable DeltaNet + portable conv",
            "B": "native DeltaNet + portable conv",
            "C": "portable DeltaNet + native conv",
            "D": "native DeltaNet + native conv (1 worker)",
            "D4w": "native DeltaNet + native conv (4 workers)",
        },
        "unchanged_bounds": {
            "final_abs": FINAL_ABS_TOL, "final_rel": FINAL_REL_TOL,
            "logit_abs": LOGIT_ABS_TOL, "logit_rel": LOGIT_REL_TOL,
            "cosine": COS_TOL, "top1_exact": True, "top5_set_exact": True,
        },
        "configs": results,
        "all_configs_all_positions_pass": all(v["all_positions_pass"] for v in results.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: {"all_positions_logits_pass": v["all_positions_logits_pass"],
                          "final_hidden_pass": v["final_hidden_pass"],
                          "all_positions_pass": v["all_positions_pass"],
                          "intermediate_hidden_breaches": v["intermediate_hidden_breaches"],
                          "identical_to_A_all_positions": v["identical_to_A_all_positions"]}
                      for k, v in results.items()}, indent=2))
    if not args.workdir:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
