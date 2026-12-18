"""Shared helpers for Experiment 009G.3 Qwen generation validation.

Kept outside the unittest module so the evidence collector can reuse exactly the
same pinned llama.cpp invocations and Forth scripts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys as _fb_sys
if str(Path(__file__).resolve().parents[1]) not in _fb_sys.path:
    _fb_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests import fb_config

import shutil
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SMALL = fb_config.qwen08b_model()
SMALL_SHA = "167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805"
TARGET = fb_config.qwen27b_model()
PINNED = "fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3"
START = "21985e5d6af79408bb665316ae25d7ce701df759"
CAPTURE = BUILD / "llama-capture-qwen35"
REFGEN = BUILD / "llama-generate-qwen35"
REFGEN_SRC = ROOT / "reference/llama-generate-qwen35.c"
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")

# Pinned llama.cpp teacher-forced / generation bounds, unchanged from 009G.2.
LOGIT_ABS_TOL = 5e-1
LOGIT_REL_TOL = 3e-2
COS_TOL = 0.9995


def env(extra=None):
    e = {k: v for k, v in os.environ.items()
         if k not in {"FORTHBRAIN_LIBDIR", "FORTHBRAIN_UPDATE_ARCHIVES",
                      "FORTHBRAIN_QWEN35_08B", "FB_PROMPT_OUT", "FB_SELECT_MODEL",
                      "FORTHBRAIN_PORTABLE_CORE"}}
    e["XDG_CACHE_HOME"] = str(BUILD / "gforth-cache-009")
    e["FORTHBRAIN_QWEN35_08B"] = str(SMALL)
    e["OPENBLAS_NUM_THREADS"] = "1"
    if extra:
        e.update(extra)
    return e


def build_refgen() -> None:
    if REFGEN.exists():
        return
    if not (BUILD / "pinned-llama-build/bin").exists():
        raise RuntimeError("pinned llama.cpp build missing")
    cmd = [
        "clang", "-O2", "-arch", "arm64",
        "-I" + str(BUILD / "pinned-ggml-source/include"),
        "-I" + str(BUILD / "pinned-ggml-source/ggml/include"),
        str(REFGEN_SRC),
        "-L" + str(BUILD / "pinned-llama-build/bin"),
        "-lllama", "-lggml", "-lggml-base",
        "-Wl,-rpath," + str(BUILD / "pinned-llama-build/bin"),
        "-o", str(REFGEN),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def run_gforth(script: str, timeout=900, extra_env=None, cwd=ROOT) -> str:
    p = subprocess.run([GFORTH, "-e", script], cwd=cwd, env=env(extra_env),
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"Forth failed rc={p.returncode}\n{out[-6000:]}")
    return out


def run_fs_file(path: Path, timeout=900, extra_env=None) -> str:
    p = subprocess.run([GFORTH, str(path)], cwd=ROOT, env=env(extra_env),
                       capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0 or "error:" in out or "Backtrace" in out:
        raise AssertionError(f"{path.name} failed rc={p.returncode}\n{out[-6000:]}")
    return out


def run_cli(input_text: str, extra_env=None, timeout=900) -> tuple[int, str]:
    p = subprocess.run([GFORTH, "cli.fs"], cwd=ROOT, env=env(extra_env),
                       input=input_text, capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def llama(*args, timeout=900) -> str:
    build_refgen()
    p = subprocess.run([str(REFGEN), str(SMALL), *[str(a) for a in args]],
                       cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    out = p.stdout + p.stderr
    if p.returncode != 0:
        raise AssertionError(f"llama reference failed\n{out[-6000:]}")
    return out


def llama_tokenize(text: str) -> list[int]:
    out = llama("tokenize", text)
    for line in out.splitlines():
        if line.startswith("IDS="):
            return [int(x) for x in line[4:].split(",") if x]
    raise AssertionError(f"no IDS in llama tokenize output\n{out[-3000:]}")


def llama_greedy(max_new: int, tokens: list[int]) -> dict:
    out = llama("greedy", max_new, *tokens)
    rec = {"tokens": [], "steps": []}
    for line in out.splitlines():
        if line.startswith("GEN_INDEX="):
            parts = dict(p.split("=") for p in line.split())
            rec["steps"].append({
                "index": int(parts["GEN_INDEX"]), "token": int(parts["TOKEN"]),
                "eog": int(parts["EOG"]), "logit": float(parts["LOGIT"]),
                "margin": float(parts["MARGIN"]),
            })
        if line.startswith("GEN_TOKENS="):
            rec["tokens"] = [int(x) for x in line[len("GEN_TOKENS="):].split(",") if x]
    return rec


def llama_forced(tokens: list[int], out_path: Path) -> dict:
    out = llama("forced", out_path, *tokens)
    positions = []
    for line in out.splitlines():
        if line.startswith("POS="):
            parts = dict(p.split("=") for p in line.split())
            positions.append({
                "pos": int(parts["POS"]), "top1": int(parts["TOP1"]),
                "logit": float(parts["LOGIT"]), "margin": float(parts["MARGIN"]),
            })
    logits = np.fromfile(out_path, dtype="<f4").reshape(len(tokens), -1).astype(np.float64)
    return {"positions": positions, "logits": logits}


def forth_logits_script(tokens: list[int], out_path: Path, cap: int,
                        model: Path = SMALL) -> str:
    sets = "\n".join(f"{t} ids {i} cells + !" for i, t in enumerate(tokens))
    return f"""
require {ROOT / 'forthbrain.fs'}
: .flag ( f -- ) if 1 . else 0 . then ;
s" {model}" {cap} fb-open
Create ids {max(len(tokens), 1)} cells allot
{sets}
fb-model-vocab 4 * allocate throw constant lbuf
s" {out_path}" w/o create-file throw constant ofd
: step$ ( tok dst -- ) s" q35m-step" evaluate ;
: run ( -- )
  {len(tokens)} 0 do
    ids i cells + @ lbuf step$
    lbuf fb-model-vocab 4 * ofd write-file throw
  loop
  ." TF_TOKENS={len(tokens)}" cr
  ." TF_LEN=" fb-context-used . ." TF_VALID=" fb-cache-valid? .flag cr
  ofd close-file throw
  fb-close
  ." TF_DONE" cr ;
run
bye
"""


def metrics(got: np.ndarray, ref: np.ndarray) -> dict:
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    d = np.abs(got - ref)
    denom = max(float(np.max(np.abs(ref))), 1e-30)
    ng = float(np.linalg.norm(got))
    nr = float(np.linalg.norm(ref))
    cos = float(np.dot(got.ravel(), ref.ravel()) / (ng * nr)) if ng and nr else 1.0
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / denom),
            "cosine": cos}


def topk(a: np.ndarray, k: int = 5) -> list[int]:
    return [int(x) for x in np.argsort(a)[-k:][::-1]]


def parse_flags(text: str) -> dict:
    flags = {}
    for line in text.splitlines():
        for part in line.split():
            if "=" in part:
                k, v = part.split("=", 1)
                try:
                    flags[k] = int(v)
                except ValueError:
                    flags[k] = v
    return flags
